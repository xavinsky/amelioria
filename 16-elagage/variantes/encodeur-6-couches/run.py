"""Élagage de couches d'un encodeur spécialisé : un classifieur d'intentions plus rapide, sans perte de qualité mesurable.

Le spécialiste (encodeur pré-entraîné fine-tuné sur CLINC150) perd des couches par paliers, réparées à chaque palier puis
plus longuement à la fin par distillation de ses propres sorties sur les données de sa spécialisation. Le témoin perd autant
de couches tirées au hasard et reçoit la même réparation. Chaque modèle est mesuré sur le même test ; la durée de la passe
avant est mesurée en alternance sur de vraies phrases du test.
Étapes : spécialiste -> couches choisies par la méthode, puis au hasard -> mesures sur le test -> durées -> critère.
"""

import pathlib
import random
import shutil
import statistics
import sys
import time

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from commun import config, donnees, modeles, preuve, rapport, reprise  # noqa: E402

DEV = modeles.appareil()


def lots(tok, textes, indices, batch, longueur_max, melanger=False, graine=0):
    """Lots d'entrées tokenisées (padding dynamique) et leurs indices d'exemples."""
    ordre = list(range(len(textes)))
    if melanger:
        random.Random(graine).shuffle(ordre)
    for i in range(0, len(ordre), batch):
        sel = ordre[i : i + batch]
        enc = tok([textes[j] for j in sel], padding=True, truncation=True, max_length=longueur_max, return_tensors="pt")
        yield {k: v.to(DEV) for k, v in enc.items()}, torch.tensor([indices[j] for j in sel], device=DEV), sel


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available())


@torch.no_grad()
def logits_de(model, tok, textes, batch, longueur_max):
    model.eval()
    sorties = []
    for enc, _, _ in lots(tok, textes, [0] * len(textes), batch, longueur_max):
        with autocast():
            sorties.append(model(**enc).logits.float().cpu())
    return torch.cat(sorties)


def evaluer(model, tok, exemples, classes, batch, longueur_max):
    """Taux de réussite (`preuve.taux`, avec le détail par question) sur `exemples`."""
    pred = logits_de(model, tok, [e["question"] for e in exemples], batch, longueur_max).argmax(-1).tolist()
    return preuve.taux([classes[p] == e["cible"] for p, e in zip(pred, exemples)])


def entrainer(model, tok, textes, y, c, longueur_max, graine, teacher=None, alpha=0.0, temperature=1.0):
    """Entraînement par epochs : entropie croisée, plus, avec `teacher` (logits du spécialiste par exemple), la KL à ses sorties."""
    model.to(DEV).train()
    pas_total = c.epochs * -(-len(textes) // c.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: min((p + 1) / max(c.warmup * pas_total, 1), max(pas_total - p, 0) / max((1 - c.warmup) * pas_total, 1)))
    pas = 0
    for epoch in range(c.epochs):
        for enc, cibles, sel in lots(tok, textes, y, c.batch, longueur_max, melanger=True, graine=graine * 1000 + epoch):
            with autocast():
                logits = model(**enc).logits.float()
            perte = F.cross_entropy(logits, cibles)
            if teacher is not None:
                t = teacher[sel].to(DEV)
                kl = F.kl_div(F.log_softmax(logits / temperature, -1), F.softmax(t / temperature, -1), reduction="batchmean") * temperature**2
                perte = alpha * kl + (1 - alpha) * perte
            perte.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            pas += 1
            if pas % 100 == 0:
                print(f"[entrainement] pas {pas}/{pas_total} perte {perte.item():.4f}", flush=True)
    return model.eval()


def couches(model):
    return model.base_model.encoder.layer


def retirer(model, origine, k, strategie, tok, textes, longueur_max, rng):
    """Retire `k` couches, une à une, chaque choix tenant compte des retraits précédents. `origine` : numéros d'origine."""
    faits = []
    for _ in range(k):
        n = len(couches(model))
        if strategie == "influence":
            scores = influence(model, tok, textes, longueur_max)
            choix = int(min(range(n), key=scores.__getitem__))
        elif strategie == "hasard":
            choix = rng.randrange(n)
        else:
            raise ValueError(strategie)
        faits.append({"couche": origine.pop(choix)})
        model.base_model.encoder.layer = torch.nn.ModuleList([c for j, c in enumerate(couches(model)) if j != choix])
        model.config.num_hidden_layers = len(couches(model))
    return faits


@torch.no_grad()
def influence(model, tok, textes, longueur_max):
    """ShortGPT : 1 − cosinus moyen entre l'entrée et la sortie de chaque couche, sur les tokens des textes de calibration."""
    model.eval()
    somme, n = None, 0
    for enc, _, _ in lots(tok, textes, [0] * len(textes), 32, longueur_max):
        with autocast():
            hs = model(**enc, output_hidden_states=True).hidden_states
        masque = enc["attention_mask"].bool()
        cos = torch.stack([F.cosine_similarity(hs[i][masque].float(), hs[i + 1][masque].float(), dim=-1).sum() for i in range(len(hs) - 1)])
        somme = cos if somme is None else somme + cos
        n += int(masque.sum())
    return (1 - somme / n).tolist()


def charger(chemin, n_classes=None):
    return AutoModelForSequenceClassification.from_pretrained(chemin, **({"num_labels": n_classes} if n_classes else {})).to(DEV).eval()


def sauvegarder(model, tok, dossier):
    model.save_pretrained(dossier)
    tok.save_pretrained(dossier)


def couper(cfg, tok, strategie, chemin, ctx):
    """Retire les couches par paliers selon `strategie`, répare à chaque palier et à la fin ; sauvegarde le modèle final."""
    r, e, sortie = cfg.reparation, cfg.elagage, pathlib.Path(cfg.sortie)
    model, rng = charger(chemin), random.Random(cfg.graine)
    origine, paliers = list(range(len(couches(model)))), []
    for i, k in enumerate(e.paliers):
        faits = retirer(model, origine, k, strategie, tok, ctx["calibration"], cfg.donnees.longueur_max, rng)
        avant = evaluer(model, tok, ctx["reglage"], ctx["classes"], cfg.evaluation.batch, cfg.donnees.longueur_max)["exactitude"]
        model = entrainer(model, tok, ctx["textes"], ctx["y"], r.courte, cfg.donnees.longueur_max, cfg.graine + i, ctx["teacher"], r.alpha, r.temperature)
        apres = evaluer(model, tok, ctx["reglage"], ctx["classes"], cfg.evaluation.batch, cfg.donnees.longueur_max)["exactitude"]
        print(f"[progressif] palier {i} ({strategie}) : couches restantes {origine}, réglage {avant:.4f} -> réparé {apres:.4f}", flush=True)
        paliers.append({"retraits": faits, "restantes": list(origine), "reglage_elague": avant, "reglage_repare": apres})
    model = entrainer(model, tok, ctx["textes"], ctx["y"], r.longue, cfg.donnees.longueur_max, cfg.graine + 99, ctx["teacher"], r.alpha, r.temperature)
    sauvegarder(model, tok, sortie / f"modele-{strategie}")
    return {"couches_restantes": origine, "paliers": paliers}


@torch.no_grad()
def chronometrer(cfg, tok, chemins, textes):
    """Durée de la passe avant sur les mêmes lots de phrases du test, en alternance (l'ordre tourne à chaque répétition)."""
    d = cfg.evaluation.duree
    modeles_ = {nom: charger(c) for nom, c in chemins.items()}
    echantillon = [{k: v for k, v in enc.items()} for enc, _, _ in lots(tok, textes, [0] * len(textes), d.lot, cfg.donnees.longueur_max)]

    def une_fois(model):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for enc in echantillon:
            with autocast():
                model(**enc)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    noms = list(modeles_)
    for nom in noms:
        une_fois(modeles_[nom])
    temps = {nom: [] for nom in noms}
    for r in range(d.repetitions):
        s = r % len(noms)
        for nom in noms[s:] + noms[:s]:
            temps[nom].append(une_fois(modeles_[nom]))
    ref, res = noms[0], {}
    for nom in noms:
        gains = [1 - t / t_ref for t, t_ref in zip(temps[nom], temps[ref])]
        res[nom] = {"secondes_mediane": round(statistics.median(temps[nom]), 4), "gain_median": round(statistics.median(gains), 4),
                    "gain_min": round(min(gains), 4), "gain_max": round(max(gains), 4)}
    return res


def critere(cfg, res) -> dict:
    """Le critère fixé dans la config, sur le test."""
    c = cfg.critere
    spe, ela, tem = (res[k]["tache"] for k in ("specialiste", "elague", "temoin"))
    perte = preuve.difference_appariee(spe["succes"], ela["succes"])
    contre_temoin = preuve.difference_appariee(tem["succes"], ela["succes"])
    gain = res["durees"]["elague"]["gain_median"]
    tenus = {"premisses": spe["exactitude"] >= c.specialiste_min, "qualite": perte["ic95"][0] >= -c.marge, "duree": gain >= c.gain_min,
             "temoin": contre_temoin["ic95"][0] > 0}
    atteint = int(all(tenus.values()))
    print(f"[critère] spécialiste {spe['exactitude']:.3f} ; élagué − spécialiste {perte['difference']:+.4f} (borne basse {perte['ic95'][0]:+.4f}, "
          f"seuil {-c.marge:+.3f}) ; durée {gain:.1%} en moins (seuil {c.gain_min:.0%}) ; élagué − témoin {contre_temoin['difference']:+.4f} "
          f"(borne basse {contre_temoin['ic95'][0]:+.4f}) -> {'atteint' if atteint else 'non atteint'} "
          f"({', '.join(f'{k} : {int(v)}' for k, v in tenus.items())})")
    return {"elague_moins_specialiste": perte, "elague_moins_temoin": contre_temoin, "gain_duree": gain,
            **{k: int(v) for k, v in tenus.items()}, "atteint": atteint}


def main(fichier=__file__):
    cfg = config.charger(fichier)
    sortie = pathlib.Path(cfg.sortie)
    tok = AutoTokenizer.from_pretrained(cfg.base.nom)
    jeux, classes = donnees.trois_jeux(cfg.donnees.source)
    index = {c: i for i, c in enumerate(classes)}
    tirage = lambda ex, n: random.Random(cfg.graine).sample(ex, min(n or len(ex), len(ex)))
    train = tirage(jeux["entrainement"], cfg.donnees.get("n_entrainement"))
    test = tirage(jeux["test"], cfg.evaluation.get("n_test"))
    reglage = tirage(jeux["reglage"], cfg.evaluation.n_reglage)
    textes, y = [e["question"] for e in train], [index[e["cible"]] for e in train]
    L = cfg.donnees.longueur_max

    chemin = sortie / "specialiste"
    if (chemin / "config.json").exists() and (chemin / "empreinte").exists() and (chemin / "empreinte").read_text() == reprise.EMPREINTE:
        print("[reprise] spécialiste relu")
    else:
        model = charger(cfg.base.nom, len(classes))
        model = entrainer(model, tok, textes, y, cfg.specialiste, L, cfg.graine)
        sauvegarder(model, tok, chemin)
        (chemin / "empreinte").write_text(reprise.EMPREINTE or "")
        del model
    ens = charger(chemin)
    ctx = {"textes": textes, "y": y, "reglage": reglage, "classes": classes, "teacher": logits_de(ens, tok, textes, 128, L),
           "calibration": textes[: cfg.elagage.calibration]}
    del ens

    coupes = {nom: reprise.etape(f"coupe-{nom}", lambda s=strategie: couper(cfg, tok, s, chemin, ctx))
              for nom, strategie in (("elague", cfg.elagage.methode), ("temoin", cfg.elagage.temoin))}
    chemins = {"specialiste": chemin, "elague": sortie / f"modele-{cfg.elagage.methode}", "temoin": sortie / f"modele-{cfg.elagage.temoin}"}
    res = {}
    for nom, c in chemins.items():
        model = charger(c)
        res[nom] = {"tache": evaluer(model, tok, test, classes, cfg.evaluation.batch, L),
                    "parametres_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
        print(f"[mesure] {nom} : {res[nom]['tache']['exactitude']:.4f}", flush=True)
        del model
    for nom, coupe in coupes.items():
        res[nom].update(coupe)
    res["durees"] = reprise.etape("durees", lambda: chronometrer(cfg, tok, chemins, [e["question"] for e in test]))
    verdict = critere(cfg, res)
    rapport.enregistrer(cfg, **res, critere=verdict)
    if not cfg.get("sauvegarder"):
        for c in chemins.values():
            shutil.rmtree(c, ignore_errors=True)


if __name__ == "__main__":
    main()
