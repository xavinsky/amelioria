"""Élagage de tokens d'un transformeur de vision spécialisé : classer plus d'images par seconde sans perte de qualité mesurable.

Le spécialiste (ViT pré-entraîné fine-tuné sur CIFAR-100) lit moins de tokens par couche : fusion des paires les plus semblables
(ToMe, voir tome.py) ou, pour le témoin, retrait de tokens au hasard. Le nombre `r` de tokens retirés par couche est choisi sur
le réglage, d'après la durée seule (le plus petit r qui atteint le gain visé avec une marge), puis le modèle est réentraîné un
court moment avec ce retrait actif. Mesures sur le test : spécialiste, fusion sans réentraînement, fusion réentraînée, témoin
au hasard réentraîné ; durées en alternance sur les mêmes images.
Étapes : spécialiste -> choix de r (durée) -> courbe sur le réglage -> réentraînements -> mesures sur le test -> durées -> critère.
"""

import pathlib
import random
import shutil
import statistics
import sys
import time

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import ViTForImageClassification  # noqa: E402

import tome  # noqa: E402
from commun import config, modeles, preuve, rapport, reprise  # noqa: E402

DEV = modeles.appareil()


def charger_donnees(cfg):
    """(entraînement, réglage, test) : tenseurs uint8 (n, 3, 32, 32) et étiquettes. Le réglage est tiré de l'entraînement."""
    from datasets import load_dataset

    d = cfg.donnees

    def lire(split, n=None):
        ds = load_dataset(d.source, split=split)
        if n:
            ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
        x = torch.from_numpy(np.stack([np.array(im.convert("RGB")) for im in ds["img"]])).permute(0, 3, 1, 2).contiguous()
        return x, torch.tensor(ds["fine_label"])

    x, y = lire("train", d.get("n_entrainement"))
    ordre = list(range(len(x)))
    random.Random(0).shuffle(ordre)
    n_reg = min(d.n_reglage, len(x) // 2)
    reg, ent = torch.tensor(ordre[:n_reg]), torch.tensor(ordre[n_reg:])
    xt, yt = lire("test", d.get("n_test"))
    return (x[ent], y[ent]), (x[reg], y[reg]), (xt, yt)


def pixels(x_uint8, taille, entrainement=False):
    """Images uint8 -> tenseur normalisé à la résolution du modèle, sur la carte (retournement horizontal à l'entraînement)."""
    x = x_uint8.to(DEV).float() / 255
    if entrainement:
        retourne = torch.rand(len(x), device=DEV) < 0.5
        x = torch.where(retourne[:, None, None, None], x.flip(-1), x)
    return (F.interpolate(x, size=(taille, taille), mode="bilinear", align_corners=False) - 0.5) / 0.5


def logits(model, p, r=0, mode="fusion"):
    return tome.passe_avant(model, p, r, mode)


@torch.no_grad()
def evaluer(model, donnees, cfg, r=0, mode="fusion"):
    """`preuve.taux` (avec le détail par image) d'un modèle, `r` tokens retirés par couche."""
    x, y = donnees
    model.eval()
    ok = []
    for i in range(0, len(x), cfg.evaluation.batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            pred = logits(model, pixels(x[i : i + cfg.evaluation.batch], cfg.donnees.taille), r, mode).argmax(-1).cpu()
        ok += (pred == y[i : i + cfg.evaluation.batch]).tolist()
    return preuve.taux(ok)


def entrainer(model, donnees, c, cfg, graine, r=0, mode="fusion", part=1.0):
    """Entraînement par epochs (poids fp32, calcul bf16), avec `r` tokens retirés par couche si r > 0."""
    x, y = donnees
    micro = c.get("micro", 16)
    model.to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=0.05)
    n_lot = int(len(x) * part) // c.batch
    pas_total = max(c.epochs * n_lot, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: min((p + 1) / max(c.warmup * pas_total, 1), max(pas_total - p, 0) / max((1 - c.warmup) * pas_total, 1)))
    gen, pas = torch.Generator().manual_seed(graine), 0
    for epoch in range(c.epochs):
        ordre = torch.randperm(len(x), generator=gen)[: n_lot * c.batch]
        for b in range(n_lot):
            idx = ordre[b * c.batch : (b + 1) * c.batch]
            for m in range(0, len(idx), micro):
                sel = idx[m : m + micro]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    sortie = logits(model, pixels(x[sel], cfg.donnees.taille, True), r, mode).float()
                (F.cross_entropy(sortie, y[sel].to(DEV)) * len(sel) / len(idx)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            pas += 1
            if pas % 50 == 0:
                print(f"[entrainement] pas {pas}/{pas_total}", flush=True)
    return model.eval()


@torch.no_grad()
def durees(model, images, cfg, candidats: dict):
    """Durée de la passe avant sur les mêmes lots d'images, en alternance (l'ordre tourne à chaque répétition).
    `candidats` : nom -> (r, mode) ; le premier est la référence des gains."""
    d, batch = cfg.evaluation.duree, cfg.evaluation.batch
    lots = [pixels(images[i * batch : (i + 1) * batch], cfg.donnees.taille) for i in range(d.lots)]

    def une_fois(r, mode):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for p in lots:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits(model, p, r, mode)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    model.eval()
    noms = list(candidats)
    for nom in noms:
        une_fois(*candidats[nom])
    temps = {nom: [] for nom in noms}
    for k in range(d.repetitions):
        s = k % len(noms)
        for nom in noms[s:] + noms[:s]:
            temps[nom].append(une_fois(*candidats[nom]))
    ref, res = noms[0], {}
    for nom in noms:
        gains = [1 - t / t_ref for t, t_ref in zip(temps[nom], temps[ref])]
        res[nom] = {"secondes_mediane": round(statistics.median(temps[nom]), 4), "gain_median": round(statistics.median(gains), 4),
                    "gain_min": round(min(gains), 4), "gain_max": round(max(gains), 4),
                    "images_par_seconde": round(len(lots) * batch / statistics.median(temps[nom]), 1)}
    return res


def choisir_r(model, reglage, cfg):
    """Plus petit r dont le gain de durée atteint `gain_min + marge_gain`, mesuré sur les images du réglage."""
    candidats = {"complet": (0, "fusion"), **{f"r{r}": (r, "fusion") for r in cfg.elagage.r_candidats}}
    mesure = durees(model, reglage[0], cfg, candidats)
    cible = cfg.critere.gain_min + cfg.elagage.marge_gain
    for r in cfg.elagage.r_candidats:
        if mesure[f"r{r}"]["gain_median"] >= cible:
            return r, mesure
    return cfg.elagage.r_candidats[-1], mesure


def critere(cfg, res) -> dict:
    """Le critère fixé dans la config, sur le test."""
    c = cfg.critere
    spe, ela, tem = (res[k]["tache"] for k in ("specialiste", "fusion", "temoin"))
    perte = preuve.difference_appariee(spe["succes"], ela["succes"])
    contre_temoin = preuve.difference_appariee(tem["succes"], ela["succes"])
    gain = res["durees"]["fusion"]["gain_median"]
    tenus = {"premisses": spe["exactitude"] >= c.specialiste_min, "qualite": perte["ic95"][0] >= -c.marge, "duree": gain >= c.gain_min,
             "temoin": contre_temoin["ic95"][0] > 0}
    atteint = int(all(tenus.values()))
    print(f"[critère] spécialiste {spe['exactitude']:.3f} ; fusion − spécialiste {perte['difference']:+.4f} (borne basse {perte['ic95'][0]:+.4f}, "
          f"seuil {-c.marge:+.3f}) ; durée {gain:.1%} en moins (seuil {c.gain_min:.0%}) ; fusion − témoin {contre_temoin['difference']:+.4f} "
          f"(borne basse {contre_temoin['ic95'][0]:+.4f}) -> {'atteint' if atteint else 'non atteint'} "
          f"({', '.join(f'{k} : {int(v)}' for k, v in tenus.items())})")
    return {"fusion_moins_specialiste": perte, "fusion_moins_temoin": contre_temoin, "gain_duree": gain,
            **{k: int(v) for k, v in tenus.items()}, "atteint": atteint}


def main(fichier=__file__):
    cfg = config.charger(fichier)
    sortie = pathlib.Path(cfg.sortie)
    train, reglage, test = charger_donnees(cfg)
    chemin = sortie / "specialiste"
    if (chemin / "config.json").exists() and (chemin / "empreinte").exists() and (chemin / "empreinte").read_text() == reprise.EMPREINTE:
        print("[reprise] spécialiste relu")
    else:
        model = ViTForImageClassification.from_pretrained(cfg.base.nom, num_labels=100, ignore_mismatched_sizes=True)
        entrainer(model, train, cfg.specialiste, cfg, cfg.graine)
        model.save_pretrained(chemin)
        (chemin / "empreinte").write_text(reprise.EMPREINTE or "")
        del model
    charger = lambda: ViTForImageClassification.from_pretrained(chemin).to(DEV).eval()

    specialiste = charger()
    r, mesure_r = reprise.etape("choix-r", lambda: (lambda m: (m[0], m[1]))(choisir_r(specialiste, reglage, cfg)))
    courbe = reprise.etape("courbe-reglage", lambda: {str(k): evaluer(specialiste, reglage, cfg, k)["exactitude"]
                                                      for k in [0] + list(cfg.elagage.r_candidats)})
    print(f"[tome] r = {r} ; courbe sur le réglage sans réentraînement : {courbe}", flush=True)
    res = {"choix_r": {"r": r, "durees_reglage": mesure_r, "reglage_sans_reentrainement": courbe}}
    res["specialiste"] = {"tache": evaluer(specialiste, test, cfg)}
    res["fusion_libre"] = {"tache": reprise.etape("fusion-libre", lambda: evaluer(specialiste, test, cfg, r))}
    del specialiste

    part = cfg.elagage.reparation.part
    for nom, mode in (("fusion", "fusion"), ("temoin", "hasard")):
        def reparer(mode=mode, nom=nom):
            model = charger()
            entrainer(model, train, cfg.elagage.reparation, cfg, cfg.graine + 1, r, mode, part)
            res_ = evaluer(model, test, cfg, r, mode)
            del model
            torch.cuda.empty_cache()
            return res_
        res[nom] = {"tache": reprise.etape(f"mesure-{nom}", reparer)}
        print(f"[mesure] {nom} : {res[nom]['tache']['exactitude']:.4f}", flush=True)

    model = charger()
    res["durees"] = reprise.etape("durees", lambda: durees(model, test[0], cfg, {"specialiste": (0, "fusion"), "fusion": (r, "fusion"), "temoin": (r, "hasard")}))
    for nom in ("fusion", "temoin"):
        print(f"[durees] {nom} : {res['durees'][nom]['gain_median']:.1%} de durée en moins", flush=True)
    verdict = critere(cfg, res)
    rapport.enregistrer(cfg, **res, critere=verdict)
    if not cfg.get("sauvegarder"):
        shutil.rmtree(chemin, ignore_errors=True)


if __name__ == "__main__":
    main()
