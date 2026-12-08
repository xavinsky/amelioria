"""Élagage de couches d'un modèle spécialisé : un modèle qui ne sert qu'à une tâche peut perdre une partie de ses couches.

Le spécialiste (base fine-tunée sur le classement d'intentions CLINC150) perd des couches par paliers, réparées à chaque
palier puis plus longuement à la fin, par imitation de ses propres réponses sur les données de sa spécialisation. Le témoin
perd autant de couches tirées au hasard et reçoit la même réparation. Chaque modèle est mesuré sur le même test : réussite
en génération contrainte aux intentions possibles (mesure du critère) et en génération libre, durée de génération, mémoire,
perplexité hors tâche ; le spécialiste quantifié sert de comparaison.
Étapes : spécialiste -> couches choisies par la méthode, puis au hasard -> mesures sur le test -> durées -> critère.
"""

import pathlib
import random
import shutil
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

import classification  # noqa: E402
import progressif  # noqa: E402
from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


def liberer():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def charger(chemin, quantification=None):
    liberer()
    model, _ = modeles.charger_llm(str(chemin), "auto", quantification=quantification)
    return model.eval()


def specialiser(cfg, tok, exemples, systeme) -> str:
    """Fine-tune complet de la base sur la tâche ; relit le modèle déjà entraîné avec la même configuration."""
    from trl import SFTTrainer

    dossier = pathlib.Path(cfg.sortie) / "specialiste"
    marque = dossier / "empreinte"
    if marque.exists() and marque.read_text().strip() == reprise.EMPREINTE:
        print("[reprise] spécialiste relu")
        return str(dossier)
    s, perte = cfg.specialiste, SFTTrainer.compute_loss
    if s.perte_sur_la_reponse:
        SFTTrainer.compute_loss = classification.perte_sur_la_reponse
    if s.plongements_8_bits:
        progressif.plongements_8_bits()
    trainer = entrainement.sft(charger(cfg.base.nom), tok, entrainement.exemples_sft(tok, exemples, systeme), s.entrainement,
                               f"{cfg.sortie}/trainer-specialiste", max_length=s.entrainement.max_length)
    SFTTrainer.compute_loss = perte
    modeles.sauvegarder(trainer.model, tok, dossier)
    print(f"[specialiste] {len(exemples)} exemples, {trainer.mesures}")
    if reprise.EMPREINTE:
        marque.write_text(reprise.EMPREINTE)
    return str(dossier)


def couper(cfg, tok, strategie, chemin, lots, refs, cibles, textes, evaluer) -> dict:
    """Retire les couches par paliers selon `strategie`, répare, et sauvegarde le modèle final."""
    r, sortie = cfg.reparation, pathlib.Path(cfg.sortie)
    dossier = sortie / f"coupe-{strategie}"
    model, paliers = progressif.courbe(
        charger(chemin), tok, cfg.elagage.paliers, strategie, lots, refs,
        lambda m, i: progressif.reparer_imitation(m, tok, cibles[: r.courte.exemples], r.courte, str(dossier / f"reparation-{i}")),
        evaluer, dossier, textes=textes, graine=cfg.graine)
    model = progressif.reparer_imitation(model, tok, cibles, r.longue, str(dossier / "reparation-longue"))
    modeles.sauvegarder(model, tok, sortie / f"modele-{strategie}")
    return {"couches_retirees": paliers[-1]["retirees"], "paliers": paliers}


def mesurer(cfg, tok, chemin, test, systeme, etiquettes, textes_ppl, quantification=None) -> dict:
    """Mesures d'un modèle, seul sur la carte."""
    model = charger(chemin, quantification)
    batch = cfg.evaluation.batch
    res = {"tache": classification.exactitude_contrainte(model, tok, test, systeme, etiquettes, batch),
           "libre": evaluation.exactitude(model, tok, test, "etiquette", 24, systeme, batch, etiquettes=etiquettes),
           "perplexite_generale": evaluation.perplexite(model, tok, textes_ppl, 256)}
    if quantification is None:
        res["parametres_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    if torch.cuda.is_available():
        res["memoire_gpu_gio"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(f"[mesure] {pathlib.Path(str(chemin)).name}{' ' + quantification if quantification else ''} : "
          f"contrainte {res['tache']['exactitude']:.4f}, libre {res['libre']['exactitude']:.4f}")
    del model
    liberer()
    return res


def chronometrer(cfg, tok, chemins, prompts) -> dict:
    """Durées de génération face au spécialiste, en alternance : modèle élagué, puis spécialiste quantifié."""
    d, ref = cfg.evaluation.duree, charger(chemins["specialiste"])
    autres = {"elague": lambda: charger(chemins["elague"])}
    if torch.cuda.is_available():
        autres["quantifie"] = lambda: charger(chemins["specialiste"], cfg.evaluation.quantification)
    res = {}
    for nom, lire in autres.items():
        res[nom] = progressif.durees({"specialiste": ref, nom: lire()}, tok, prompts[: d.prompts], d.nouveaux_tokens,
                                     batch=cfg.evaluation.batch, repetitions=d.repetitions)[nom]
        print(f"[durees] {nom} : {res[nom]['gain_median']:.1%} de durée en moins")
    return res


def critere(cfg, res) -> dict:
    """Le critère fixé dans la config, sur le test."""
    c = cfg.critere
    spe, ela, tem = (res[k]["tache"] for k in ("specialiste", "elague", "temoin"))
    origine = res["origine"]["tache"]["exactitude"]
    perte = preuve.difference_appariee(spe["succes"], ela["succes"])
    contre_temoin = preuve.difference_appariee(tem["succes"], ela["succes"])
    gain = res["durees"]["elague"]["gain_median"]
    tenus = {"premisses": c.origine[0] <= origine <= c.origine[1] and spe["exactitude"] >= c.specialiste_min,
             "qualite": perte["ic95"][0] >= -c.marge, "duree": gain >= c.gain_min, "temoin": contre_temoin["ic95"][0] > 0}
    atteint = int(all(tenus.values()))
    print(f"[critère] origine {origine:.3f}, spécialiste {spe['exactitude']:.3f} ; élagué − spécialiste "
          f"{perte['difference']:+.4f} (borne basse {perte['ic95'][0]:+.4f}, seuil {-c.marge:+.3f}) ; durée {gain:.1%} en moins "
          f"(seuil {c.gain_min:.0%}) ; élagué − témoin {contre_temoin['difference']:+.4f} (borne basse "
          f"{contre_temoin['ic95'][0]:+.4f}) -> {'atteint' if atteint else 'non atteint'} "
          f"({', '.join(f'{k} : {int(v)}' for k, v in tenus.items())})")
    return {"elague_moins_specialiste": perte, "elague_moins_temoin": contre_temoin, "gain_duree": gain,
            **{k: int(v) for k, v in tenus.items()}, "atteint": atteint}


def main():
    cfg = config.charger(__file__)
    sortie = pathlib.Path(cfg.sortie)
    tok = modeles.charger_tokenizer(cfg.base.nom)
    jeux, etiquettes = donnees.trois_jeux(cfg.donnees.source)
    systeme = cfg.systeme.replace("{intentions}", ", ".join(etiquettes))
    tirage = lambda ex, n: random.Random(cfg.graine).sample(ex, min(n or len(ex), len(ex)))
    train = tirage(jeux["entrainement"], cfg.donnees.get("n_entrainement"))
    test = tirage(jeux["test"], cfg.evaluation.get("n_test"))
    reglage = tirage(jeux["reglage"], cfg.evaluation.n_reglage)
    paires = [(modeles.prompt_texte(tok, ex["question"], systeme), ex["reponse"]) for ex in train]
    n_cal = cfg.elagage.calibration

    chemin = specialiser(cfg, tok, train, systeme)
    modele = charger(chemin)
    lots = progressif.lots_reponses(tok, paires[:n_cal], batch=8)
    refs = progressif.references(modele, lots)
    cibles = progressif.cibles_enseignant(modele, progressif.lots_reponses(tok, paires[n_cal:], batch=8))
    del modele
    textes = [p + r for p, r in paires[:n_cal]]

    def evaluer(m):   # courbe sur le jeu de réglage : le test n'est lu que pour les modèles finaux
        return {"exactitude": classification.exactitude_contrainte(m, tok, reglage, systeme, etiquettes,
                                                                   cfg.evaluation.batch)["exactitude"]}

    coupes = {}
    for nom, strategie in (("elague", cfg.elagage.methode), ("temoin", cfg.elagage.temoin)):
        coupes[nom] = reprise.etape(f"coupe-{nom}", lambda s=strategie: couper(cfg, tok, s, chemin, lots, refs, cibles, textes,
                                                                              evaluer))
        for poids in (sortie / f"coupe-{strategie}").glob("palier-*/*.safetensors"):
            poids.unlink()

    chemins = {"specialiste": chemin, "origine": cfg.base.nom, "elague": sortie / f"modele-{cfg.elagage.methode}",
               "temoin": sortie / f"modele-{cfg.elagage.temoin}"}
    textes_ppl = donnees.textes_generaux(cfg.evaluation.n_textes_generaux, graine=123, split="test")
    mesure = lambda c, q=None: mesurer(cfg, tok, c, test, systeme, etiquettes, textes_ppl, q)
    res = {nom: reprise.etape(f"mesure-{nom}", lambda c=c: mesure(c)) for nom, c in chemins.items()}
    if torch.cuda.is_available():
        res["quantifie"] = reprise.etape("mesure-quantifie", lambda: mesure(chemin, cfg.evaluation.quantification))
    for nom, coupe in coupes.items():
        res[nom].update(coupe)
    prompts = [modeles.prompt_texte(tok, ex["question"], systeme) for ex in test]
    res["durees"] = reprise.etape("durees", lambda: chronometrer(cfg, tok, chemins, prompts))
    verdict = critere(cfg, res)

    rapport.enregistrer(cfg, **res, critere=verdict)
    inutiles = [sortie / f"coupe-{s}" for s in (cfg.elagage.methode, cfg.elagage.temoin)] + [sortie / "trainer-specialiste"]
    if not cfg.get("sauvegarder"):
        inutiles += [pathlib.Path(c) for nom, c in chemins.items() if nom != "origine"]
    for dossier in inutiles:
        shutil.rmtree(dossier, ignore_errors=True)


if __name__ == "__main__":
    main()
