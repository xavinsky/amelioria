"""Calibrage de l'élagage d'un encodeur : sur quelle tâche et à quel niveau le choix des couches se distingue-t-il du hasard ?

Un encodeur est spécialisé sur une tâche (tête de classification), puis des couches en sont retirées par quatre méthodes :
l'influence (ShortGPT), le sommet de la pile, la plus petite hausse de perte sur la tâche, le hasard (le témoin, plusieurs
tirages). Chaque modèle est mesuré sur le jeu de réglage sans réparation, puis après une réparation légère par distillation.
Le calibrage écrit le tableau et les points où le témoin garde une exactitude dans la bande visée tandis qu'une méthode
reste à moins de `marge` du spécialiste. Le jeu de test n'est jamais lu.
"""

import importlib.util
import json
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from commun import config, donnees, reprise  # noqa: E402

_spec = importlib.util.spec_from_file_location("encodeur_run", pathlib.Path(__file__).resolve().parents[1] / "encodeur" / "run.py")
enc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(enc)


def perte_sur_tache(model, tok, textes, y, longueur_max):
    """Entropie croisée moyenne du modèle sur des exemples étiquetés."""
    logits = enc.logits_de(model, tok, textes, 64, longueur_max)
    return F.cross_entropy(logits, torch.tensor(y)).item()


def poser_couches(model, couches):
    model.base_model.encoder.layer = torch.nn.ModuleList(couches)
    model.config.num_hidden_layers = len(couches)


def retirer_k(model, k, strategie, tok, textes, y, longueur_max, rng):
    """Retire `k` couches, une à une ; renvoie les numéros d'origine des couches retirées."""
    origine, retirees = list(range(len(enc.couches(model)))), []
    for _ in range(k):
        actuelles = list(enc.couches(model))
        n = len(actuelles)
        if strategie == "influence":
            scores = enc.influence(model, tok, textes, longueur_max)
            choix = int(min(range(n), key=scores.__getitem__))
        elif strategie == "sommet":
            choix = n - 1
        elif strategie == "hasard":
            choix = rng.randrange(n)
        elif strategie == "perte":
            pertes = []
            for j in range(n):
                poser_couches(model, [c for i, c in enumerate(actuelles) if i != j])
                pertes.append(perte_sur_tache(model, tok, textes, y, longueur_max))
            poser_couches(model, actuelles)
            choix = int(min(range(n), key=pertes.__getitem__))
        else:
            raise ValueError(strategie)
        retirees.append(origine.pop(choix))
        poser_couches(model, [c for j, c in enumerate(actuelles) if j != choix])
    return retirees


def reparer(model, tok, textes, y, teacher, cfg, graine):
    """Réparation légère : distillation sur une part de l'entraînement."""
    c = cfg.reparation_legere.entrainement
    n = max(int(len(textes) * c.part), c.batch)
    ordre = random.Random(graine).sample(range(len(textes)), min(n, len(textes)))
    return enc.entrainer(model, tok, [textes[i] for i in ordre], [y[i] for i in ordre], c, cfg.donnees.longueur_max, graine,
                         teacher[ordre], cfg.reparation_legere.alpha, cfg.reparation_legere.temperature)


def calibrer_tache(cfg, tache, sortie):
    tok = AutoTokenizer.from_pretrained(cfg.base.nom)
    jeux, classes = donnees.trois_jeux(tache)
    index = {c: i for i, c in enumerate(classes)}
    L, g = cfg.donnees.longueur_max, cfg.grille
    train = jeux["entrainement"][: cfg.donnees.n_entrainement or None]
    reglage = random.Random(0).sample(jeux["reglage"], min(cfg.evaluation.n_reglage, len(jeux["reglage"])))
    textes, y = [e["question"] for e in train], [index[e["cible"]] for e in train]
    calib = list(range(min(g.calibration, len(textes))))
    t_cal, y_cal = [textes[i] for i in calib], [y[i] for i in calib]

    chemin = sortie / tache / "specialiste"
    if not ((chemin / "config.json").exists() and (chemin / "empreinte").exists() and (chemin / "empreinte").read_text() == reprise.EMPREINTE):
        model = enc.charger(cfg.base.nom, len(classes))
        model = enc.entrainer(model, tok, textes, y, cfg.specialiste, L, 0)
        enc.sauvegarder(model, tok, chemin)
        (chemin / "empreinte").write_text(reprise.EMPREINTE or "")
        del model
    ens = enc.charger(chemin)
    teacher = enc.logits_de(ens, tok, textes, 128, L)
    ref = enc.evaluer(ens, tok, reglage, classes, cfg.evaluation.batch, L)["exactitude"]
    del ens
    print(f"[calibrage] {tache} : spécialiste {ref:.4f} (réglage, n = {len(reglage)})", flush=True)

    lignes = []
    for k in g.couches_retirees:
        for strat in g.strategies:
            tirages = g.tirages_hasard if strat == "hasard" else 1
            for t in range(tirages):
                model = enc.charger(chemin)
                retirees = retirer_k(model, k, strat, tok, t_cal, y_cal, L, random.Random(1000 + t))
                sans = enc.evaluer(model, tok, reglage, classes, cfg.evaluation.batch, L)["exactitude"]
                model = reparer(model, tok, textes, y, teacher, cfg, 17 + t)
                avec = enc.evaluer(model, tok, reglage, classes, cfg.evaluation.batch, L)["exactitude"]
                lignes.append({"tache": tache, "k": k, "strategie": strat, "tirage": t, "retirees": retirees, "sans_reparation": sans,
                               "reparation_legere": avec})
                print(f"[calibrage] {tache} k={k} {strat}#{t} retirées {retirees} : sans réparation {sans:.4f}, réparée {avec:.4f}", flush=True)
                del model
    return ref, lignes


def points(cfg, ref, lignes):
    """Points (k, réparation) où le témoin est dans la bande et une méthode reste à moins de `marge` du spécialiste."""
    bas, haut = cfg.bande_temoin
    trouves = []
    for k in cfg.grille.couches_retirees:
        for rep in ("sans_reparation", "reparation_legere"):
            temoin = statistics.mean(r[rep] for r in lignes if r["k"] == k and r["strategie"] == "hasard")
            for strat in cfg.grille.strategies:
                if strat == "hasard":
                    continue
                m = next(r[rep] for r in lignes if r["k"] == k and r["strategie"] == strat)
                trouves.append({"k": k, "reparation": rep, "methode": strat, "methode_acc": m, "temoin_acc": round(temoin, 4),
                                "dans_la_bande": bas <= temoin <= haut, "perte_ok": m >= ref - cfg.marge, "retenu": bas <= temoin <= haut and m >= ref - cfg.marge})
    return trouves


def main(fichier=__file__):
    cfg = config.charger(fichier)
    sortie = pathlib.Path(cfg.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    resultat = {}
    for tache in cfg.taches:
        ref, lignes = calibrer_tache(cfg, tache, sortie)
        pts = points(cfg, ref, lignes)
        resultat[tache] = {"specialiste_reglage": ref, "mesures": lignes, "points": pts}
        print(f"\n[calibrage] {tache} (spécialiste {ref:.4f}) : k, réparation, méthode, exactitude méthode, exactitude témoin, bande, perte, retenu")
        for p in pts:
            print(f"  {p['k']:>2} {p['reparation']:<18} {p['methode']:<10} {p['methode_acc']:.4f} {p['temoin_acc']:.4f} {int(p['dans_la_bande'])} {int(p['perte_ok'])} {int(p['retenu'])}")
    (sortie / "calibrage.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    retenus = [(t, p) for t, r in resultat.items() for p in r["points"] if p["retenu"]]
    print(f"\n[calibrage] {len(retenus)} point(s) retenu(s)" + "".join(f"\n  {t} k={p['k']} {p['reparation']} {p['methode']} ({p['methode_acc']:.3f} contre témoin {p['temoin_acc']:.3f})" for t, p in retenus))


if __name__ == "__main__":
    main()
