"""Diagnostic des réussites mesurées : taux de réussite à la longueur visée selon la place de l'aiguille interrogée.

Sans GPU. Relit les réussites question par question d'un `resultats.json` (origine, mise à l'échelle seule, recette),
refabrique les mêmes questions (même graine, même livres) et range chaque question par profondeur de l'aiguille
interrogée dans le texte (quartiles) et, pour les familles à plusieurs clés, par rang de cette aiguille parmi les clés.

    python diagnostic.py <resultats.json> [--longueur 8000]
"""

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
import donnees_longues
import taches_longues
from commun import config, modeles


def profondeur(tok, famille, budget, graine, livres):
    """(profondeur de l'aiguille interrogée entre 0 et 1, rang de cette aiguille parmi les clés, nombre de clés)."""
    rng = random.Random(graine)
    cachees, question, attendus, _ = taches_longues.fabriquer(famille, rng)
    entete = taches_longues.ENTETE
    fixe = len(tok(entete + " ".join(cachees) + question, add_special_tokens=False)["input_ids"]) + 4
    phrases = taches_longues.fond(rng.choice(livres), 6 * budget, rng)
    longueurs = [len(x) + 1 for x in tok(phrases, add_special_tokens=False)["input_ids"]]
    gardees, n = [], fixe
    for p, l in zip(phrases, longueurs):
        if n + l > budget:
            break
        gardees.append(p)
        n += l
    places = sorted(rng.randint(0, len(gardees)) for _ in cachees)
    rang = next(i for i, c in enumerate(cachees) if attendus[0] in c)
    return places[rang] / max(len(gardees), 1), rang, len(cachees)


def tableau(valeurs, bornes):
    """Taux de réussite par tranche de `bornes` ; `valeurs` = liste de (grandeur, réussite)."""
    lignes = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        r = [ok for x, ok in valeurs if a <= x < b or (b == bornes[-1] and x == b)]
        lignes.append((a, b, len(r), sum(r) / len(r) if r else float("nan")))
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("resultats")
    ap.add_argument("--longueur", type=int, default=8000)
    a = ap.parse_args()
    sys.argv = sys.argv[:1]  # config.charger relit la ligne de commande
    res = json.load(open(a.resultats, encoding="utf-8"))
    cfg = config.charger(str(pathlib.Path(__file__).resolve().parent / "run.py"))
    tok = modeles.charger_tokenizer(cfg.modele.nom)
    livres = donnees_longues.livres_validation(cfg.evaluation.n_livres)
    graine0 = 0
    for fam in [t for t in cfg.taches if t["nom"] in res["calibrage"]["retenues"]]:
        cle = f"{fam['nom']}@{a.longueur}"
        bras = {b: res[b][cle]["succes"] for b in ("origine", "echelle_seule", "recette") if cle in res.get(b, {})}
        n = len(bras["recette"])
        info = [profondeur(tok, fam, a.longueur, graine0 + i, livres) for i in range(n)]
        print(f"\n== {cle} (n = {n}) : taux par quartile de profondeur de l'aiguille interrogée (0 = début du texte)")
        print(f"{'tranche':>14} {'n':>4} " + " ".join(f"{b:>14}" for b in bras))
        bornes = [0, 0.25, 0.5, 0.75, 1.0]
        par_bras = {b: tableau([(p[0], bool(s)) for p, s in zip(info, v)], bornes) for b, v in bras.items()}
        for k, (lo, hi, nk, _) in enumerate(par_bras["recette"]):
            print(f"{lo:>6.2f}-{hi:<6.2f} {nk:>4} " + " ".join(f"{par_bras[b][k][3]:>14.2f}" for b in bras))
        if info[0][2] > 1:
            print(f"-- par rang de l'aiguille interrogée parmi les {info[0][2]} clés (0 = la première dans le texte)")
            for r in range(info[0][2]):
                sel = [(p[1], bool(s)) for p, s in zip(info, bras["recette"]) if p[1] == r]
                ok = sum(x[1] for x in sel)
                print(f"   rang {r} : n = {len(sel)}, recette {ok / max(len(sel), 1):.2f}")
        # réussites croisées recette contre mise à l'échelle seule
        r, e = bras["recette"], bras["echelle_seule"]
        print(f"-- recette seule {sum(x and not y for x, y in zip(r, e))}, mise à l'échelle seule {sum(y and not x for x, y in zip(r, e))}, "
              f"les deux {sum(x and y for x, y in zip(r, e))}, aucune {sum(not x and not y for x, y in zip(r, e))}")


if __name__ == "__main__":
    main()
