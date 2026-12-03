"""Répète un exemple sur plusieurs graines et agrège ses métriques : moyenne, écart type, minimum, maximum.

    python3 scripts/graines.py <dossier de l'exemple> [--n 3] [--debut 42] [--etiquette nom] [--quick] [--reprendre] [--toutes] [--set cle=val ...] [--python .venv/bin/python]

Graines 42, 43, ... (ou `--debut` G, G+1, ...) : 42 reproduit l'exécution par défaut. Chaque exécution écrit dans
sorties/<exemple>--graine-<g>/ ; l'agrégat va dans sorties/<exemple>--graines/resultats.json (`--graines-<g1>-<g2>`
quand `--debut` n'est pas 42). `--etiquette` ajoute un suffixe aux dossiers quand `--set` change le réglage. La graine change
l'initialisation, l'ordre des données d'entraînement et les tirages aléatoires ; les jeux de test restent les
mêmes. `--reprendre` relit le resultats.json d'une graine déjà calculée au lieu de la relancer. Utilisé par
`make graines`.

Une démonstration vaut sur chaque graine : dès qu'une exécution complète rapporte `critere.atteint` à 0, les graines
suivantes ne sont pas calculées et l'agrégat porte sur les graines mesurées. `--toutes` les calcule toutes ; le test
rapide (`--quick`) aussi.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

RACINE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from commun import preuve  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("chemin", help="dossier de l'exemple, ex. 13-extension-vocabulaire ou 02-.../variantes/vision")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--debut", type=int, default=42, help="première graine")
    p.add_argument("--etiquette", default="", help="suffixe des dossiers de sortie, pour un autre réglage du même exemple")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--reprendre", action="store_true", help="garde les graines dont le resultats.json existe déjà")
    p.add_argument("--toutes", action="store_true", help="calcule toutes les graines même après un critère manqué")
    a = p.parse_args()

    nom = a.chemin.strip("/").replace("/", "--") + ("-quick" if a.quick else "") + (f"-{a.etiquette}" if a.etiquette else "")
    resultats, mesurees, arret = [], [], None
    for graine in range(a.debut, a.debut + a.n):
        sortie = RACINE / "sorties" / f"{nom}--graine-{graine}"
        cmd = [a.python, str(RACINE / a.chemin / "run.py"), "--sortie", str(sortie), "--set", f"graine={graine}",
               "--set", "sauvegarder=false"] + (["--quick"] if a.quick else [])
        for s in a.set:
            cmd += ["--set", s]
        if a.reprendre and (sortie / "resultats.json").exists():
            print(f"[graines] graine {graine} : déjà calculée, relue dans {sortie}", flush=True)
        else:
            print(f"[graines] graine {graine} : {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
        resultats.append(json.loads((sortie / "resultats.json").read_text(encoding="utf-8")))
        mesurees.append(graine)
        if not (a.quick or a.toutes) and (resultats[-1].get("critere") or {}).get("atteint") == 0:
            arret = graine
            break

    agregat = preuve.agreger_graines(resultats)
    suffixe = "" if a.debut == 42 else f"-{a.debut}-{a.debut + a.n - 1}"
    dossier = RACINE / "sorties" / f"{nom}--graines{suffixe}"
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "resultats.json").write_text(json.dumps({"methode": a.chemin, "graines": mesurees, "graines_prevues": a.n,
                                                        "arret_critere_manque": arret, "metriques": agregat},
                                                       ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    larg = max(len(k) for k in agregat)
    print("\n" + "=" * 70 + f"\nGRAINES — {a.chemin} ({len(mesurees)} exécutions sur {a.n} prévues)")
    print(f"{'metrique'.ljust(larg)} | {'moyenne ± écart type':>22} | {'min':>8} | {'max':>8}")
    for k, v in agregat.items():
        print(f"{k.ljust(larg)} | {v['moyenne']:>12} ± {v['ecart_type']:<7} | {v['min']:>8} | {v['max']:>8}")
    print(f"\nagrégat : {dossier / 'resultats.json'}\n" + "=" * 70)
    if arret is not None and len(mesurees) < a.n:
        print(f"[graines] ARRÊT : critère manqué à la graine {arret}, {a.n - len(mesurees)} graine(s) non calculée(s) "
              "(--toutes pour les calculer)")


if __name__ == "__main__":
    main()
