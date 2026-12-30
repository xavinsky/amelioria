"""Calibrage des familles de tâches sur le modèle d'origine seul : écrit calibrage.json dans ce dossier."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import recette

if __name__ == "__main__":
    recette.calibrer(__file__)
