"""Extension de contexte démontrée sur des tâches de récupération : le script commun (recette.py), avec la configuration de ce dossier."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import recette

if __name__ == "__main__":
    recette.main(__file__)
