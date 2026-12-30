"""Élagage d'un modèle spécialisé, variante specialiste-banking77 : le script de la variante `specialiste`, avec la configuration de ce dossier."""

import importlib.util
import pathlib
import sys

specialiste = pathlib.Path(__file__).resolve().parents[1] / "specialiste"
sys.path.insert(0, str(specialiste))
spec = importlib.util.spec_from_file_location("specialiste_run", specialiste / "run.py")
specialiste_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(specialiste_run)

if __name__ == "__main__":
    specialiste_run.main(__file__)
