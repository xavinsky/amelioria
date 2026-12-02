"""Extension de contexte à ×8 par PoSE : le script de l'exemple, avec la configuration de ce dossier."""

import importlib.util
import pathlib
import sys

dossier = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(dossier))
spec = importlib.util.spec_from_file_location("extension_contexte", dossier / "run.py")
extension_contexte = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extension_contexte)

if __name__ == "__main__":
    extension_contexte.main(__file__)
