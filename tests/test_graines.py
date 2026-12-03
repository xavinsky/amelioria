import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

RACINE = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("graines", RACINE / "scripts" / "graines.py")
graines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graines)

# Exemple factice : le critère est manqué à partir de la graine 43.
EXEMPLE = """import json, pathlib, sys
sortie = pathlib.Path(sys.argv[sys.argv.index("--sortie") + 1])
graine = int(next(a for a in sys.argv if a.startswith("graine=")).split("=")[1])
sortie.mkdir(parents=True, exist_ok=True)
(sortie / "resultats.json").write_text(json.dumps({"critere": {"atteint": int(graine < 43)}}))
"""


class ArretSurCritere(unittest.TestCase):
    def lancer(self, *options) -> dict:
        with tempfile.TemporaryDirectory() as d:
            racine = pathlib.Path(d)
            (racine / "ex").mkdir()
            (racine / "ex" / "run.py").write_text(EXEMPLE)
            argv = ["graines.py", "ex", "--n", "3", "--python", sys.executable, *options]
            with mock.patch.object(graines, "RACINE", racine), mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                graines.main()
            dossier = next((racine / "sorties").glob("*--graines"))
            return json.loads((dossier / "resultats.json").read_text())

    def test_arrete_apres_la_premiere_graine_manquee(self):
        r = self.lancer()
        self.assertEqual((r["graines"], r["arret_critere_manque"]), ([42, 43], 43))

    def test_toutes_calcule_chaque_graine(self):
        r = self.lancer("--toutes")
        self.assertEqual((r["graines"], r["arret_critere_manque"]), ([42, 43, 44], None))


if __name__ == "__main__":
    unittest.main()
