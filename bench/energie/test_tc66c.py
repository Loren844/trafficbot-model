#!/usr/bin/env python3
"""Tests sans matériel : AES, décodage du paquet, et lecture complète contre un faux TC66C (pseudo-terminal)."""
import os
import pty
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import tc66c  # noqa: E402


class FauxTC66C(threading.Thread):
    """Répond « getva » par un paquet chiffré, comme le vrai appareil."""

    def __init__(self, volts=5.08, amperes=0.5):
        super().__init__(daemon=True)
        self.maitre, esclave = pty.openpty()
        self.chemin = os.ttyname(esclave)
        self._esclave = esclave
        self.volts, self.amperes = volts, amperes
        self.requetes = 0
        self.actif = True

    def run(self):
        import select
        while self.actif:
            if select.select([self.maitre], [], [], 0.1)[0]:
                if os.read(self.maitre, 64).startswith(b"getva"):
                    self.requetes += 1
                    p = self.volts * self.amperes
                    os.write(self.maitre, tc66c.construire(self.volts, self.amperes, p, temp_C=-3))


class TestAES(unittest.TestCase):
    def test_vecteur_fips197_aes256(self):
        cle = bytes(range(32))
        clair = bytes.fromhex("00112233445566778899aabbccddeeff")
        chiffre = bytes.fromhex("8ea2b7ca516745bfeafc49904b496089")
        self.assertEqual(tc66c.aes_ecb(clair, cle), chiffre)
        self.assertEqual(tc66c.aes_ecb(chiffre, cle, dechiffrer=True), clair)

    def test_aller_retour_plusieurs_blocs(self):
        donnees = bytes(range(192))
        self.assertEqual(tc66c.aes_ecb(tc66c.aes_ecb(donnees), dechiffrer=True), donnees)


class TestPaquet(unittest.TestCase):
    def test_decodage(self):
        d = tc66c.decoder(tc66c.construire(5.0836, 0.76553, 3.8914, temp_C=-4, resistance_ohm=6.6))
        self.assertAlmostEqual(d["tension_V"], 5.0836, places=4)
        self.assertAlmostEqual(d["courant_A"], 0.76553, places=5)
        self.assertAlmostEqual(d["puissance_W"], 3.8914, places=4)
        self.assertEqual(d["temp_C"], -4)
        self.assertEqual(d["modele"], "TC66")

    def test_paquet_invalide(self):
        with self.assertRaises(ValueError):
            tc66c.decoder(b"\x00" * 192)
        with self.assertRaises(ValueError):
            tc66c.decoder(b"\x00" * 10)


class TestSerie(unittest.TestCase):
    def test_lecture_et_echantillonneur(self):
        faux = FauxTC66C(5.08, 0.5)
        faux.start()
        try:
            with tc66c.TC66C(faux.chemin) as tc:
                _, d, _ = tc.lire()
                self.assertAlmostEqual(d["puissance_W"], 2.54, places=3)
                with tempfile.TemporaryDirectory() as tmp:
                    e = tc66c.Echantillonneur(tc, hz=10, chemin_csv=f"{tmp}/t.csv")
                    e.start()
                    e.arret.wait(1.5)
                    e.arreter()
                    m = e.copie()
                    self.assertGreaterEqual(len(m), 8)
                    self.assertEqual(e.erreurs, 0)
                    lignes = open(f"{tmp}/t.csv").read().strip().split("\n")
                    self.assertEqual(lignes[0].split(",")[0], "epoch")
                    self.assertEqual(len(lignes) - 1, len(m))
        finally:
            faux.actif = False

    def test_campagne_complete(self):
        """mesurer.py de bout en bout avec le faux TC66C et des cas de 2 s."""
        faux = FauxTC66C(5.08, 0.5)
        faux.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cas = f"{tmp}/cas.json"
                open(cas, "w").write('{"machine":"test","repetitions":2,"repos_s":1,"cas":['
                                     '{"nom":"idle","commande":["sleep","2"]},'
                                     '{"nom":"charge","commande":["python3","-c","import time;time.sleep(2)"]}]}')
                r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "mesurer.py"),
                                    "--cas", cas, "--port", faux.chemin, "--hz", "8", "--sortie", f"{tmp}/sortie"],
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                for f in ("echantillons.csv", "resume_runs.csv", "resume_cas.csv", "meta.json"):
                    self.assertTrue(os.path.exists(f"{tmp}/sortie/{f}"), f)
                runs = open(f"{tmp}/sortie/resume_runs.csv").read().strip().split("\n")
                self.assertEqual(len(runs) - 1, 4)
                self.assertIn(",2.54,", open(f"{tmp}/sortie/resume_runs.csv").read())
        finally:
            faux.actif = False

    def test_run_en_echec_exclu(self):
        """Une commande qui échoue est signalée et n'entre pas dans les statistiques."""
        faux = FauxTC66C(5.08, 0.5)
        faux.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cas = f"{tmp}/cas.json"
                open(cas, "w").write('{"machine":"test","repetitions":1,"repos_s":1,"cas":['
                                     '{"nom":"idle","commande":["sleep","2"]},'
                                     '{"nom":"panne","commande":["python3","-c","raise SystemExit(3)"]}]}')
                r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "mesurer.py"),
                                    "--cas", cas, "--port", faux.chemin, "--hz", "8", "--sortie", f"{tmp}/sortie"],
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("ATTENTION", r.stdout)
                resume = open(f"{tmp}/sortie/resume_cas.csv").read()
                self.assertIn("idle", resume)
                self.assertNotIn("panne", resume)
        finally:
            faux.actif = False


if __name__ == "__main__":
    unittest.main()
