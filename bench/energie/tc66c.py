#!/usr/bin/env python3
"""Lecture directe du JT-TC66C par son port micro-USB (liaison série), sans dépendance.

Protocole (reconnu par la communauté, voir TheHWcave/TC66, savrcbl/tc66-serial, sigrok) :
  - port série CDC, 115200 bauds, 8 bits, sans parité, 2 bits d'arrêt ;
  - la commande ASCII « getva » renvoie 192 octets chiffrés en AES-256 ECB avec une clé fixe ;
  - une fois déchiffrés : trois blocs de 64 octets « pac1 », « pac2 », « pac3 » (petit boutiste).

AES est écrit ici en Python pur, pour tourner sur un Pi sans internet (ni pyserial, ni cryptography).
L'horodatage est celui de l'horloge de la machine qui lit : sur le Pi, c'est la même horloge que celle
des runs, donc plus aucun marqueur de synchronisation à chercher dans la courbe.

Usage :
  tc66c.py                         affiche une mesure par seconde jusqu'à Ctrl-C
  tc66c.py --secondes 30 --csv t.csv --hz 2
  tc66c.py --port /dev/ttyACM0     (Linux)   ou   --port /dev/cu.usbmodemXXXX   (macOS)
"""
import argparse
import csv
import glob
import os
import select
import struct
import sys
import termios
import threading
import time

CLE = bytes([0x58, 0x21, 0xfa, 0x56, 0x01, 0xb2, 0xf0, 0x26, 0x87, 0xff, 0x12, 0x04, 0x62, 0x2a, 0x4f, 0xb0,
             0x86, 0xf4, 0x02, 0x60, 0x81, 0x6f, 0x9a, 0x0b, 0xa7, 0xf1, 0x06, 0x61, 0x9a, 0xb8, 0x72, 0x88])
TAILLE_REPONSE = 192
COLONNES = ["epoch", "tension_V", "courant_A", "puissance_W", "resistance_ohm", "temp_C", "Dplus_V", "Dmoins_V",
            "g0_mAh", "g0_mWh", "g1_mAh", "g1_mWh", "latence_ms"]


# ----------------------------------------------------------------------------- AES-256 (ECB)
def _construire_sbox():
    sbox = [0] * 256
    p = q = 1
    while True:
        p = (p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)) & 0xFF
        q ^= (q << 1) & 0xFF
        q ^= (q << 2) & 0xFF
        q ^= (q << 4) & 0xFF
        if q & 0x80:
            q ^= 0x09
        rot = lambda x, n: ((x << n) | (x >> (8 - n))) & 0xFF
        sbox[p] = q ^ rot(q, 1) ^ rot(q, 2) ^ rot(q, 3) ^ rot(q, 4) ^ 0x63
        if p == 1:
            break
    sbox[0] = 0x63
    return sbox


SBOX = _construire_sbox()
INV_SBOX = [0] * 256
for _i, _v in enumerate(SBOX):
    INV_SBOX[_v] = _i


def _x2(a):
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1


def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _x2(a)
        b >>= 1
    return r


MUL = {k: [_mul(a, k) for a in range(256)] for k in (2, 3, 9, 11, 13, 14)}
_CACHE_CLES = {}


def _cles_de_tour(cle):
    if cle not in _CACHE_CLES:
        _CACHE_CLES[cle] = _calculer_cles_de_tour(cle)
    return _CACHE_CLES[cle]


def _calculer_cles_de_tour(cle):
    nk, nr = len(cle) // 4, len(cle) // 4 + 6
    w = [list(cle[4 * i:4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (nr + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = _x2(rcon)
        elif nk > 6 and i % nk == 4:
            t = [SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    return [sum(w[4 * r:4 * r + 4], []) for r in range(nr + 1)], nr


def _xor(a, b):
    return [x ^ y for x, y in zip(a, b)]


def _shift(s, inverse=False):
    n = [0] * 16
    for c in range(4):
        for r in range(4):
            if inverse:
                n[4 * ((c + r) % 4) + r] = s[4 * c + r]
            else:
                n[4 * c + r] = s[4 * ((c + r) % 4) + r]
    return n


def _mix(s, inverse=False):
    n = []
    if inverse:
        m9, m11, m13, m14 = MUL[9], MUL[11], MUL[13], MUL[14]
        for c in range(0, 16, 4):
            a0, a1, a2, a3 = s[c:c + 4]
            n += [m14[a0] ^ m11[a1] ^ m13[a2] ^ m9[a3], m9[a0] ^ m14[a1] ^ m11[a2] ^ m13[a3],
                  m13[a0] ^ m9[a1] ^ m14[a2] ^ m11[a3], m11[a0] ^ m13[a1] ^ m9[a2] ^ m14[a3]]
    else:
        m2, m3 = MUL[2], MUL[3]
        for c in range(0, 16, 4):
            a0, a1, a2, a3 = s[c:c + 4]
            n += [m2[a0] ^ m3[a1] ^ a2 ^ a3, a0 ^ m2[a1] ^ m3[a2] ^ a3,
                  a0 ^ a1 ^ m2[a2] ^ m3[a3], m3[a0] ^ a1 ^ a2 ^ m2[a3]]
    return n


def aes_bloc(bloc, cle, dechiffrer=False):
    rk, nr = _cles_de_tour(cle)
    s = list(bloc)
    if not dechiffrer:
        s = _xor(s, rk[0])
        for r in range(1, nr):
            s = _xor(_mix(_shift([SBOX[b] for b in s])), rk[r])
        return bytes(_xor(_shift([SBOX[b] for b in s]), rk[nr]))
    s = _xor(s, rk[nr])
    for r in range(nr - 1, 0, -1):
        s = _mix(_xor([INV_SBOX[b] for b in _shift(s, True)], rk[r]), True)
    return bytes(_xor([INV_SBOX[b] for b in _shift(s, True)], rk[0]))


def aes_ecb(donnees, cle=CLE, dechiffrer=False):
    if len(donnees) % 16:
        raise ValueError("longueur non multiple de 16")
    return b"".join(aes_bloc(donnees[i:i + 16], cle, dechiffrer) for i in range(0, len(donnees), 16))


# ----------------------------------------------------------------------------- paquet « getva »
def decoder(brut, complet=True):
    """192 octets chiffrés -> dict de grandeurs physiques. Lève ValueError si le paquet est invalide.

    complet=False ne déchiffre que le bloc pac1 (tension, courant, puissance) : trois fois moins de
    calcul, ce qui compte sur un Pi dont la consommation est justement ce qu'on mesure.
    """
    if len(brut) != TAILLE_REPONSE:
        raise ValueError(f"réponse de {len(brut)} octets au lieu de {TAILLE_REPONSE}")
    d = aes_ecb(brut if complet else brut[:64], dechiffrer=True)
    if d[0:4] != b"pac1" or (complet and (d[64:68], d[128:132]) != (b"pac2", b"pac3")):
        raise ValueError("blocs pac1/pac2/pac3 absents : clé ou trame incorrecte")
    p1 = struct.unpack("<4s4s4s13I", d[0:64])
    r = dict(modele=p1[1].decode(errors="replace"), version=p1[2].decode(errors="replace"), serie=p1[3],
             cycles=p1[11], tension_V=p1[12] * 1e-4, courant_A=p1[13] * 1e-5, puissance_W=p1[14] * 1e-4)
    if complet:
        p2 = struct.unpack("<4s15I", d[64:128])
        r.update(resistance_ohm=p2[1] * 1e-1, g0_mAh=p2[2], g0_mWh=p2[3], g1_mAh=p2[4], g1_mWh=p2[5],
                 temp_C=(-1 if p2[6] == 1 else 1) * p2[7], Dplus_V=p2[8] * 1e-2, Dmoins_V=p2[9] * 1e-2)
    return r


def construire(tension_V, courant_A, puissance_W, temp_C=25, resistance_ohm=0.0, modele=b"TC66", version=b"1.14"):
    """Fabrique une réponse chiffrée (pour les tests et le simulateur)."""
    p1 = struct.pack("<4s4s4s13I", b"pac1", modele, version, 12345, *([0] * 7), 1, round(tension_V * 1e4),
                     round(courant_A * 1e5), round(puissance_W * 1e4), 0)
    p2 = struct.pack("<4s15I", b"pac2", round(resistance_ohm * 10), 0, 0, 0, 0, 1 if temp_C < 0 else 0,
                     abs(round(temp_C)), 0, 0, 0, 0, 0, 0, 0, 0)
    p3 = struct.pack("<4s15I", b"pac3", *([0] * 15))
    return aes_ecb(p1 + p2 + p3)


# ----------------------------------------------------------------------------- port série (termios)
def trouver_port():
    motifs = ["/dev/ttyACM*", "/dev/tc66*", "/dev/cu.usbmodem*", "/dev/tty.usbmodem*"]
    trouves = [p for m in motifs for p in sorted(glob.glob(m))]
    if not trouves:
        raise OSError("aucun port série trouvé (câble micro-USB branché sur le port de données du TC66C ?)")
    return trouves[0]


class TC66C:
    def __init__(self, port="auto", delai=2.0):
        self.port = trouver_port() if port == "auto" else port
        self.delai = delai
        self.fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | termios.CSTOPB
        a[4] = a[5] = termios.B115200
        a[6][termios.VMIN], a[6][termios.VTIME] = 0, 0
        termios.tcsetattr(self.fd, termios.TCSANOW, a)

    def fermer(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()

    def lire(self, complet=True):
        """Interroge le wattmètre et retourne (epoch, dict, latence_ms)."""
        termios.tcflush(self.fd, termios.TCIFLUSH)
        t0 = time.time()
        os.write(self.fd, b"getva")
        brut = b""
        fin = t0 + self.delai
        while len(brut) < TAILLE_REPONSE and time.time() < fin:
            if select.select([self.fd], [], [], max(0.0, fin - time.time()))[0]:
                brut += os.read(self.fd, TAILLE_REPONSE - len(brut))
        t1 = time.time()
        if len(brut) < TAILLE_REPONSE:
            raise TimeoutError(f"pas de réponse du TC66C sur {self.port} ({len(brut)} octets reçus)")
        return t1, decoder(brut, complet), (t1 - t0) * 1000


class Echantillonneur(threading.Thread):
    """Interroge le TC66C en boucle et garde les mesures en mémoire (et dans un CSV si demandé)."""

    def __init__(self, tc, hz=2.0, chemin_csv=None, complet_tous=30):
        super().__init__(daemon=True)
        self.tc, self.periode, self.complet_tous = tc, 1.0 / hz, complet_tous
        self.mesures = []          # [(epoch, tension, courant, puissance)]
        self.erreurs = 0
        self.arret = threading.Event()
        self.verrou = threading.Lock()
        self.f = open(chemin_csv, "w", newline="") if chemin_csv else None
        self.w = csv.writer(self.f) if self.f else None
        if self.w:
            self.w.writerow(COLONNES)

    def run(self):
        prochain = time.monotonic()
        n = 0
        while not self.arret.is_set():
            try:
                t, d, lat = self.tc.lire(complet=(n % self.complet_tous == 0))
                n += 1
                with self.verrou:
                    self.mesures.append((t, d["tension_V"], d["courant_A"], d["puissance_W"]))
                if self.w:
                    self.w.writerow([f"{t:.3f}"] + [round(d.get(c, ""), 6) if isinstance(d.get(c), float) else d.get(c, "")
                                                    for c in COLONNES[1:12]] + [f"{lat:.0f}"])
                    self.f.flush()
            except (TimeoutError, ValueError, OSError):
                self.erreurs += 1
            prochain += self.periode
            attente = prochain - time.monotonic()
            if attente > 0:
                self.arret.wait(attente)
            else:
                prochain = time.monotonic()

    def arreter(self):
        self.arret.set()
        self.join(timeout=5)
        if self.f:
            self.f.close()

    def copie(self):
        with self.verrou:
            return list(self.mesures)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="auto")
    ap.add_argument("--hz", type=float, default=2.0, help="fréquence d'interrogation (défaut 2)")
    ap.add_argument("--secondes", type=float, default=0, help="durée ; 0 = jusqu'à Ctrl-C")
    ap.add_argument("--csv", help="écrit toutes les mesures dans ce fichier")
    a = ap.parse_args()
    with TC66C(a.port) as tc:
        t, d, lat = tc.lire()
        print(f"{d['modele']} v{d['version']} n°{d['serie']} sur {tc.port}  (réponse en {lat:.0f} ms)")
        e = Echantillonneur(tc, a.hz, a.csv)
        e.start()
        debut = time.time()
        try:
            while not a.secondes or time.time() - debut < a.secondes:
                time.sleep(1)
                m = e.copie()
                if m:
                    print(f"{m[-1][1]:.4f} V  {m[-1][2]:.5f} A  {m[-1][3]:.4f} W   ({len(m)} mesures, {e.erreurs} erreurs)")
        except KeyboardInterrupt:
            pass
        e.arreter()
        m = e.copie()
        if len(m) > 2:
            ecarts = sorted(b[0] - a_[0] for a_, b in zip(m, m[1:]))
            print(f"{len(m)} mesures ; intervalle médian {ecarts[len(ecarts) // 2] * 1000:.0f} ms")


if __name__ == "__main__":
    main()
