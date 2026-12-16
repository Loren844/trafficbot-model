#!/usr/bin/env python3
"""Synchronise les traces du JT-TC66C avec les runs de run_case.sh et calcule la puissance par run.

Principe : chaque run commence par un marqueur (5 s de charge CPU) qui fait monter la puissance de
plus de 1,5 W. On repère ces montées dans la courbe du TC66C, on en déduit le décalage entre l'heure
du TC66C (secondes depuis le début de l'enregistrement) et l'heure Unix du Pi (heures.txt), puis on
moyenne la puissance sur la fenêtre CAS_DEBUT..CAS_FIN, sans le premier ni le dernier échantillon.

Usage :
  analyse_energie.py --runs logs/raw/pi5_hailo \
      --export serie0_pipe6=logs/raw/power_tc66c/serie0_5runs_20261202.xlsx \
      --export serie1_b99=logs/raw/power_tc66c/serie1_6runs_20261202.xlsx \
      --out logs/processed
Sortie : power_samples.csv (une ligne par échantillon) et power_runs_summary.csv (une ligne par run).
"""
import argparse
import csv
import glob
import os
import re
import statistics as st
import xml.etree.ElementTree as ET
import zipfile

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SEUIL_MONTEE_W = 1.5
CLES = ("MARQUEUR_DEBUT", "MARQUEUR_FIN", "CAS_DEBUT", "CAS_FIN")


def lire_xlsx(chemin):
    """Retourne [(t_s, V, A)] d'un export de l'application TC66C (4 lignes d'en-tête)."""
    z = zipfile.ZipFile(chemin)
    partages = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            partages.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    feuille = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    lignes = []
    for r in ET.fromstring(z.read(feuille)).iter("{%s}row" % NS["m"]):
        ligne = []
        for c in r.findall("m:c", NS):
            v, t = c.find("m:v", NS), c.get("t")
            val = None if v is None else v.text
            if t == "s" and val is not None:
                val = partages[int(val)]
            ligne.append(val)
        lignes.append(ligne)
    return [(float(a), float(b), float(c)) for a, b, c in lignes[4:]]


def lire_run(dossier):
    nom = os.path.basename(dossier.rstrip("/"))
    h = {}
    for l in open(os.path.join(dossier, "heures.txt")):
        p = l.split()
        if len(p) == 2 and p[0] in CLES:
            h[p[0]] = float(p[1])
    if len(h) < 4:
        return None
    sortie_f = os.path.join(dossier, "sortie_commande.txt")
    sortie = open(sortie_f, errors="ignore").read() if os.path.exists(sortie_f) else ""
    img = re.search(r"frames displayed (\d+), dropped (\d+)", sortie)
    hailo = re.search(r"Frames count: (\d+)\s+FPS: ([\d.]+)", sortie)
    sys_rows = [l.strip().split(",") for l in open(os.path.join(dossier, "systeme.csv"))][1:]
    temps = [float(x[1]) for x in sys_rows if x[1]]
    freqs = [int(x[2]) for x in sys_rows if x[2]]
    return dict(
        run=nom, cas=nom.split("_2026")[0], h=h,
        images=int(img.group(1)) if img else (int(hailo.group(1)) if hailo else ""),
        perdues=int(img.group(2)) if img else "",
        fps_hailo=float(hailo.group(2)) if hailo else None,
        tmax=max(temps), fmin=min(freqs), fmax=max(freqs),
        throttle=sum(1 for x in sys_rows if x[3] not in ("0x0", "")))


def aligner(runs, montees, n_ech):
    """Cherche le décalage (heure Unix - t) qui apparie le plus de marqueurs à des montées."""
    meilleur = (None, [])
    for r0 in runs:
        for u in montees:
            off = r0["h"]["MARQUEUR_DEBUT"] - (u - 0.5)
            ok = [r for r in runs
                  if 0 <= r["h"]["MARQUEUR_DEBUT"] - off <= n_ech
                  and any(abs(r["h"]["MARQUEUR_DEBUT"] - off + 0.5 - x) <= 2 for x in montees)]
            if len(ok) > len(meilleur[1]):
                meilleur = (off, ok)
    return meilleur


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="dossier contenant les dossiers de runs")
    ap.add_argument("--export", action="append", required=True, metavar="NOM=FICHIER.xlsx")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [r for d in sorted(glob.glob(os.path.join(a.runs, "*_2*_*"))) if (r := lire_run(d))]
    runs.sort(key=lambda r: r["h"]["MARQUEUR_DEBUT"])
    echantillons, resume = [], []
    for spec in a.export:
        nom, chemin = spec.split("=", 1)
        data = lire_xlsx(chemin)
        P = [v * i for _, v, i in data]
        montees = [k for k in range(1, len(P)) if P[k] - P[k - 1] > SEUIL_MONTEE_W]
        off, ok = aligner(runs, montees, len(P))
        if off is None:
            print(f"{nom}: aucun run apparié"); continue
        print(f"{nom}: {len(data)} échantillons, {len(ok)} runs appariés")
        for k, (t, v, i) in enumerate(data):
            e, lab, ph = t + off, "", ""
            for r in ok:
                h = r["h"]
                if h["MARQUEUR_DEBUT"] <= e <= h["MARQUEUR_FIN"] + 0.5: lab, ph = r["run"], "marqueur"
                elif h["MARQUEUR_FIN"] + 0.5 < e < h["CAS_DEBUT"]: lab, ph = r["run"], "attente"
                elif h["CAS_DEBUT"] <= e <= h["CAS_FIN"]: lab, ph = r["run"], "mesure"
            echantillons.append([nom, int(t), v, i, round(v * i, 4), round(e, 1), lab, ph])
        for r in ok:
            h = r["h"]
            idx = [k for k, (t, _, _) in enumerate(data) if h["CAS_DEBUT"] <= t + off <= h["CAS_FIN"]][1:-1]
            w = [P[k] for k in idx]
            dur = h["CAS_FIN"] - h["CAS_DEBUT"]
            fps = r["fps_hailo"] if r["fps_hailo"] else (round(r["images"] / dur, 2) if r["images"] != "" else "")
            resume.append([r["run"], r["cas"], nom, len(w), round(dur, 1), round(st.mean(w), 3),
                           round(st.pstdev(w), 3), round(min(w), 3), round(max(w), 3), round(st.median(w), 3),
                           round(max(data[k][2] for k in idx), 4), r["images"], r["perdues"], fps,
                           r["tmax"], r["fmin"], r["fmax"], r["throttle"]])
    resume.sort(key=lambda x: x[0].split("_2026")[1])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "power_samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["export", "t_s", "tension_V", "courant_A", "puissance_W", "epoch_estime", "run", "phase"])
        w.writerows(echantillons)
    with open(os.path.join(a.out, "power_runs_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "cas", "export", "n_echantillons", "duree_s", "P_moy_W", "P_ecart_type_W", "P_min_W",
                    "P_max_W", "P_mediane_W", "I_max_A", "images", "images_perdues", "fps", "temp_max_C",
                    "arm_Hz_min", "arm_Hz_max", "lignes_throttled"])
        w.writerows(resume)
    print(f"{len(echantillons)} échantillons, {len(resume)} runs -> {a.out}")


if __name__ == "__main__":
    main()
