#!/usr/bin/env python3
"""Campagne de mesure d'énergie complète, avec le TC66C branché par son port micro-USB.

À lancer sur la machine qui reçoit le câble micro-USB (idéalement le Pi mesuré : les horodatages du
wattmètre et des runs viennent alors de la même horloge, sans marqueur de synchronisation).

Pour chaque cas du fichier JSON (idle, caméra, CPU, Hailo, pipeline...), répété N fois en alternance,
le script enregistre :
  - la puissance du TC66C (tension, courant, puissance, 1 fois par seconde) ;
  - la température, la fréquence ARM, le throttling, le ventilateur et le PMIC (Pi 5) à 1 Hz ;
  - la sortie de la commande, d'où il tire le nombre d'images et les FPS (rpicam, hailortcli).
Il calcule ensuite, par run puis par cas : puissance moyenne et médiane, énergie, surcoût par rapport
à l'idle, énergie par image, médiane et écart interquartile sur les répétitions.
Un run dont la commande échoue est signalé, marqué valide=0 et exclu de ces statistiques.

Usage :
  mesurer.py --cas cas/pi5.json                         (port série détecté tout seul)
  mesurer.py --cas cas/pi4.json --repetitions 5
  mesurer.py --cas cas/pi4.json --port /dev/ttyACM0 --sortie ~/bench/campagne_pi4

Format du fichier de cas :
  {"machine": "pi4", "repetitions": 3, "repos_s": 60,
   "cas": [{"nom": "idle", "commande": ["sleep", "120"]},
           {"nom": "cpu4", "commande": ["python3", "{dir}/burn.py", "60", "4"]}]}
  « {dir} » est remplacé par le dossier de ce script. Un cas peut aussi donner "images": N (nombre
  d'inférences connu) et "timeout_s".
"""
import argparse
import csv
import datetime
import glob
import json
import os
import platform
import re
import shlex
import statistics as st
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tc66c  # noqa: E402


def lancer(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def instantane_systeme():
    """(température °C, fréquence ARM Hz, throttled, ventilateur tr/min), vides si indisponibles."""
    temp = re.search(r"[\d.]+", lancer(["vcgencmd", "measure_temp"]))
    if temp:
        temp = temp.group()
    else:
        try:
            temp = f"{int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000:.1f}"
        except (OSError, ValueError):
            temp = ""
    arm = lancer(["vcgencmd", "measure_clock", "arm"]).split("=")[-1]
    thr = lancer(["vcgencmd", "get_throttled"]).split("=")[-1]
    fan = ""
    for f in glob.glob("/sys/class/hwmon/hwmon*/fan1_input"):
        try:
            fan = open(f).read().strip()
        except OSError:
            pass
    return temp, arm, thr, fan


class JournalSysteme(threading.Thread):
    def __init__(self, dossier, pmic):
        super().__init__(daemon=True)
        self.arret = threading.Event()
        self.dossier, self.pmic = dossier, pmic

    def run(self):
        with open(os.path.join(self.dossier, "systeme.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "temp_C", "arm_Hz", "throttled", "fan_rpm"])
            pm = open(os.path.join(self.dossier, "pmic.txt"), "w") if self.pmic else None
            while not self.arret.is_set():
                w.writerow([f"{time.time():.3f}", *instantane_systeme()])
                f.flush()
                if pm:
                    pm.write(f"# {time.time():.3f}\n{lancer(['vcgencmd', 'pmic_read_adc'])}\n")
                self.arret.wait(1.0)
            if pm:
                pm.close()


def lire_systeme(dossier):
    out = {"tmax": "", "fmin": "", "fmax": "", "thr": ""}
    try:
        lignes = list(csv.DictReader(open(os.path.join(dossier, "systeme.csv"))))
    except OSError:
        return out
    t = [float(r["temp_C"]) for r in lignes if r["temp_C"]]
    fr = [int(r["arm_Hz"]) for r in lignes if r["arm_Hz"].isdigit()]
    if t:
        out["tmax"] = max(t)
    if fr:
        out["fmin"], out["fmax"] = min(fr), max(fr)
    thr = [r["throttled"] for r in lignes if r["throttled"]]
    if thr:
        out["thr"] = sum(1 for x in thr if x != "0x0")
    return out


def lire_images(texte, cas):
    """(images, perdues, fps) d'après la sortie de rpicam ou de hailortcli, ou le champ « images » du cas."""
    img = re.search(r"frames displayed (\d+), dropped (\d+)", texte)
    if img:
        return int(img.group(1)), int(img.group(2)), ""
    hailo = re.search(r"Frames count: (\d+)\s+FPS: ([\d.]+)", texte)
    if hailo:
        return int(hailo.group(1)), "", float(hailo.group(2))
    return cas.get("images", ""), "", ""


def quartiles(x):
    if len(x) < 2:
        return (x[0], x[0]) if x else ("", "")
    q = st.quantiles(x, n=4, method="inclusive")
    return q[0], q[2]


def arrondi(v, n=3):
    return round(v, n) if isinstance(v, float) else v


def metadonnees(args, cfg, info):
    def lu(p):
        try:
            return open(p).read().replace("\0", "").strip()
        except OSError:
            return ""
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": cfg.get("machine", ""), "hote": platform.node(), "noyau": platform.release(),
        "modele": lu("/proc/device-tree/model"),
        "governor": lu("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "eth0": lu("/sys/class/net/eth0/operstate"),
        "wifi": lancer(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"]).replace("\n", " ; "),
        "tc66c": info, "hz": args.hz, "port": args.port,
        "commit": lancer(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cas", required=True, help="fichier JSON des cas à mesurer")
    ap.add_argument("--port", default="auto", help="port série du TC66C (défaut : détection)")
    ap.add_argument("--hz", type=float, default=1.0,
                    help="interrogations du TC66C par seconde (défaut 1 : au-delà, la lecture USB ajoute de la puissance à la mesure)")
    ap.add_argument("--repetitions", type=int, help="remplace la valeur du fichier de cas")
    ap.add_argument("--repos", type=float, help="secondes de repos entre deux runs (remplace le fichier)")
    ap.add_argument("--sortie", help="dossier de résultats (défaut : ~/bench/campagne_<machine>_<date>)")
    ap.add_argument("--sans-pmic", action="store_true", help="ne pas relever vcgencmd pmic_read_adc")
    args = ap.parse_args()

    cfg = json.load(open(args.cas))
    reps = args.repetitions or cfg.get("repetitions", 3)
    repos = args.repos if args.repos is not None else cfg.get("repos_s", 60)
    sortie = os.path.expanduser(args.sortie or f"~/bench/campagne_{cfg.get('machine', 'machine')}_"
                                f"{datetime.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(os.path.join(sortie, "runs"), exist_ok=True)
    dossier_script = os.path.dirname(os.path.abspath(__file__))
    pmic = not args.sans_pmic and bool(lancer(["vcgencmd", "pmic_read_adc"]))

    try:
        tc = tc66c.TC66C(args.port)
        _, info, lat = tc.lire()
    except (OSError, TimeoutError, ValueError) as e:
        sys.exit(f"TC66C injoignable : {e}\nVérifier le câble micro-USB (port de données du wattmètre) et "
                 f"que l'application TC66C n'est pas connectée en même temps.")
    print(f"TC66C {info['modele']} v{info['version']} n°{info['serie']} sur {tc.port} ({lat:.0f} ms par lecture)")
    print(f"{info['tension_V']:.3f} V, {info['courant_A']:.4f} A, {info['puissance_W']:.3f} W au départ")
    meta = metadonnees(args, cfg, {k: info[k] for k in ("modele", "version", "serie")})
    meta["port"] = tc.port
    json.dump(meta, open(os.path.join(sortie, "meta.json"), "w"), indent=2, ensure_ascii=False)

    ech = tc66c.Echantillonneur(tc, args.hz, os.path.join(sortie, "tc66c_brut.csv"))
    ech.start()
    time.sleep(3)
    runs = []
    n = 0
    total = reps * len(cfg["cas"])
    try:
        for rep in range(1, reps + 1):
            for cas in cfg["cas"]:
                n += 1
                nom = cas["nom"]
                dossier = os.path.join(sortie, "runs", f"{n:02d}_{nom}_rep{rep}")
                os.makedirs(dossier, exist_ok=True)
                cmd = [c.replace("{dir}", dossier_script) for c in
                       (shlex.split(cas["commande"]) if isinstance(cas["commande"], str) else cas["commande"])]
                print(f"[{n}/{total}] {nom} (répétition {rep}/{reps}) : {' '.join(cmd)}", flush=True)
                jr = JournalSysteme(dossier, pmic)
                jr.start()
                time.sleep(1)
                t0 = time.time()
                with open(os.path.join(dossier, "sortie_commande.txt"), "w") as f:
                    try:
                        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                              timeout=cas.get("timeout_s", 3600)).returncode
                    except (OSError, subprocess.TimeoutExpired) as e:
                        f.write(f"\nERREUR : {e}\n")
                        code = -1
                t1 = time.time()
                if code != 0:
                    print(f"  ATTENTION : la commande a échoué (code {code}), run exclu des résultats. "
                          f"Voir {dossier}/sortie_commande.txt", flush=True)
                time.sleep(1)
                jr.arret.set()
                jr.join(timeout=5)
                runs.append(dict(n=n, nom=nom, rep=rep, t0=t0, t1=t1, code=code, dossier=dossier, cas=cas))
                if n < total:
                    time.sleep(repos)
    except KeyboardInterrupt:
        print("interrompu : calcul des résultats sur les runs terminés")
    ech.arreter()
    mesures = ech.copie()

    # ----- calculs
    lignes, par_cas = [], {}
    for r in runs:
        fen = [m for m in mesures if r["t0"] <= m[0] <= r["t1"]]
        fen = fen[1:-1] if len(fen) > 2 else fen
        r["fen"] = fen
        dur = r["t1"] - r["t0"]
        p = [m[3] for m in fen]
        texte = open(os.path.join(r["dossier"], "sortie_commande.txt"), errors="ignore").read()
        r["images"], r["perdues"], r["fps"] = lire_images(texte, r["cas"])
        if r["images"] != "" and r["fps"] == "" and dur > 0:
            r["fps"] = r["images"] / dur
        r["pmoy"] = st.mean(p) if p else None
        r["dur"] = dur
        r["sys"] = lire_systeme(r["dossier"])
    idle = [r["pmoy"] for r in runs if r["nom"] == "idle" and r["code"] == 0 and r["pmoy"] is not None]
    p_idle = st.mean(idle) if idle else None
    for r in runs:
        p = [m[3] for m in r["fen"]]
        i = [m[2] for m in r["fen"]]
        r["surcout"] = (r["pmoy"] - p_idle if (r["code"] == 0 and p_idle is not None and r["pmoy"] is not None)
                        else "")
        r["emj"] = (r["surcout"] * r["dur"] / r["images"] * 1000
                    if r["surcout"] != "" and r["images"] not in ("", 0) else "")
        lignes.append([os.path.basename(r["dossier"]), r["nom"], r["rep"], f"{r['t0']:.3f}", arrondi(r["dur"], 1),
                       len(p), arrondi(st.mean(p)) if p else "", arrondi(st.pstdev(p)) if p else "",
                       arrondi(min(p)) if p else "", arrondi(max(p)) if p else "",
                       arrondi(st.median(p)) if p else "", arrondi(max(i), 4) if i else "",
                       arrondi(st.mean(p) * r["dur"], 1) if p else "", r["images"], r["perdues"],
                       arrondi(r["fps"], 2), arrondi(r["surcout"]), arrondi(r["emj"], 2), r["sys"]["tmax"],
                       r["sys"]["fmin"], r["sys"]["fmax"], r["sys"]["thr"], r["code"], int(r["code"] == 0)])
        if r["code"] == 0:
            par_cas.setdefault(r["nom"], []).append(r)
    with open(os.path.join(sortie, "resume_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "cas", "repetition", "t_debut_epoch", "duree_s", "n_echantillons", "P_moy_W",
                    "P_ecart_type_W", "P_min_W", "P_max_W", "P_mediane_W", "I_max_A", "energie_J", "images",
                    "images_perdues", "fps", "surcout_vs_idle_W", "energie_par_image_mJ", "temp_max_C",
                    "arm_Hz_min", "arm_Hz_max", "lignes_throttled", "code_retour", "valide"])
        w.writerows(lignes)

    with open(os.path.join(sortie, "echantillons.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "tension_V", "courant_A", "puissance_W", "run"])
        for m in mesures:
            lab = next((os.path.basename(r["dossier"]) for r in runs if r["t0"] <= m[0] <= r["t1"]), "")
            w.writerow([f"{m[0]:.3f}", m[1], m[2], m[3], lab])

    resume = []
    for nom, rs in par_cas.items():
        p = [r["pmoy"] for r in rs if r["pmoy"] is not None]
        q1, q3 = quartiles(p)
        s = [r["surcout"] for r in rs if r["surcout"] != ""]
        e = [r["emj"] for r in rs if r["emj"] != ""]
        fp = [r["fps"] for r in rs if r["fps"] != ""]
        tm = [r["sys"]["tmax"] for r in rs if r["sys"]["tmax"] != ""]
        resume.append([nom, len(rs), arrondi(st.median(p)) if p else "", arrondi(q1) if p else "",
                       arrondi(q3) if p else "", arrondi(min(p)) if p else "", arrondi(max(p)) if p else "",
                       arrondi(st.median(s)) if s else "", arrondi(st.median(e), 2) if e else "",
                       arrondi(st.median(fp), 2) if fp else "", max(tm) if tm else ""])
    with open(os.path.join(sortie, "resume_cas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cas", "repetitions", "P_mediane_W", "P_Q1_W", "P_Q3_W", "P_min_W", "P_max_W",
                    "surcout_mediane_W", "energie_par_image_mJ", "fps_median", "temp_max_C"])
        w.writerows(resume)

    ecarts = sorted(b[0] - a[0] for a, b in zip(mesures, mesures[1:]))
    meta["fin"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    meta["mesures_tc66c"] = len(mesures)
    meta["erreurs_lecture"] = ech.erreurs
    meta["intervalle_median_ms"] = round(ecarts[len(ecarts) // 2] * 1000) if ecarts else None
    meta["P_idle_W"] = arrondi(p_idle) if p_idle is not None else None
    meta["courant_max_A"] = max((m[2] for m in mesures), default=None)
    json.dump(meta, open(os.path.join(sortie, "meta.json"), "w"), indent=2, ensure_ascii=False)

    print(f"\nRésultats dans {sortie}")
    print(f"{len(mesures)} mesures TC66C, intervalle médian {meta['intervalle_median_ms']} ms, "
          f"{ech.erreurs} erreurs de lecture, courant max {meta['courant_max_A']} A")
    print(f"{'cas':<20}{'rep':>4}{'P médiane':>11}{'Q1':>8}{'Q3':>8}{'surcoût':>9}{'mJ/image':>10}{'FPS':>8}{'T max':>7}")
    for l in resume:
        print(f"{l[0]:<20}{l[1]:>4}{l[2]!s:>11}{l[3]!s:>8}{l[4]!s:>8}{l[7]!s:>9}{l[8]!s:>10}{l[9]!s:>8}{l[10]!s:>7}")
    if p_idle is None:
        print("(aucun cas « idle » valide : pas de surcoût ni d'énergie par image)")
    echecs = [os.path.basename(r["dossier"]) for r in runs if r["code"] != 0]
    if echecs:
        print(f"ATTENTION : {len(echecs)} run(s) en échec, exclus du tableau : {', '.join(echecs)}")
    tc.fermer()
    if echecs:
        sys.exit(1)


if __name__ == "__main__":
    main()
