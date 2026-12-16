#!/bin/bash
# Mesure d'un cas sur un Pi, à synchroniser ensuite avec la trace du JT-TC66C.
#
# Usage : ./run_case.sh <nom> <commande...>
#   ./run_case.sh idle sleep 120
#   ./run_case.sh camera rpicam-hello -t 60000 --nopreview
#
# Déroulé : journal 1 Hz -> 5 s de repos -> marqueur (5 s de charge sur 4 cœurs, repérable
# dans la courbe du TC66C) -> 10 s d'attente -> commande mesurée -> fin.
# Sortie : ~/bench/runs/<nom>_<date>/ avec heures.txt (heures Unix du marqueur et de la
# commande), systeme.csv (température, fréquence ARM, throttling, ventilateur si présent),
# pmic.txt (Pi 5 seulement), meta.txt, sortie_commande.txt, resume.txt.
set -u
NOM=$1; shift
DIR_BENCH=$(cd "$(dirname "$0")" && pwd)
D=~/bench/runs/${NOM}_$(date +%Y%m%d_%H%M%S); mkdir -p "$D"; echo "$D"
H="$D/heures.txt"

marqueur() {
    if command -v stress-ng >/dev/null; then stress-ng --cpu 4 --timeout 5s >/dev/null 2>&1
    else python3 "$DIR_BENCH/burn.py" 5 4; fi
}
ventilo() { cat /sys/class/hwmon/hwmon*/fan1_input 2>/dev/null | head -1; }
PMIC=0; vcgencmd pmic_read_adc >/dev/null 2>&1 && PMIC=1

{ echo "date: $(date -Iseconds)"; echo "kernel: $(uname -r)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "throttled_avant: $(vcgencmd get_throttled)"; echo "temp_avant: $(vcgencmd measure_temp)"
  echo "wifi: $(nmcli -t -f ACTIVE,SSID dev wifi | grep ^yes)"
  echo "eth0: $(cat /sys/class/net/eth0/operstate 2>/dev/null)"
  echo "commande: $*"; } > "$D/meta.txt"

echo "epoch,temp_C,arm_Hz,throttled,fan_rpm" > "$D/systeme.csv"
( while true; do
    echo "$(date +%s.%N),$(vcgencmd measure_temp | tr -dc '0-9.'),$(vcgencmd measure_clock arm | cut -d= -f2),$(vcgencmd get_throttled | cut -d= -f2),$(ventilo)" >> "$D/systeme.csv"
    [ "$PMIC" = 1 ] && { echo "# $(date +%s.%N)"; vcgencmd pmic_read_adc; } >> "$D/pmic.txt"
    sleep 1
  done ) &
LOG=$!

sleep 5
echo "MARQUEUR_DEBUT $(date +%s.%N)" >> "$H"; marqueur; echo "MARQUEUR_FIN $(date +%s.%N)" >> "$H"
sleep 10
echo "CAS_DEBUT $(date +%s.%N)" >> "$H"
"$@" > "$D/sortie_commande.txt" 2>&1
echo "CAS_FIN $(date +%s.%N)" >> "$H"
sleep 3; kill "$LOG" 2>/dev/null

{ echo "throttled_apres: $(vcgencmd get_throttled)"; echo "temp_apres: $(vcgencmd measure_temp)"; } >> "$D/meta.txt"
echo "temp max $(tail -n +2 "$D/systeme.csv" | cut -d, -f2 | sort -n | tail -1) lignes throttled $(tail -n +2 "$D/systeme.csv" | cut -d, -f4 | grep -vc '^0x0$')" > "$D/resume.txt"
