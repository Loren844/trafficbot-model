#!/bin/bash
# Série entrelacée, 3 fois : idle (120 s), caméra seule (60 s, si une caméra est détectée),
# charge CPU 4 cœurs (60 s), avec 60 s de repos entre les runs.
# Un seul enregistrement continu du TC66C couvre toute la série ; export du .xlsx à la fin.
cd "$(dirname "$0")" || exit 1
CAMERA=0; rpicam-hello --list-cameras 2>&1 | grep -q "^0 :" && CAMERA=1
echo "camera détectée : $CAMERA"
for i in 1 2 3; do
    ./run_case.sh idle sleep 120; sleep 60
    [ "$CAMERA" = 1 ] && { ./run_case.sh camera rpicam-hello -t 60000 --nopreview; sleep 60; }
    ./run_case.sh cpu4 python3 ./burn.py 60 4; sleep 60
done
echo FIN_BATCH
