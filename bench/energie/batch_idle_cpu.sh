#!/bin/bash
# Série entrelacée (idle puis charge CPU 4 cœurs, 3 fois) avec 60 s de repos entre les runs.
# Un seul enregistrement continu du TC66C couvre toute la série ; export du .xlsx à la fin.
cd "$(dirname "$0")" || exit 1
for i in 1 2 3; do
    ./run_case.sh idle sleep 120; sleep 60
    ./run_case.sh cpu4 python3 ./burn.py 60 4; sleep 60
done
echo FIN_BATCH
