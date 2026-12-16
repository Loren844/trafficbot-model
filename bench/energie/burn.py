#!/usr/bin/env python3
"""Charge N cœurs pendant D secondes (remplace stress-ng quand il est absent).

Usage : burn.py <secondes> [coeurs=4]
"""
import multiprocessing as mp
import sys
import time


def spin(duree):
    fin = time.time() + duree
    x = 0
    while time.time() < fin:
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF


if __name__ == "__main__":
    duree = float(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    ps = [mp.Process(target=spin, args=(duree,)) for _ in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
