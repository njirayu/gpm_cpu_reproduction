#!/bin/bash
# Reproduce Fig. 7 (DP-histogram attack) and Table 4 (l2 error) of the GPM paper on CPU.
# Usage: ./run_all.sh            (about 10 minutes on 2 CPU cores)
set -e
cd "$(dirname "$0")"
OUT=${OUT:-results-new}
mkdir -p "$OUT"
[ -d upstream ] || git clone --depth 1 https://github.com/jvhs0706/GPM upstream   # authors' logs, for comparison only
python3 hist_da.py --repeat 1000 --out "$OUT/hist-da.csv" 2> "$OUT/hist-da.log"
python3 hist_l2.py --repeat 1000 --out "$OUT/l2.csv"      2> "$OUT/l2.log"
python3 compare.py --repro "$OUT" --upstream upstream/logs --plot "$OUT/hist-da-repro.png" | tee "$OUT/compare.txt"
