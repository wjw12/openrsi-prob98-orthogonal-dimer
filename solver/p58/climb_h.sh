#!/bin/bash
# Climb in h at g = 0.63, each step from the previous solution. Run from prob98/. Stops at the first h that is not solved.
export VECLIB_MAXIMUM_THREADS=1
while kill -0 $(cat p58/b1/pid) 2>/dev/null; do sleep 5; done
grep -q '^end.*non-negative' p58/b1/log || exit 1
prev=p58/b1
for h in 0.060 0.065 0.070 0.073 0.076; do
  d=p58/h$h; mkdir -p $d
  nice ./p58/climb58 --start $prev/x_t1.0000.bin --g 0.63 --h $h --t 1 --inner 12 --maxinner 80 --threads 3 --secs 5400 --dir $d > $d/log 2>&1
  grep -q '^end.*non-negative' $d/log || { echo "not solved: h = $h"; exit 1; }
  echo "solved: h = $h  $(date +%H:%M)"; prev=$d
done
