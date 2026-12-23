#!/bin/sh
# usage: climb.sh <start file> <start t> <seconds per step> t1 t2 ...   Stops at the first t where phi does not reach 0.
cd "$(dirname "$0")"; export VECLIB_MAXIMUM_THREADS=1; X=$1; T0=$2; L=$3; shift 3
for t in "$@"; do
  m=$(python3 -c "print($t/$T0)"); nice ./smooth2d --mode run --t $t --mix $m --start $X --out x_t$t.bin --secs $L --shift 2e-5 --d2 0 --d3 0 > t$t.log 2>&1
  grep -E '^(init|it)' t$t.log | tail -1 | cut -c1-330; grep -q "all levels above zero" t$t.log || { echo "stopped at t=$t"; exit; }
  X=x_t$t.bin; T0=$t
done
