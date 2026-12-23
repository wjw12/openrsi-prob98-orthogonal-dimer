#!/bin/sh
# usage: climb.sh <start file> <start t> <seconds per step> t1 t2 ...   Stops at the first t where phi does not reach 0.
cd "$(dirname "$0")"; export VECLIB_MAXIMUM_THREADS=1; X=$1; T0=$2; L=$3; shift 3
for t in "$@"; do
  m=$(python3 -c "print($t/$T0)"); nice ./smooth2d --mode run --t $t --mix $m --start $X --out x_t$t.bin --secs $L > t$t.log 2>&1
  tail -1 t$t.log | cut -c1-200; grep -q "phi=0.0000" t$t.log || { echo "stopped at t=$t"; exit; }
  X=x_t$t.bin; T0=$t
done
