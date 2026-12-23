#!/bin/sh
# usage: p52/climb3d.sh <start file> <start t> <seconds per step> t1 t2 ...   (g, h) = t (0.63, 0.09). Stops at the first t where phi does not reach 0.
cd "$(dirname "$0")/.."; export VECLIB_MAXIMUM_THREADS=1; X=$1; T0=$2; L=$3; shift 3
for t in "$@"; do
  m=$(python3 -c "print($t/$T0)"); nice p52/smooth3d --mode run --t $t --mix $m --d 0 --start $X --halpha 1 --g 0.63 --h 0.09 --out p52/x3_t$t.bin --secs $L --shift 2e-5 --gap 5e-3 > p52/t3_$t.log 2>&1
  grep -E '^(init|it|full)' p52/t3_$t.log | tail -1 | cut -c1-400; grep -q "all levels above" p52/t3_$t.log || { echo "stopped at t=$t"; exit; }
  X=p52/x3_t$t.bin; T0=$t
done
