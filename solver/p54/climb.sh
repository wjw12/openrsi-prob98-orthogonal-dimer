#!/bin/sh
# usage: climb.sh <name> <start file> <start t> <seconds per step> "<extra options>" t1 t2 ...   Stops at the first t where phi does not reach 0. Run from prob98/.
export VECLIB_MAXIMUM_THREADS=1; N=$1; X=$2; T0=$3; L=$4; O=$5; shift 5; mkdir -p p54/$N
for t in "$@"; do
  m=$(python3 -c "print($t/$T0)"); nice ./p54/smooth3d --t $t --mix $m --start $X --out p54/$N/x_t$t.bin --secs $L $O > p54/$N/t$t.log 2>&1
  tail -1 p54/$N/t$t.log; grep -q "^end .*phi=0.0000" p54/$N/t$t.log || { echo "stopped at t=$t"; exit; }
  X=p54/$N/x_t$t.bin; T0=$t
done
