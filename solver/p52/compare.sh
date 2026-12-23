#!/bin/sh
# from p51/x_base.bin: bundle solver at t = 1 for 600 s ('bundle'), smooth objective climbing in t for 600 s ('smooth')
cd "$(dirname "$0")"; export VECLIB_MAXIMUM_THREADS=1; mkdir -p cmp; X=../p51/x_base.bin; T=1; A="--mix 0.95"; T0=$(date +%s)
if [ "$1" = bundle ]; then nice snap/sb2d --P snap/P_product.bin --noW 1 --obj E --iters 1000 --secs 600 --start ../p51/x_base.bin --mu 8 --keep 16 --new 10 --out cmp/x_bundle.bin > cmp/bundle.log 2>&1; tail -1 cmp/bundle.log | cut -c1-250; exit; fi
for t in 0.97 0.98 0.985 0.99 0.9925; do
  left=$((600 - $(date +%s) + T0)); [ $left -gt 0 ] || break
  nice ./smooth2d --mode run --t $t $A --start $X --out cmp/x_$t.bin --secs $left --shift 1e-5 > cmp/t$t.log 2>&1
  echo "t=$t after $(($(date +%s) - T0)) s: $(tail -1 cmp/t$t.log | cut -c1-60)"; grep -q "all levels above zero" cmp/t$t.log || break
  X=cmp/x_$t.bin; T=$t; n=$(python3 -c "s='0.97 0.98 0.985 0.99 0.9925'.split(); i=s.index('$t'); print(float(s[min(i+1,4)])/$t)"); A="--mix $n --d2 0 --d3 0"
done
