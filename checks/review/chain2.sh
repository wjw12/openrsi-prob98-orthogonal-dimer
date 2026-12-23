while pgrep -f "sh chain.sh|t9_attack.py L3" >/dev/null; do sleep 3; done
L=""
for S in 1 2 4 5 6 7 8; do for c in 1,1 1,-1 -1,1 -1,-1; do case "$S:$c" in 1:1,1|2:1,1) ;; *) L="$L L3_3D:$S:$c";; esac; done; done
for S in 5 6 7 8 3 2 1; do for c in 1 -1; do L="$L L3_2D:$S:$c"; done; done
VECLIB_MAXIMUM_THREADS=4 nice python3 -B t4_L3.py $L > t4b.log 2>&1
