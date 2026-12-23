while pgrep -f "review/attack|t9_attack.py L1|t6_L1.py 0,0,1" >/dev/null; do sleep 3; done
VECLIB_MAXIMUM_THREADS=4 nice python3 -B t6_L1.py 2,2,2,-1,-1 > t6c.log 2>&1
VECLIB_MAXIMUM_THREADS=4 nice python3 -B t9_attack.py L3 > t9_L3.log 2>&1
