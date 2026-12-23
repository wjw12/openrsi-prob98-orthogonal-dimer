#!/bin/sh
# Remaining blocks of the dense check of L1 at t = 0.99: outer spin 1, J >= 1, after the running check of outer spin 2, J = 3. Run from prob98/.
export VECLIB_MAXIMUM_THREADS=1
while kill -0 $(cat p57/check_nt990/pid_L1b) 2>/dev/null; do sleep 10; done
exec nice python3 p57/dense_blocks.py p57/check_nt990 0.99 L1:1:1,2,3,4,5,6,7,8,9,10 > p57/check_nt990/dense_L1_spin1_J1up.log 2>&1
