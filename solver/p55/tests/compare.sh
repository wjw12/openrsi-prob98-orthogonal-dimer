#!/bin/sh
# phi and gradient of p54 and p55 at the solution for t = 0.985, evaluated at t = 0.99. Usage: compare.sh <folder>. Run from prob98/.
export VECLIB_MAXIMUM_THREADS=1
nice p55/tests/grad_p55 p54/five/x_t0.9850.bin 0.99 $1/g55.bin > $1/g55.log 2>&1
nice p55/tests/grad_p54 p54/five/x_t0.9850.bin 0.99 $1/g54.bin > $1/g54.log 2>&1
