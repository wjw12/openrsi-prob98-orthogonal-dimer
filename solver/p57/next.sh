#!/bin/sh
# waits for the run at t = 0.99, then climbs from its solution. Run from prob98/.
export VECLIB_MAXIMUM_THREADS=1
until grep -q "^end" p57/run990/climb.log; do sleep 5; done
grep "^end" p57/run990/climb.log | grep -q " PSD" || exit 1
mkdir -p p57/climb1 && echo $$ > p57/climb1/pid
exec nice ./p57/climb --start p57/run990/x_t0.9900.bin --memory p57/run990/memory.bin --t 0.99 --mix 1 --climb 0.995,1,1.003,1.006 --secant 1 --shift 1e-5 --threads 3 --mem 40 --dir p57/climb1 > p57/climb1/climb.log 2>&1
