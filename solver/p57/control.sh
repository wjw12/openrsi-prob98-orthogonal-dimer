#!/bin/sh
# Same solver, start and settings as run990b but without the new terms, for 40 iterations; starts when run990b has ended. Run from prob98/.
export VECLIB_MAXIMUM_THREADS=1
while kill -0 $(cat p57/run990b/pid) 2>/dev/null; do sleep 5; done
echo $$ > p57/control990/pid
exec nice ./p57/climb --c9 0 --start p57/start_0.99.bin --t 0.99 --mix 1 --keep 0 --shift 1e-5 --iters 40 --threads 3 --mem 40 --dir p57/control990 > p57/control990/climb.log 2>&1
