"""List sectors whose lowest eigenvalue differs from that of the sector the C++ code evaluates in its place."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import sys
from collections import defaultdict, Counter
from itertools import product
import numpy as np
import numeric as N
p = N.load_theta(sys.argv[1] + '/theta.bin', sys.argv[1] + '/w4.bin')
R3 = range(3)
ev = lambda cl, o, full=False: N.lowest(N.sector_matrix(p, cl, o, full))
def enumerated(cl):
    if cl == 'L32D':
        return ([{2:a,3:b} for a in R3 for b in R3 if b >= a] + [{1:a,2:b} for a in R3 for b in R3 if b >= a]
                + [{1:a,2:b,3:c} for a in R3 for b in R3 for c in R3] + [dict(enumerate(q)) for q in product(R3, repeat=4)])
    if cl == 'L42D':
        perms = [(0,1,2,3,4,5), (2,1,0,5,4,3), (3,4,5,0,1,2), (5,4,3,2,1,0)]
        ms = {min(sum(1 << P[s] for s in range(6) if m >> s & 1) for P in perms) for m in range(64) if bin(m).count('1') >= 2}
        out = [dict(zip([s for s in range(6) if m >> s & 1], q)) for m in ms for q in product(R3, repeat=bin(m).count('1'))]
        return [o for o in out if len(o) < 6 or (o[0] <= o[1] <= o[2] and o[3] <= o[4] <= o[5])]
for cl in ('L32D', 'L42D'):
    n = N.C.SIZE[cl]; diag = lambda o: cl == 'L32D' and len(o) == 2 and set(o) in ({1,2}, {0,3})
    ref = np.array([ev(cl, o, diag(o)) for o in enumerated(cl)]); miss = defaultdict(list); tot = Counter()
    for m in range(1 << n):
        sites = [s for s in range(n) if m >> s & 1]
        if len(sites) < 2: continue
        for q in product(R3, repeat=len(sites)):
            o = dict(zip(sites, q)); e = ev(cl, o, diag(o)); tot[len(sites)] += 1
            if abs(ref - e).min() > 1e-9: miss[len(sites)].append((e, o))
    print(cl, 'enumerated minimum', ref.min())
    for k in tot: print('  outside plaquettes', k, ': sectors', tot[k], ', without a counterpart', len(miss[k]), ', lowest of these', min(miss[k], key=lambda t: t[0], default=None))
