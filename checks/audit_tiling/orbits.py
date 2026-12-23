"""Are the sectors that the C++ code skips by symmetry equivalent to the ones it evaluates? One plaquette outside, and L4_3D samples."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import sys
from collections import defaultdict
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
import numeric as N
p = N.load_theta(sys.argv[1] + '/theta.bin', sys.argv[1] + '/w4.bin')
rng = np.random.default_rng(3)
def low(cl, out):
    n = N.C.SIZE[cl] - len(out); k = N.DS[cl]
    if n <= 4: return N.lowest(N.sector_matrix(p, cl, out)) if n and len(N.sz0(cl, n)) < 1000 or n == 0 else sparse(cl, out, n, k)
    return sparse(cl, out, n, k)
def sparse(cl, out, n, k):
    j = N.sz0(cl, n)
    def mv(v): X = np.zeros(k**n); X[j] = v.ravel(); return N.plaq_cluster(p, cl, X.reshape((k,)*n), out).ravel()[j]
    return float(eigsh(LinearOperator((len(j),)*2, mv, dtype=float), 1, which='SA', tol=1e-10, ncv=40, v0=np.sin(1.+np.arange(len(j))))[0][0])
for cl, groups in (('L32D', [(0,1,2,3)]), ('L33D', [(0,1,2,3)]), ('L42D', [(0,2,3,5), (1,4)]), ('L43D', [tuple(range(8))])):
    for g in groups:
        for q in range(3):
            v = [low(cl, {s: q}) for s in (g if cl != 'L43D' else (0, 3, 5, 6))]
            print(f'{cl} k=1 outside plaquette in {g}, class {q}: lowest {min(v):.10f}, spread {max(v)-min(v):.1e}', flush=True)
gens = [[1,0,3,2,5,4,7,6], [2,3,0,1,6,7,4,5], [2,0,3,1,6,4,7,5], [4,5,6,7,0,1,2,3]]
G = {tuple(range(8))}
while True:
    H = G | {tuple(g[a[i]] for i in range(8)) for a in G for g in gens}
    if H == G: break
    G = H
assert len(G) == 16
def canon(st): return min(tuple(st[g.index(s)] for s in range(8)) for g in G)
D = {canon(tuple(map(int, l.split()[3:11]))): float(l.split()[11]) for l in open(sys.argv[1] + '/sectors.txt') if l[0] == 'D'}
worst = 0.
for _ in range(1500):
    k = rng.integers(4, 9); s = rng.permutation(8)[:k]; st = [-1]*8
    for i in s: st[i] = int(rng.integers(3))
    worst = max(worst, abs(D[canon(tuple(st))] - low('L43D', {i: st[i] for i in s})))
print(f'L4_3D k>=4: 1500 random sectors against the representative used in the C++ code, worst difference {worst:.1e}; representatives {len(D)}')
for k in (2, 3):
    w = 0.
    for _ in range(4):
        s = rng.permutation(8)[:k]; st = [-1]*8
        for i in s: st[i] = int(rng.integers(3))
        g = list(G)[rng.integers(1, 16)]; t = [st[g.index(i)] for i in range(8)]
        w = max(w, abs(low('L43D', {i: st[i] for i in range(8) if st[i] >= 0}) - low('L43D', {i: t[i] for i in range(8) if t[i] >= 0})))
    print(f'L4_3D k={k}: 4 random sectors against a random symmetry image, worst difference {w:.1e}')
