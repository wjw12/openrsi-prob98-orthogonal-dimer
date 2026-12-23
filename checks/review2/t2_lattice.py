"""Sum over clusters on a periodic box against H built from spin positions, through <a|.|b>/<a|b> for random products of dimer states."""
import sys, json
from mine import *
CL = json.load(open('clusters.json'))
def geometry(L, d=0.17):
    """Spins at centre -d (spin 0) and +d (spin 1) along x if x+y+z is even, along y if odd. J': shortest distance between spins of
    different dimers of a layer; J'': all spin pairs of dimers stacked on top of each other."""
    sites = list(product(*map(range, L)))
    pos = {}
    for p in sites:
        for s in (0, 1):
            v = np.array(p, float); v[sum(p) % 2] += d * (2 * s - 1); pos[p, s] = v
    keys = list(pos); X = np.array([pos[k] for k in keys]); LL = np.array(L, float)
    j1, j2 = [], []
    for i, k in enumerate(keys):
        w = X - X[i]; w -= LL * np.round(w / LL)
        r = np.hypot(w[:, 0], w[:, 1])
        same = np.array([q[0] == k[0] for q in keys])
        lay = np.where((abs(w[:, 2]) < 1e-9) & ~same, r, 9.0)
        for j in np.flatnonzero(lay < lay.min() + 1e-9):
            if j > i: j1.append((k, keys[j]))
        for j in np.flatnonzero((abs(abs(w[:, 2]) - 1) < 1e-9) & (r < 2 * d)):
            if j > i: j2.append((k, keys[j]))
    return sites, j1, j2
V, Pi = V23()
CLS = np.minimum(PMULT, 2)
def kr(v):
    o = np.ones(1)
    for x in v: o = np.multiply.outer(o, x).ravel()
    return o
def run(L, seed=0, change=None):
    sites, j1, j2 = geometry(L); N = len(sites)
    assert len(j1) == 4 * N and len(j2) == 4 * N, (len(j1) / N, len(j2) / N)
    rng = np.random.default_rng(seed); a, b = {}, {}
    for p in sites:
        a[p], b[p] = rng.standard_normal((2, 4)); b[p] /= a[p] @ b[p]
    e = lambda p, X: a[p] @ X @ b[p]
    ss = lambda u, v: e(u[0], S[u[1]][0]) * e(v[0], S[v[1]][0]) + 0.5 * (e(u[0], S[u[1]][1]) * e(v[0], S[v[1]][1].T) + e(u[0], S[u[1]][1].T) * e(v[0], S[v[1]][1]))
    H = sum(e(p, PT) for p in sites) + SC['g'] * sum(ss(*x) for x in j1) + SC['h'] * sum(ss(*x) for x in j2)
    fl = [np.ones(4), np.array([-1.0, 1, 1, 1])]
    def value(op, F):
        A, B = [a[p] * fl[f] for p, f in F], [b[p] * fl[f] for p, f in F]
        if op not in PAIRS: return kr(A) @ (local(op) @ kr(B))
        PP, PQ, QP, QQ = pair_parts(op)
        A1, A2, B1, B2 = kr(A[:4]), kr(A[4:]), kr(B[:4]), kr(B[4:]); x1, x2, y1, y2 = V @ A1, V @ A2, V @ B1, V @ B2
        q1 = [A1 @ Pi[k] @ B1 - (x1 * (CLS == k)) @ y1 for k in range(3)]; q2 = [A2 @ Pi[k] @ B2 - (x2 * (CLS == k)) @ y2 for k in range(3)]
        return np.kron(x1, x2) @ PP @ np.kron(y1, y2) + sum(x1 @ PQ[k] @ y1 * q2[k] + q1[k] * (x2 @ QP[k] @ y2) + sum(QQ[j, k] * q1[j] for j in range(3)) * q2[k] for k in range(3))
    fam, mag, number = {}, {}, 0
    for c, I in CL.items():
        for p in sites:
            for s in range(I['orientations']):
                P0 = I['place'][f'{sum(p) % 2}{s}']; shift = (p[0] - sum(p) % 2, p[1], p[2])
                loc = [(tuple((x + y) % l for x, y, l in zip(q, shift, L)), f) for q, f in P0]
                used = {d for t in I['terms'] for d, _ in t[3]}
                assert len({loc[d][0] for d in used}) == len(used), (c, 'a dimer appears twice')
                number += 1
                for i, (w, sc, op, F) in enumerate(I['terms']):
                    x = I['weight'] * w * SC[sc] * value(op, [(loc[d][0], loc[d][1] ^ f) for d, f in F])
                    if change and change == (c, op, sum(t[2] == op for t in I['terms'][:i])): x = -x
                    k = (sc, op); fam[k] = fam.get(k, 0) + x; mag[k] = mag.get(k, 0) + abs(x)
    tot = sum(fam.values())
    print(L, 'seed', seed, 'change', change, 'H', H, 'clusters - H', tot - H, 'sum of |terms|', round(sum(mag.values()), 1))
    if not change:
        print('    families that should cancel:', {f'{k[1]}*{k[0]}': f'{fam[k]:.0e}/{mag[k]:.1f}' for k in fam if k[1] not in ('PT', 'ST') and k[0] != 'h'}, flush=True)
if __name__ == '__main__':
    for L in ((4, 4, 4), (6, 4, 4), (6, 6, 4), (4, 6, 4), (4, 4, 6)): run(L)
    run((4, 4, 4), 5)
    run((4, 4, 4), 0, ('L2_V', 'WS', 0)); run((4, 4, 4), 0, ('L2_V', 'WVT', 3)); run((4, 4, 4), 0, ('L1', 'WVT', 0))
    for L in ((2, 4, 4), (4, 4, 2)):
        try: run(L)
        except AssertionError as x: print(L, 'rejected', x)
