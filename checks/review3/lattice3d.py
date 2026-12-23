# lattice sum of a three-dimensional certificate on periodic boxes, with random product vectors and spin coordinates
import sys, json, numpy as np
from fractions import Fraction as Fr
folder = sys.argv[1]; sys.path.insert(0, folder); import check as C
np.seterr(all='ignore')
P = C.Parameters(folder); info = json.load(open(folder + '/certificate.json'))
import lattice2d as L2
FL, PT, ST = L2.FL, L2.PT, L2.ST; TT = L2.dot(L2.T, L2.T)
sc = {'1': 1., 'g': float(Fr(info['g'])), 'h': float(Fr(info['h']))}
for k in ('a', 'cv0', 'ct1', 'ct2'): sc[k] = int(P.raw[k]) * 2.0**-info['bits']
print('scalars', sc, ' TT agrees', abs(TT - C.full_matrix(P.op['TT'])).max())
O = {k: C.full_matrix(X) for k, X in P.op.items() if k not in ('WV4', 'WVTz')}; O['PT'], O['ST'], O['TT'] = PT, ST[0], TT
V = P.V; w, E = np.linalg.eigh(L2.cas); J = np.round((np.sqrt(1 + 4 * w) - 1) / 2).astype(int)
Pi = [E[:, s] @ E[:, s].T for s in (J == 0, J == 1, J >= 2)]; cls = np.array([0] * 6 + [1] * 12 + [2] * 5)
Q = [Pi[k] - V.T @ np.diag((cls == k) * 1.) @ V for k in range(3)]
pairs = {n: (C.full_matrix(a), [C.full_matrix(x) for x in b], [C.full_matrix(x) for x in c], d) for n, (a, b, c, d) in P.pairs.items()}
def kron4(v):
    x = v[0]
    for y in v[1:]: x = np.multiply.outer(x, y).ravel()
    return x
def form(op, b, k):
    if op in pairs:
        PP, PQ, QP, QQ = pairs[op]; a1, a2, b1, b2 = kron4(b[:4]), kron4(b[4:]), kron4(k[:4]), kron4(k[4:])
        q1 = np.array([a1 @ q @ b1 for q in Q]); q2 = np.array([a2 @ q @ b2 for q in Q])
        return np.kron(V @ a1, V @ a2) @ PP @ np.kron(V @ b1, V @ b2) + sum((V @ a1) @ PQ[c] @ (V @ b1) * q2[c] + q1[c] * ((V @ a2) @ QP[c] @ (V @ b2)) for c in range(3)) + q1 @ QQ @ q2
    return kron4(b) @ (O[op] @ kron4(k))
SQ = [(0, 0), (1, 0), (1, 1), (0, 1)]; up = [(0, 0), (0, 1), (1, 1), (1, 0)]
at = lambda c, dx, dy, z: [(x + dx, y + dy, z) for x, y in c]
COORD = {'L1': [(x, y, 0) for x, y in L2.L1c] + [(0, 0, 1), (0, 0, -1)], 'L2_V': at(SQ, 0, 0, 0) + at(up, 0, 0, 1), 'L2_H': at(SQ, 0, 0, 0) + at(SQ, 2, 0, 0),
         'L3_2D': at(SQ, 0, 0, 0) + at(SQ, 2, 0, 0) + at(SQ, 0, -2, 0) + at(SQ, 2, -2, 0), 'L3_3D': at(SQ, 0, 0, 0) + at(SQ, 2, 0, 0) + at(up, 0, 0, 1) + at(up, 2, 0, 1)}
def place(name, p, s):
    out, odd = [], sum(p) % 2
    for x, y, z in COORD[name]:
        d = np.array((1, 0) if (x + y + z) % 2 == 0 else (0, 1)); S = [4 * np.array((x, y)) - d, 4 * np.array((x, y)) + d]
        if name == 'L1':
            if odd: S = [np.array((-a[1], a[0])) for a in S]              # quarter turn about dimer 0
        else:
            for _ in range(s): S = [np.array((-(a[1] - 2), a[0] - 2)) + 2 for a in S]   # quarter turns about the centre of the first square
            if odd: S = [a[::-1] for a in S]                              # mirror x <-> y
        S = [a + 4 * np.array(p[:2]) for a in S]; site = (S[0] + S[1]) // 8; site = (int(site[0]), int(site[1]), z + p[2])
        assert tuple(np.abs(S[1] - S[0]) // 2) == ((1, 0) if sum(site) % 2 == 0 else (0, 1)), (name, p, s)
        out.append((site, int((S[1] - S[0]).sum() < 0)))
    return out
WT = {'L1': (1., 1), 'L2_V': (1., 1), 'L2_H': (.25, 2), 'L3_2D': (.25, 1), 'L3_3D': (.25, 2)}
terms = {n: C.cluster_terms(n, '3D') for n in WT}
def test(L, rng, scale={}):
    sites = [(x, y, z) for x in range(L[0]) for y in range(L[1]) for z in range(L[2])]; wrap = lambda q: tuple(a % b for a, b in zip(q, L))
    bra = {s: rng.standard_normal(4) for s in sites}; ket = {s: bra[s] + .7 * rng.standard_normal(4) for s in sites}
    for s in sites: ket[s] /= bra[s] @ ket[s]
    H = 0.
    for p in sites:
        H += bra[p] @ PT @ ket[p]
        for ax in range(3):
            q = wrap(tuple(a + (i == ax) for i, a in enumerate(p)))
            if ax == 2: H += sc['h'] * np.kron(bra[p], bra[q]) @ TT @ np.kron(ket[p], ket[q]); continue
            a, b, k = (p, q, 1) if sum(p) % 2 == ax else (q, p, 0)
            H += sc['g'] * np.kron(bra[a], bra[b]) @ ST[k] @ np.kron(ket[a], ket[b])
    tot = size = 0.; part = {}
    for name, (wc, orient) in WT.items():
        for p in sites:
            for s in range(orient):
                loc = [(wrap(q), f) for q, f in place(name, p, s)]; assert len({q for q, _ in loc}) == len(loc)
                for w, scalar, op, F in terms[name]:
                    fr = [(loc[d][0], loc[d][1] ^ f) for d, f in F]
                    v = wc * float(w) * sc[scalar] * form(op, [FL @ bra[q] if f else bra[q] for q, f in fr], [FL @ ket[q] if f else ket[q] for q, f in fr]) * scale.get((name, op), 1)
                    tot += v; size += abs(v); part[op] = part.get(op, 0) + abs(v)
    return H, tot, size, part
rng = np.random.default_rng(11)
for L in ((4, 4, 4), (4, 6, 4)):
    H, t, a, part = test(L, rng); print(L, f'H = {H:.12f} sum = {t:.12f} difference {t - H:.2e}; sum of |terms| {a:.2f}', {k: f'{v:.1e}' for k, v in part.items()}, flush=True)
H, t, a, _ = test((4, 4, 4), rng, {('L2_V', 'WVT'): 1.001}); print('WVT in L2_V scaled by 1.001: difference', t - H)
