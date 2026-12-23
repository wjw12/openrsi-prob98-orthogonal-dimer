# L2_V and L2_H of a three-dimensional certificate in the spin basis, S^z = 0, both signs under spin reversal
import sys, json, time, numpy as np
from fractions import Fraction as Fr
folder = sys.argv[1]; sys.path.insert(0, folder); import check as C
np.seterr(all='ignore')
import full2d as F, lattice2d as L
from scipy.linalg import eigh
P = C.Parameters(folder); info = json.load(open(folder + '/certificate.json')); t0 = time.time()
sc = {'1': 1., 'g': float(Fr(info['g'])), 'h': float(Fr(info['h']))}
for k in ('a', 'cv0', 'ct1', 'ct2'): sc[k] = int(P.raw[k]) * 2.0**-info['bits']
TT = L.dot(L.T, L.T); V = P.V; W = L.W
Vs = V @ np.kron(np.kron(W, W), np.kron(W, W)); Qs = [F.to_spin(q, 4) for q in F.Q]
E8 = np.linalg.eigh(L.cas); J = np.round((np.sqrt(1 + 4 * E8[0]) - 1) / 2).astype(int); cls = np.array([0] * 6 + [1] * 12 + [2] * 5)
Qs = [F.to_spin(E8[1][:, s] @ E8[1][:, s].T - V.T @ np.diag((cls == k) * 1.) @ V, 4) for k, s in enumerate((J == 0, J == 1, J >= 2))]
pairs = {n: (C.full_matrix(a), [C.full_matrix(x) for x in b], [C.full_matrix(x) for x in c], d) for n, (a, b, c, d) in P.pairs.items()}
import spectrum_tools as T
for name in ('L2_V', 'L2_H'):
    sec = F.Sector(8, 8); parts = []; pl = []
    for w, s, op, fr in C.cluster_terms(name, '3D'):
        c = float(w) * sc[s]
        if op in pairs: pl.append((c, pairs[op])); continue
        M = {'PT': L.PT, 'ST': L.ST[0], 'TT': TT}.get(op); M = C.full_matrix(P.op[op]) if M is None else M
        k = {4: 1, 16: 2, 256: 4, 1024: 5, 4096: 6}[len(M)]
        for _, B, t in F.add_local(None, sec, c, F.to_spin(M, k), fr): parts.append((c * B, t))
    ap = lambda X: T.apply(sec, parts, pl, Vs, Qs, X)
    phi = T.singlets(sec); print(folder, name, '|H_c Phi| =', np.linalg.norm(ap(phi[:, None])))
    p = sec.index[65535 ^ sec.states]; r = np.flatnonzero(p > np.arange(sec.dim))
    for chi in (1, -1):
        A = np.empty((len(r), len(r)))
        for c in range(0, len(r), 256):
            X = np.zeros((sec.dim, len(r[c:c + 256]))); j = np.arange(X.shape[1]); X[r[c:c + 256], j] = 2**-.5; X[p[r[c:c + 256]], j] = chi * 2**-.5
            Y = ap(X); A[:, c:c + 256] = (Y[r] + chi * Y[p[r]]) * 2**-.5
        v = (phi[r] + chi * phi[p[r]]) * 2**-.5; w = eigh(A + np.outer(v, v), eigvals_only=True)
        print('   spin reversal', chi, len(r), 'asymmetry', abs(A - A.T).max(), 'weight of Phi', round(v @ v, 12), 'lowest', w[:4], f'[{time.time() - t0:.0f} s]', flush=True)
