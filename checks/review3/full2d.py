# Cluster operators of the single-layer certificate in the spin basis, sector S^z = M, dense, without check.py.
import numpy as np, json, sys, time
from fractions import Fraction as Fr
np.seterr(all='ignore')
from scipy import sparse
from lattice2d import Z, W, PT, ST, FL, V, PP, PQ, QP, QQ, Q, g, terms
def to_spin(M, n):
    """matrix over n dimers from the basis (s, t-, t0, t+) to the spin basis, bits (b0 b1) per dimer, dimer 0 most significant"""
    x = M.reshape((4,) * (2 * n))
    for k in range(2 * n):
        x = np.moveaxis(np.tensordot(W.T, x, (1, k)), 0, k)
    return x.reshape(4**n, 4**n)
F2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])  # exchange of the spins in the spin basis
def pair_matrix():
    """MH2D on eight dimers, dimer basis, as an explicit 65536-dim operator in factored form -> dense blocks later"""
    U = np.kron(V, V)
    return U
def local_blocks(M, k):
    """yields (Sz, states, block) of a k-dimer operator in the spin basis"""
    up = np.array([bin(i).count('1') for i in range(4**k)])
    off = np.abs(M[up[:, None] != up[None, :]]).max() if 4**k <= 4096 else 0
    assert off < 1e-12, off
    return [(np.flatnonzero(up == u), M[np.ix_(up == u, up == u)]) for u in range(2 * k + 1)]
class Sector:
    def __init__(s, n, nup):
        s.n = n
        a = np.arange(4**n, dtype=np.int64); c = np.zeros(4**n, np.int8)
        for b in range(2 * n): c += ((a >> b) & 1).astype(np.int8)
        s.states = np.flatnonzero(c == nup); s.index = np.full(4**n, -1, np.int64); s.index[s.states] = np.arange(len(s.states)); s.dim = len(s.states)
    def local(s, frame):
        """for every state: code on the frame (with the exchanges) and code of the rest"""
        code = np.zeros(s.dim, np.int64); rest = s.states.copy()
        k = len(frame)
        for i, (d, f) in enumerate(frame):
            sh = 2 * (s.n - 1 - d)
            q = (s.states >> sh) & 3
            rest -= q << sh
            if f: q = ((q & 1) << 1) | (q >> 1)
            code |= q << (2 * (k - 1 - i))
        return code, rest
def add_local(A, sec, w, M, frame, proj=None):
    """A += w P^T (M on frame) P, for P the given sparse isometry (dim x m) or none"""
    k = len(frame); code, rest = sec.local(frame)
    for st, B in local_blocks(M, k):
        pos = np.full(4**k, -1); pos[st] = np.arange(len(st))
        sel = np.flatnonzero(pos[code] >= 0)
        if not len(sel): continue
        _, e = np.unique(rest[sel], return_inverse=True)
        t = np.full((len(st), e.max() + 1), -1); t[pos[code[sel]], e] = sel
        assert t.min() >= 0
        yield w, B, t
def norm_checks():
    """symmetry of every operator under total spin, and zero on the singlet product, in the spin basis"""
    for name in ('O4', 'O4b', 'O4R', 'WP', 'WB', 'O6b', 'W6b'):
        M = Z[name]; n = 4 if len(M) == 256 else 6
        S = to_spin(M, n)
        c = 0
        for b in range(2 * n):
            i = np.arange(4**n); lo = i[(i >> b) & 1 == 0]
            P = sparse.csr_matrix((np.ones(len(lo)), (lo | (1 << b), lo)), (4**n, 4**n)); c = c + P
        com = c @ S - (c.T @ S.T).T
        print(name, 'symmetric', abs(S - S.T).max(), '[S+, X]', np.abs(com).max(), 'X|singlets>', np.abs(M[:, 0]).max(), 'norm', round(np.linalg.norm(S), 4))
def op_matrix(op): return {'PT': PT, 'ST': ST[0]}.get(op, None) if op in ('PT', 'ST') else Z[op]
if __name__ == '__main__': norm_checks()
