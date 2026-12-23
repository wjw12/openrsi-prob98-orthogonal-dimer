from mine import *
import json, time
from scipy import sparse
from scipy.linalg import eigh, eigvalsh
CL = json.load(open('./review2/clusters.json'))
MD = np.array([0, -1, 0, 1])
class Sector:
    """All product states with total S^z = M; site k has the magnetic quantum numbers ms[k]."""
    def __init__(s, ms, M):
        s.ms = [np.asarray(m) for m in ms]; s.n = len(ms); s.d = [len(m) for m in s.ms]
        tot = np.zeros(1, int)
        for m in s.ms: tot = np.add.outer(tot, m).ravel()
        s.st = np.flatnonzero(tot == M); s.dim = len(s.st); s.M = M
        s.str = [int(np.prod(s.d[k + 1:])) for k in range(s.n)]
        s.pos = np.full(len(tot), -1, np.int64); s.pos[s.st] = np.arange(s.dim)
        s.dig = [s.st // s.str[k] % s.d[k] for k in range(s.n)]
        s.ops = []
    def add(s, X, host):
        """X acts on the ordered sites host."""
        lm = np.zeros(1, int); loc = 0; rest = s.st.copy()
        for k in host:
            lm = np.add.outer(lm, s.ms[k]).ravel(); loc = loc * s.d[k] + s.dig[k]; rest -= s.dig[k] * s.str[k]
        assert np.abs(X[np.not_equal.outer(lm, lm)]).max(initial=0) < 1e-12
        for m in np.unique(lm):
            i = np.flatnonzero(lm == m); inv = np.full(len(lm), -1); inv[i] = np.arange(len(i))
            sel = np.flatnonzero(lm[loc] == m)
            if not len(sel): continue
            _, e = np.unique(rest[sel], return_inverse=True)
            tab = np.full((len(i), e.max() + 1), -1, np.int64); tab[inv[loc[sel]], e] = sel
            assert tab.min() >= 0
            s.ops.append((X[np.ix_(i, i)].copy(), tab))
    def apply(s, x):
        y = np.zeros_like(x)
        for X, t in s.ops:
            z = X @ x[t].reshape(len(X), -1)
            y[t.ravel()] += z.reshape((t.size,) + x.shape[1:])
        return y
def matrix(op):
    return local(op)
def pair_matrix(terms):
    """8-dimer matrix of the sum of c * op, dense 65536 is too large: returned as function on (256, 256, k) arrays."""
    V, Pi = V23(); D = [np.diag((np.minimum(PMULT, 2) == k) * 1.0) for k in range(3)]
    Q = [Pi[k] - V.T @ D[k] @ V for k in range(3)]
    parts = [(c,) + pair_parts(op) for c, op in terms]
    def f(X):
        k = X.shape[2]; y = np.zeros_like(X)
        VX = np.tensordot(V, X, (1, 0)); VV = np.einsum('bj,ajk->abk', V, VX, optimize=True)
        W = sum(c * PP for c, PP, *_ in parts) @ VV.reshape(529, k)
        W = W.reshape(23, 23, k)
        y += np.tensordot(V.T, np.einsum('bj,abk->ajk', V, W, optimize=True), (1, 0))
        for q in range(3):
            A = V.T @ sum(c * PQ[q] for c, PP, PQ, QP, QQ in parts) @ V + sum(c * QQ[j, q] for c, *_, QQ in parts for j in ()) if False else V.T @ sum(c * p[1][q] for c, *p in parts) @ V
            A = A + sum(sum(c * p[3][j, q] for c, *p in parts) * Q[j] for j in range(3))
            B = V.T @ sum(c * p[2][q] for c, *p in parts) @ V
            y += np.einsum('ab,bjk->ajk', A, np.einsum('ij,bjk->bik', Q[q], X, optimize=True), optimize=True)
            y += np.einsum('ab,bjk->ajk', Q[q], np.einsum('ij,bjk->bik', B, X, optimize=True), optimize=True)
        return y
    return f
