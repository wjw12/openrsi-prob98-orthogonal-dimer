"""Referee's own construction of all local operators from parameters.npz. Does not import check.py or review/.
Dimer states 0 = (ud - du)/sqrt2, 1, 2, 3 = triplet m = -1, 0, 1, with spin 0 the first of the two spins."""
import os
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import json, warnings
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import product
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)

FOLDER = os.environ.get('CERT', './p56/cert990/folder')
raw = np.load(FOLDER + '/parameters.npz')
info = json.load(open(FOLDER + '/certificate.json'))
UNIT = 2.0 ** -info['bits']
SC = {'1': 1.0, 'g': float(Fr(info['g'])), 'h': float(Fr(info['h']))}
for k in ('a', 'cv0', 'ct1', 'ct2'):
    SC[k] = int(raw[k]) * UNIT

# spin matrices of the two spins of a dimer, from spin-1/2
half_z, half_p, one2 = np.diag([0.5, -0.5]), np.array([[0.0, 1], [0, 0]]), np.eye(2)
r2 = np.sqrt(0.5)
# rows: singlet, t-, t0, t+ ; columns uu, ud, du, dd
C = np.array([[0, r2, -r2, 0], [0, 0, 0, 1], [0, r2, r2, 0], [1, 0, 0, 0]])
S = [[C @ np.kron(a, one2) @ C.T for a in (half_z, half_p)], [C @ np.kron(one2, a) @ C.T for a in (half_z, half_p)]]
T = [S[0][i] + S[1][i] for i in range(2)]


def heis(A, B):
    return np.kron(A[0], B[0]) + 0.5 * (np.kron(A[1], B[1].T) + np.kron(A[1].T, B[1]))


PT = S[0][0] @ S[1][0] + 0.5 * (S[0][1] @ S[1][1].T + S[0][1].T @ S[1][1]) + 0.75 * np.eye(4)
ST, TT = heis(S[0], T), heis(T, T)


def spin_up(j):
    m = np.arange(-j, j)
    return np.diag(np.sqrt(j * (j + 1.0) - m * (m + 1)), -1)  # |m+1><m|, ordered m = -j .. j


@lru_cache(None)
def cg_table(j1, j2):
    """{J: array (2J+1, 2j1+1, 2j2+1)}: null vector of S^+ with positive component at m1 = j1, then lowered."""
    up = np.kron(spin_up(j1), np.eye(2 * j2 + 1)) + np.kron(np.eye(2 * j1 + 1), spin_up(j2))
    tot = np.add.outer(np.arange(-j1, j1 + 1), np.arange(-j2, j2 + 1)).ravel()
    out = {}
    for J in range(abs(j1 - j2), j1 + j2 + 1):
        a, b = np.flatnonzero(tot == J), np.flatnonzero(tot == J + 1)
        v = np.zeros(len(tot))
        if len(b):
            v[a] = np.linalg.svd(up[np.ix_(b, a)])[2][-1]
        else:
            v[a] = 1
        v *= np.sign(v.reshape(2 * j1 + 1, -1)[2 * j1, J - j1 + j2])
        tab = np.zeros((2 * J + 1, len(tot)))
        tab[2 * J] = v
        for M in range(J, -J, -1):
            tab[M - 1 + J] = up.T @ tab[M + J] / np.sqrt(J * (J + 1.0) - M * (M - 1))
        assert np.abs(up @ v).max() < 1e-12
        out[J] = tab.reshape(2 * J + 1, 2 * j1 + 1, 2 * j2 + 1)
    return out


DIM = ((0, 0), (1, 1))  # (first state, spin)
PSPINS = (0,) * 6 + (1,) * 4 + (2,)
PLA = tuple((sum(2 * i + 1 for i in PSPINS[:k]), j) for k, j in enumerate(PSPINS))
PMULT = np.concatenate([[j] * (2 * j + 1) for j in PSPINS])


@lru_cache(None)
def multiplets(site, n):
    """{J: array (number, 2J+1, d^n)}; order: multiplet labels lexicographic, then intermediate spins ascending, last one slowest."""
    d = sum(2 * j + 1 for _, j in site)
    out = {}
    for t in product(site, repeat=n):
        cur = {0: np.ones((1, 1, 1))}
        for first, j in t:
            new = {}
            for J in sorted(cur):
                A = cur[J]
                for K, tab in cg_table(J, j).items():
                    B = np.zeros((len(A), 2 * K + 1, A.shape[2], d))
                    B[..., first : first + 2 * j + 1] = np.einsum('kab,nax->nkxb', tab, A)
                    new.setdefault(K, []).append(B.reshape(len(A), 2 * K + 1, -1))
            cur = {K: np.concatenate(v) for K, v in new.items()}
        for J, A in cur.items():
            out.setdefault(J, []).append(A)
    return {J: np.concatenate(v) for J, v in sorted(out.items())}


def decode(name, site, n):
    U = multiplets(site, n)
    x, o = raw[name].astype(float) * UNIT, 0
    D = U[0].shape[2]
    X = np.zeros((D, D))
    for J, A in U.items():
        k = len(A)
        p = np.zeros((k, k))
        for i in range(k):
            p[i, : i + 1] = p[: i + 1, i] = x[o : o + i + 1]
            o += i + 1
        for m in range(2 * J + 1):
            nz = np.flatnonzero(np.abs(A[:, m]).max(0) > 0)
            W = A[:, m][:, nz]
            X[np.ix_(nz, nz)] += W.T @ (p @ W)
    assert o == len(x)
    return X


@lru_cache(None)
def V23():
    U, V = multiplets(DIM, 4), np.zeros((23, 256))
    for J, first, n in ((0, 0, 6), (1, 6, 4), (2, 18, 1)):
        c = raw[f'V{J}'].astype(float) * UNIT
        for a in range(n):
            for m in range(2 * J + 1):
                V[first + (2 * J + 1) * a + m] = c[a] @ U[J][:, m]
    P = [sum(U[J][:, m].T @ U[J][:, m] for J in Js for m in range(2 * J + 1)) for Js in ((0,), (1,), (2, 3, 4))]
    return V, P


ARITY = dict(PT=1, ST=2, TT=2, WV=5, WVT=5, O6=6, W6=6)
PAIRS = ('MH2D', 'MH3D', 'MV')


@lru_cache(None)
def local(name):
    if name in ('PT', 'ST', 'TT'):
        return globals()[name]
    if name == 'WV':
        return np.kron(decode('WV', DIM, 4), PT)
    return decode(name, DIM, ARITY.get(name, 4))


def flips(f):
    v = np.ones(1)
    for x in f:
        v = np.multiply.outer(v, [-1.0 if x else 1.0, 1, 1, 1]).ravel()
    return v


def in_frame(X, F, host):
    """Matrix on the ordered dimers host of X acting on the frame F = ((dimer, flip), ...)."""
    n, N = len(F), len(host)
    s = flips([f for _, f in F])
    X = X * np.multiply.outer(s, s)
    rest = [d for d in host if d not in [q for q, _ in F]]
    Y = np.kron(X, np.eye(4 ** len(rest))).reshape((4,) * (2 * N))
    order = [q for q, _ in F] + rest
    p = [order.index(d) for d in host]
    return Y.transpose(p + [N + i for i in p]).reshape(4**N, 4**N)


ROT = ((1, 0), (2, 1), (3, 0), (0, 1))


def turn_frame(F, k):
    for _ in range(k % 4):
        F = tuple((F[s][0], F[s][1] ^ f) for s, f in ROT)
    return F


def frame_index(F):
    """For a frame F of all dimers 0..n-1: position and sign so that (state y in the frame) = sign * (product state) ."""
    n = len(F)
    c = np.arange(4**n)
    y, s = np.zeros(4**n, int), np.ones(4**n)
    for k, (d, f) in enumerate(F):
        dig = c // 4 ** (n - 1 - d) % 4
        y += dig * 4 ** (n - 1 - k)
        if f:
            s = s * np.where(dig == 0, -1, 1)
    return y, s


@lru_cache(None)
def turn23(k):
    """R with (plaquette states of the frame turned k times) = R (states of the unturned frame), both as rows."""
    V, _ = V23()
    y, s = frame_index(turn_frame(tuple((i, 0) for i in range(4)), k))
    R = (V[:, y] * s) @ V.T
    assert np.abs(R @ R.T - np.eye(23)).max() < 1e-10
    return np.round(R, 9)


@lru_cache(None)
def pair_parts(name):
    PP = decode(name, PLA, 2)
    PQ = [decode(f'{name}.PQ{c}', PLA, 1) for c in range(3)]
    q = raw[name + '.QQ'] * UNIT
    QQ = np.array([[q[0], q[1], q[2]], [q[1], q[3], q[4]], [q[2], q[4], q[5]]])
    if name == 'MV':
        PQ = [sum(turn23(k).T @ x @ turn23(k) for k in range(4)) / 4 for x in PQ]
        QP = PQ
    else:
        QP = [turn23(2).T @ x @ turn23(2) for x in PQ]
    return PP, PQ, QP, QQ
