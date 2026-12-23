"""Lowest eigenvalue of the spin and reflection blocks of L1 and L2_V with the new operators, in the basis of check.py; large blocks by Cholesky factorisation and inverse iteration.
Usage: dense_blocks.py <folder with theta.bin, wvt.bin, ws.bin> <t> <largest block of L1> [L2_V] [L1]"""
import sys, time, warnings
from itertools import product
import numpy as np
from scipy.linalg import LinAlgError, cholesky, eigh, solve_triangular
from scipy.sparse.linalg import LinearOperator, eigsh
from new_operators import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../certify'))
import make_certificate as MC
warnings.filterwarnings('ignore', message='.*encountered in matmul')
folder, t = sys.argv[1], Fr(sys.argv[2])
D4 = (C.DIMER,) * 4
t0 = time.time()


class Parameters(C.Parameters):
    def __init__(s, raw):
        s.info, s.model, s.raw, s.unit = {}, '3D', raw, 2.0**-MC.BITS
        s.exact = {'1': Fr(1), 'g': t * Fr(63, 100), 'h': t * Fr(9, 100)}
        for k in ('a', 'cv0', 'ct1', 'ct2'):
            s.exact[k] = Fr(int(raw[k]), 2**MC.BITS)
        s.op = {}
        for name in ('O4', 'WP', 'WB', 'O4R', 'WC', 'WV'):
            s.op[name] = s.load(name, D4)
        for name in ('O6', 'W6'):
            s.op[name] = s.load(name, (C.DIMER,) * 6)
        s.pairs = {'MV': s.load_pair('MV')}
        r = 0.5**0.5
        Tz, Tp = np.diag([0.0, -1, 0, 1]), np.zeros((4, 4))
        Tp[2, 1] = Tp[3, 2] = 2**0.5
        Sz, Sp = Tz / 2, Tp / 2
        Sz[0, 2] = Sz[2, 0] = 0.5
        Sp[3, 0], Sp[0, 1] = -r, r
        dot = lambda az, ap, bz, bp: np.kron(az, bz) + (np.kron(ap, bp.T) + np.kron(ap.T, bp)) / 2
        s.op['PT'], s.op['ST'], s.op['TT'] = s.dense(np.diag([0.0, 1, 1, 1]), 1), s.dense(dot(Sz, Sp, Tz, Tp), 2), s.dense(dot(Tz, Tp, Tz, Tp), 2)
        X = np.fromfile(folder + '/wvt.bin').reshape(1024, 1024)
        s.five = MC.to_dimers(MC.to_dimers(X, 5), 5, 1)
        W = np.fromfile(folder + '/ws.bin').reshape(256, 256)
        s.op['WS'] = C.restrict(D4, MC.to_dimers(MC.to_dimers(W, 4), 4, 1))
        s.op['WVT'] = C.restrict(D4 + (C.DIMER,), s.five)
        # vector operator on four dimers: z component and S^+ component, from the trace with T_e
        Y = s.five.reshape(256, 4, 256, 4)
        s.Az = np.einsum('iajb,ba->ij', Y, Tz) / 2
        s.Ap = np.einsum('iajb,ba->ij', Y, Tp) / 2  # A.T = A^z T^z + (A^+ T^- + A^- T^+) / 2, tr(T^- T^+) = 4
        s.V = None


def full(x):
    return C.full_matrix(x)


raw = MC.convert_3d(folder + '/theta.bin', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../rdm23_basis.bin'))
P = Parameters(raw)
Tz, Tp = np.diag([0.0, -1, 0, 1]), np.zeros((4, 4))
Tp[2, 1] = Tp[3, 2] = 2**0.5
print('WVT = A^z T^z + (A^+ T^- + A^- T^+)/2: %.1e' % np.abs(P.five - np.kron(P.Az, Tz) - (np.kron(P.Ap, Tp.T) + np.kron(P.Ap.T, Tp)) / 2).max(), '[%.0f s]' % (time.time() - t0), flush=True)
four = {M: C.space(D4, M).states for M in range(-4, 5)}


def lowest(H):
    if len(H) > 1500:
        try:
            L = cholesky(H, lower=True, check_finite=False)
            solve = lambda x: solve_triangular(L, solve_triangular(L, x, lower=True, check_finite=False), lower=True, trans=1, check_finite=False)
            return 1 / float(eigsh(LinearOperator(L.shape, solve, dtype=float), k=1, which='LA', return_eigenvectors=False, tol=1e-6)[0])
        except LinAlgError:
            print('not positive, full diagonalisation', flush=True)
    return float(eigh(H, lower=True, eigvals_only=True, subset_by_index=[0, 0], overwrite_a=True, check_finite=False)[0])


def symmetric(A):
    for j in range(0, len(A), 1024):
        A[j : j + 1024, j:] = A[j:, j : j + 1024].T
    return A


def terms_of(T, name, skip=()):
    for w, scalar, op, F in C.cluster_terms(name, '3D'):
        if op not in P.pairs and op not in skip:
            T.add(P.value(scalar, w), C.transform(P.op[op], [(i, C.dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
    return T.close()


def run_L2V():
    sites = (C.DIMER,) * 8
    five = C.Op(D4 + (C.DIMER,), {M: P.op['WVT'].mats[M] + 0 for M in P.op['WVT'].mats})
    C.add_embedded(five, 1.0, P.op['WV'], (0, 1, 2, 3))  # WV times the triplet projector, plus WVT
    for M, m in five.mats.items():
        k = C.space(five.sites, M).digits[4] > 0
        m *= np.multiply.outer(k, k)
    P.op['WV'] = five
    T = terms_of(C.Terms(sites, [(0, 1, 2, 3, d) for d in (4, 5, 6, 7)] + [(4, 5, 6, 7, d) for d in (0, 1, 2, 3)] + [tuple(d for d, _ in F) for F in walls()]), 'L2_V', ('WVT',))
    P.frame()
    E = C.PairOperator(P, [(-0.5, 'MV')])
    for S in range(9):
        E.prepare(C.space(sites, S))
        ((B, _),) = C.sector_bases(sites, S, []).values()
        H, _ = C.project(B, T, E.apply)
        C.add_vacuum(H, B, S)
        n = B.n
        print('L2_V S=%d: dimension %d, lowest eigenvalue %+.6e  [%.0f s]' % (S, n, lowest(H), time.time() - t0), flush=True)


class Raise:
    """sum over the squares of A^+ on four of the nine dimers, from S^z = M to M + 1"""

    def __init__(s, sites):
        s.sites = sites

    def apply(s, M, X):
        a, b = C.space(s.sites, M), C.space(s.sites, M + 1)
        Y = np.zeros((b.dim, X.shape[1]))
        for F in C.SQUARES:
            y = z = 0
            sign = 1.0
            pos = [d for d, _ in F]
            Q = P.Ap
            for k, (d, f) in enumerate(F):
                if f:
                    v = np.where((np.arange(256) // 4 ** (3 - k)) % 4 == 0, -1.0, 1.0)
                    Q = Q * np.multiply.outer(v, v)
            loc = lambda sp: sum(sp.digits[p] * 4 ** (3 - k) for k, p in enumerate(pos))
            rest = lambda sp: sp.states - sum(sp.digits[p] * sp.stride[p] for p in pos)
            la, lb, ra, rb = loc(a), loc(b), rest(a), rest(b)
            lm = C.space_sz(D4)
            for m in range(-4, 4):
                i, j = np.flatnonzero(lm[la] == m), np.flatnonzero(lm[lb] == m + 1)
                if not len(i) or not len(j):
                    continue
                ei, ej = np.unique(ra[i]), np.unique(rb[j])
                e = np.intersect1d(ei, ej)
                ti = np.full((len(four[m]), len(e)), -1)
                tj = np.full((len(four[m + 1]), len(e)), -1)
                pa, pb = np.full(256, -1), np.full(256, -1)
                pa[four[m]], pb[four[m + 1]] = np.arange(len(four[m])), np.arange(len(four[m + 1]))
                for idx, l, r, tab, p in ((i, la, ra, ti, pa), (j, lb, rb, tj, pb)):
                    c = np.searchsorted(e, r[idx])
                    ok = (c < len(e)) & (e[np.minimum(c, len(e) - 1)] == r[idx])
                    tab[p[l[idx[ok]]], c[ok]] = idx[ok]
                assert ti.min() >= 0 and tj.min() >= 0
                assert len(e) * len(four[m]) == len(i) and len(e) * len(four[m + 1]) == len(j)
                Y[tj.ravel()] += (Q[np.ix_(four[m + 1], four[m])] @ X[ti.ravel()].reshape(len(ti), -1)).reshape(tj.size, -1)
        return Y


def run_L1(limit):
    sites = (C.DIMER,) * 9
    T0, T1, TV = (C.Terms(sites, [tuple(d for d, _ in F) for F in C.RECTANGLES]) for _ in range(3))
    field, mu = [Fr(0)] * 9, Fr(0)
    Az = C.restrict(D4, P.Az)
    for w, scalar, op, F in C.cluster_terms('L1', '3D'):
        e = F[-1][0]
        if e == 10:
            continue
        maps = [(i, C.dimer_flip(f)) for i, (_, f) in enumerate(F[:4])]
        if e < 9:
            T0.add(P.value(scalar, w), C.transform(P.op[op], [(i, C.dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
        elif op == 'WV':
            T1.add(float(w), C.transform(P.op['WV'], maps), [d for d, _ in F[:4]])
        elif op == 'WVT':
            TV.add(float(w), C.transform(Az, maps), [d for d, _ in F[:4]])
        elif op == 'PT':
            mu += w * P.exact[scalar]
        else:
            field[F[0][0]] += w * P.exact[scalar]
    for d in range(9):
        TV.add(float(field[d]), C.restrict((C.DIMER,), Tz), (d,))
    mu, c = float(mu), tuple(float(x) for x in field)
    T0.close(), T1.close(), TV.close()
    up, gens = Raise(sites), C.dimer_generators('L1', '3D', 9)
    for chi in product((1, -1), repeat=2):
        B, H0, H1, G, K = {}, {}, {}, {}, {}
        for S in range(10):
            got = C.sector_bases(sites, S, gens, chi)
            if chi not in got:
                continue
            b = B[S] = got[chi][0]
            H0[S], H1[S], G[S] = C.project(b, T0)[0], C.project(b, T1)[0], C.project(b, TV)[0]
            if S - 1 in B:
                low, Rp = B[S - 1], C.raising(sites, S - 1, c)
                K[S] = np.empty((b.n, low.n))
                for q in range(0, low.n, 256):
                    X = low.mat[:, q : q + 256].toarray()
                    o = np.empty((b.n, X.shape[1]))
                    b.left(up.apply(S - 1, X) + Rp @ X, o)
                    K[S][:, q : q + 256] = o
        print('L1 %s: matrices of the nine dimers ready [%.0f s]' % (chi, time.time() - t0), flush=True)
        for Se, n in ((2, 2), (0, 0), (1, 1), (0, 2), (1, 2)):
            for J in range(10 + Se):
                Ss = [S for S in B if abs(S - Se) <= J <= S + Se]
                off = dict(zip(Ss, np.cumsum([0] + [B[S].n for S in Ss])))
                dim = sum(B[S].n for S in Ss)
                if not dim or dim > limit:
                    continue
                A = np.zeros((dim, dim), order='F')
                for S in Ss:
                    m, o = B[S].n, off[S]
                    k = (J * (J + 1) - S * (S + 1) - Se * (Se + 1)) / (2.0 * S) if S and Se else 0.0
                    A[o : o + m, o : o + m] = H0[S] + n * H1[S] + k * G[S]
                    A[np.arange(o, o + m), np.arange(o, o + m)] += n * mu
                    if n == 0:
                        C.add_vacuum(A[o : o + m, o : o + m], B[S], S)
                    if Se and S - 1 in off:
                        q = off[S - 1]
                        A[o : o + m, q : q + B[S - 1].n] = C.recoupling(J, S, Se) * K[S]
                low = lowest(A)
                print('L1 Se=%d n=%d J=%d %s: dimension %d, lowest eigenvalue %+.6e  [%.0f s]' % (Se, n, J, chi, dim, low, time.time() - t0), flush=True)


install()
which = sys.argv[4:] or ['L2_V', 'L1']
if 'L1' in which:
    run_L1(int(sys.argv[3]))
if 'L2_V' in which:
    run_L2V()
