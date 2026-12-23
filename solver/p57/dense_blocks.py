"""Lowest eigenvalue of every spin and reflection block of C9 and L1, assembled from cluster_terms in the basis of certify/certificate/check.py; independent of the solver except for the operator matrices.
Large blocks: Cholesky factorisation and inverse iteration. The outer dimers of L1 enter as one more site of spin Se.
Usage: dense_blocks.py <folder written by export, with theta.bin> <t> [C9] [L1] [L1:<spin of the outer dimers>:<J>,<J>...]"""
import sys, time, warnings
import numpy as np
from scipy.linalg import LinAlgError, cholesky, eigh, solve_triangular
from scipy.sparse.linalg import LinearOperator, eigsh
from c9_operators import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../certify'))
import make_certificate as MC
warnings.filterwarnings('ignore', message='.*encountered in')
folder, t = sys.argv[1] + '/', Fr(sys.argv[2])
install(direct_terms)
D4, D5 = (C.DIMER,) * 4, (C.DIMER,) * 5
t0 = time.time()
log = lambda *a: print(*a, '[%.0f s]' % (time.time() - t0), flush=True)
load = lambda f, n: np.fromfile(folder + f).reshape(n, n)
root = 0.5**0.5
Tz, Tp = np.diag([0.0, -1, 0, 1]), np.zeros((4, 4))
Tp[2, 1] = Tp[3, 2] = 2**0.5


def dimers(X, n):
    return MC.to_dimers(MC.to_dimers(X, n), n, 1)


def outer(X, d):
    """X on (four dimers in spin states) x (d further states): dimer states with dimer 0 most significant, further states last."""
    Y = X.reshape(d, 256, d, 256).transpose(1, 0, 3, 2).reshape(256, -1)
    Y = MC.to_dimers(Y, 4).reshape(256, d, 256, d).transpose(2, 1, 0, 3).reshape(256, -1)
    return MC.to_dimers(Y, 4).reshape(256, d, 256, d).transpose(2, 1, 0, 3).reshape(256 * d, 256 * d)


def spin(S):
    m = np.arange(-S, S + 1)
    up = np.zeros((2 * S + 1,) * 2)
    for i in range(2 * S):
        up[i + 1, i] = (S * (S + 1) - m[i] * (m[i] + 1)) ** 0.5
    return np.diag(m.astype(float)), up


class Parameters(C.Parameters):
    def __init__(s):
        raw = MC.convert_3d(folder + 'theta.bin', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../rdm23_basis.bin'))
        s.info, s.model, s.raw, s.unit = {}, '3D', raw, 2.0**-MC.BITS
        s.exact = {'1': Fr(1), 'g': t * Fr(63, 100), 'h': t * Fr(9, 100)}
        for k in ('a', 'cv0', 'ct1', 'ct2'):
            s.exact[k] = Fr(int(raw[k]), 2**MC.BITS)
        s.op = {name: s.load(name, D4) for name in ('O4', 'WP', 'WB', 'O4R', 'WC', 'WV')}
        for name in ('O6', 'W6'):
            s.op[name] = s.load(name, (C.DIMER,) * 6)
        s.pairs = {'MV': s.load_pair('MV')}
        Sz, Sp = Tz / 2, Tp / 2
        Sz[0, 2] = Sz[2, 0] = 0.5
        Sp[3, 0], Sp[0, 1] = -root, root
        dot = lambda az, ap, bz, bp: np.kron(az, bz) + (np.kron(ap, bp.T) + np.kron(ap.T, bp)) / 2
        s.op['PT'], s.op['ST'], s.op['TT'] = s.dense(np.diag([0.0, 1, 1, 1]), 1), s.dense(dot(Sz, Sp, Tz, Tp), 2), s.dense(dot(Tz, Tp, Tz, Tp), 2)
        s.op['WS'] = C.restrict(D4, dimers(load('ws.bin', 256), 4))
        s.wvt = dimers(load('wvt.bin', 1024), 5)
        s.wv = C.full_matrix(s.op['WV'])
        PT = np.diag([0.0, 1, 1, 1])
        s.op['WVT'], s.op['WV5'] = C.restrict(D5, s.wvt), C.restrict(D5, np.kron(s.wv, PT))
        for op in ('PA', 'PB', 'W.0', 'W.1', 'W.2', 'W.3'):
            s.op[op] = C.restrict(D4, dimers(load(op, 256), 4))
        for i in range(8):
            s.op['G5.%d' % i] = C.restrict(D5, dimers(load('G5.%d' % i, 1024), 5))
        trip = np.eye(4)[1:]  # rows: triplet states m = -1, 0, 1 of a dimer
        s.op['G5.8'] = C.restrict(D5, s.lift(outer(load('G5.8', 768), 3), trip))
        s.x = {(1, 1): outer(load('X1', 768), 3), (0, 2): outer(load('X20', 256), 1), (1, 2): outer(load('X21', 768), 3), (2, 2): outer(load('X22', 1280), 5)}
        two = lambda S: np.array([sum(C.cg(1, m, 1, q - m, S, q) * np.kron(trip[m + 1], trip[q - m + 1]) for m in (-1, 0, 1) if abs(q - m) < 2) for q in range(-S, S + 1)])
        single = np.eye(4)[0]
        full = s.lift(s.x[1, 1], np.array([np.kron(single, v) for v in trip])) + s.lift(s.x[1, 1], np.array([np.kron(v, single) for v in trip]))
        for S in range(3):
            full += s.lift(s.x[S, 2], two(S))
        bits = MC.ONE.T  # bits[b] = dimer state of the spin state b
        full *= -4
        full += 4 * s.lift(outer(load('Y', 3072), 12), np.array([np.kron(bits[b], trip[m]) for m in range(3) for b in range(4)]))
        s.op['XY'] = C.restrict((C.DIMER,) * 6, full)
        one, pp = (C.PLAQUETTE,), C.restrict((C.PLAQUETTE,) * 2, load('M9.PP', 529))
        s.pairs['M9'] = (pp, [C.restrict(one, load('M9.PQ%d' % c, 23)) for c in range(3)], [C.restrict(one, load('M9.QP%d' % c, 23)) for c in range(3)], load('M9.QQ', 3))
        s.frame()

    @staticmethod
    def lift(X, states):
        k, n = states.shape
        Y = X.reshape(256, k, 256, k)
        return np.einsum('aibj,ip,jq->apbq', Y, states, states, optimize=True).reshape(256 * n, 256 * n)


P = Parameters()
log('operators ready; WVT + WV on a triplet of the fifth dimer: |[S^+, X]| %.1e' % C.spin_distance(P.op['WVT']))


def lowest(H):
    if len(H) > 1500:
        try:
            L = cholesky(H, lower=True, check_finite=False)
            solve = lambda x: solve_triangular(L, solve_triangular(L, x, lower=True, check_finite=False), lower=True, trans=1, check_finite=False)
            return 1 / float(eigsh(LinearOperator(L.shape, solve, dtype=float), k=1, which='LA', return_eigenvectors=False, tol=1e-6)[0])
        except LinAlgError:
            print('not positive, full diagonalisation', flush=True)
    return float(eigh(H, lower=True, eigvals_only=True, subset_by_index=[0, 0], overwrite_a=True, check_finite=False)[0])


def slots(F, extra=0):
    return [(i, C.dimer_flip(f)) for i, (_, f) in enumerate(F)] + [(len(F) + i, (np.arange(9), np.ones(9))) for i in range(extra)]


class CubePair:
    """MV and M9 on the first eight of nine dimers."""

    def __init__(s, sp):
        s.part = []
        for d in range(4):
            i = np.flatnonzero(sp.digits[8] == d)
            if len(i):
                E = C.PairOperator(P, [(-0.5, 'MV'), (1.0, 'M9')])
                q = C.space((C.DIMER,) * 8, sp.M - int(C.DIMER.m[d]))
                E.prepare(q)
                i = i[np.argsort(sp.states[i] // 4)]
                assert (sp.states[i] // 4 == q.states).all()
                s.part.append((i, E))

    def __call__(s, X):
        Y = np.empty_like(X)
        for i, E in s.part:
            Y[i] = E.apply(X[i])
        return Y


def run_C9():
    sites = (C.DIMER,) * 9
    T = C.Terms(sites, [(0, 1, 2, 3, 4, 8)] + [tuple(d for d, _ in F) for F in FIVE[:8]] + [tuple(d for d, _ in F) for F in walls()])
    for w, scalar, op, F in C.cluster_terms('C9', '3D'):
        if op in P.pairs or op in X_OPS:
            continue
        op = 'WV5' if op == 'WV' else op
        w, op = (1, 'XY') if op == 'Y' else (w, op)
        T.add(P.value(scalar, w), C.transform(P.op[op], slots(F)), [d for d, _ in F])
    T.close()
    gens, low, states = [(list(range(9)), [C.dimer_flip(d == 8) for d in range(9)])], 1e9, 0
    for S in range(10):
        E = CubePair(C.space(sites, S))
        for chi, (B, _) in C.sector_bases(sites, S, gens).items():
            H, _ = C.project(B, T, E)
            C.add_vacuum(H, B, S)
            n, v = B.n, lowest(H)
            low, states = min(low, v), states + (2 * S + 1) * n
            log('C9 S=%d dimer 8 %s: dimension %d, lowest eigenvalue %+.6e' % (S, 'triplet' if chi[0] > 0 else 'singlet', n, v))
    log('C9: lowest eigenvalue %+.6e, states %d = 4^9 %s' % (low, states, states == 4**9))


def outer_terms(Se, n):
    """Terms of L1 with n triplets of combined spin Se on dimers 9 and 10, and the constant they add."""
    env = (C.Site((Se,)),) if Se else ()
    sites = (C.DIMER,) * 9 + env
    Jz, Jp = spin(Se)
    T = C.Terms(sites, [tuple(d for d, _ in F) for F in C.RECTANGLES] + [tuple(d for d, _ in F) + (9,) * len(env) for F in C.SQUARES])
    const, field = 0.0, np.zeros(9)
    for w, scalar, op, F in C.cluster_terms('L1', '3D'):
        e = F[-1][0]
        if op in X_OPS:
            if op == {(1, 1): 'X1', (0, 2): 'X20', (1, 2): 'X21', (2, 2): 'X22'}.get((Se, n)):
                T.add(float(w), C.transform(C.restrict(D4 + env, P.x[Se, n]), slots(F[:4], len(env))), [d for d, _ in F[:4]] + [9] * len(env))
        elif e < 9:
            T.add(P.value(scalar, w), C.transform(P.op[op], slots(F)), [d for d, _ in F])
        elif e == 9:  # dimer 10 has the same terms
            if op == 'WV' and n:
                T.add(n * float(w), C.transform(P.op['WV'], slots(F[:4])), [d for d, _ in F[:4]])
            elif op == 'PT':
                const += n * P.value(scalar, w)
            elif op == 'TT':
                field[F[0][0]] += P.value(scalar, w)
            elif op == 'WVT' and Se:
                Y = P.wvt.reshape(256, 4, 256, 4)
                Az, Ap = np.einsum('iajb,ba->ij', Y, Tz) / 2, np.einsum('iajb,ba->ij', Y, Tp) / 2
                X = np.kron(Az, Jz) + (np.kron(Ap, Jp.T) + np.kron(Ap.T, Jp)) / 2
                T.add(float(w), C.transform(C.restrict(D4 + env, X), slots(F[:4], 1)), [d for d, _ in F[:4]] + [9])
    if Se:
        for d in range(9):
            X = field[d] * (np.kron(Tz, Jz) + (np.kron(Tp, Jp.T) + np.kron(Tp.T, Jp)) / 2)
            T.add(1.0, C.restrict((C.DIMER,) + env, X), [d, 9])
    T.close()
    return T, const


def run_L1(spins=(0, 2, 1), Js=range(12)):
    states, low, gens9 = 0, 1e9, C.dimer_generators('L1', '3D', 9)
    for Se in spins:
        numbers = {0: {0: 1, 2: 1}, 1: {1: 2, 2: 1}, 2: {2: 1}}[Se]  # number of triplets: how often it occurs
        sites = (C.DIMER,) * 9 + ((C.Site((Se,)),) if Se else ())
        T = {n: outer_terms(Se, n) for n in numbers}
        gens = [(list(to) + [9] * (Se > 0), list(maps) + [(np.arange(2 * Se + 1), np.ones(2 * Se + 1))] * (Se > 0)) for to, maps in gens9]
        for J in [J for J in Js if J < 10 + Se]:
            bases = C.sector_bases(sites, J, gens)
            for chi in list(bases):
                B = bases.pop(chi)[0]
                for n, copies in numbers.items():
                    H, _ = C.project(B, T[n][0])
                    k = np.arange(B.n)
                    H[k, k] += T[n][1]
                    if n == 0:
                        C.add_vacuum(H, B, J)
                    v = lowest(H)
                    del H
                    low, states = min(low, v), states + copies * (2 * J + 1) * B.n
                    log('L1 Se=%d n=%d J=%d %s: dimension %d, lowest eigenvalue %+.6e' % (Se, n, J, chi, B.n, v))
            C.space.cache_clear()
    log('L1: lowest eigenvalue %+.6e, states %d = 4^11 %s' % (low, states, states == 4**11))


if __name__ == '__main__':
    which = sys.argv[3:] or ['C9', 'L1']
    if 'C9' in which:
        run_C9()
    if 'L1' in which:
        run_L1()
    for a in which:
        if a[:3] == 'L1:':  # L1:<Se>:<J>,<J>...
            _, Se, Js = a.split(':')
            run_L1((int(Se),), [int(J) for J in Js.split(',')])
