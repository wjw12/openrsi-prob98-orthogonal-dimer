"""Rounding errors in the assembly of three blocks of ../certificate/check.py, compared with the claimed bound. Usage: assembly_error.py folder
For a random vector v of signs, A v and B^T H B v are evaluated with integers, where every double (basis B, matrices of the local
operators) is taken at its exact value; |(A - B^T H B) v| is an estimate of the Frobenius norm of the error matrix (its mean square is
exactly that norm), and it cannot exceed bound * sqrt(dimension).
In L1 the exact side uses V^+ itself, from A^+ = tr_e(WVT T_e^+) / 2, and not the formula -S^+ V^z of check.py. The error found
therefore also contains the part of the bound that accounts for basis vectors and operators which are not exactly symmetric."""

import sys, os, numpy as np
from fractions import Fraction as Fr
from math import fsum, isqrt, sqrt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
import check as K

np.seterr(all='ignore')
bad = 0
BITS = 400  # fixed-point numbers: integers times 2^-BITS; products are rounded to 2^-BITS, far below everything measured


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


def fixed(x):
    """Doubles, exactly, as integers times 2^-BITS."""
    m, e = np.frexp(np.asarray(x, float))
    m = (m * 2.0**53).astype(np.int64)
    assert (e[m != 0] - 53 + BITS >= 0).all()
    out = np.empty(m.shape, object)
    out.flat = [int(a) << max(int(b) - 53 + BITS, 0) for a, b in zip(m.flat, e.flat)]
    return out


def rational(x):
    return (x.numerator << BITS) // x.denominator


def root(x):
    """sqrt of a Fraction."""
    return isqrt((x.numerator << (2 * BITS)) // x.denominator)


def times(a, x):
    return (a * x) >> BITS


def dot(m, x):
    return np.dot(m, x) >> BITS


def add_terms(terms, sp, x, y, scale=1 << BITS):
    """y += scale * terms x for a vector x of fixed-point numbers."""
    for X, h in zip(terms.X, terms.hosts):
        for m, t in K.tables(sp, h, X):
            y[t.ravel()] += times(dot(fixed(m), x[t]).ravel(), scale)


def basis_times(B, v):
    M = B.mat.tocoo()
    out = np.array([0] * B.sp.dim, object)
    np.add.at(out, M.row, fixed(M.data) * v[M.col])
    return out


def transposed_times(B, x):
    M = B.mat.tocoo()
    out = np.array([0] * B.n, object)
    np.add.at(out, M.col, times(fixed(M.data), x[M.row]))
    return out


def lower_times(A, v):
    """A v for the symmetric matrix in the lower triangle of A; every component is one correctly rounded sum of doubles."""
    return np.array([fsum(np.concatenate([A[i, : i + 1] * v[: i + 1], A[i + 1 :, i] * v[i + 1 :]])) for i in range(len(A))])


def compare(name, A, build, v, exact):
    got = fixed(lower_times(A, v.astype(float)))
    error = sqrt(sum(float(Fr(int(d), 1 << BITS)) ** 2 for d in got - exact))
    expect(f'{name}, dimension {len(A)}', error <= build, f'error {error:.1e}, claimed bound {build:.1e}, ratio {error / build:.1e}')


P = K.Parameters(sys.argv[1])
rng = np.random.default_rng(11)
signs = lambda n: rng.choice([-1, 1], n)
ints = lambda v: np.array([int(a) for a in v], object)

# ---------------------------------------------------------------- L2_V
seen = {}
project, pair, block = K.project, K.PairOperator, K.Report.block


def recording(B, terms, extra=None):
    seen.update(B=B, terms=terms)
    return project(B, terms, extra)


class Pair(pair):
    def __init__(s, *a):
        super().__init__(*a)
        seen['pair'] = s


def add_pair(E, sp, x, y):
    """The pair operator: sum_k K_k x Pi_k + Pi_k x K'_k + (V x V)^T PP (V x V)."""
    full = np.array([0] * 4**8, object)
    full[sp.states] = x
    x = full.reshape(256, 256)
    out = np.zeros((256, 256), object)
    for k in range(3):
        Pi = fixed(K.full_matrix(E.Pi[k]))
        out += dot(fixed(K.full_matrix(E.K[0][k])), dot(x, Pi.T)) + dot(dot(Pi, x), fixed(K.full_matrix(E.K[1][k])).T)
    V = fixed(P.V)
    z = dot(dot(V, x), V.T).ravel()
    out += dot(dot(V.T, dot(fixed(K.full_matrix(E.PP)), z).reshape(23, 23)), V)
    y += out.ravel()[sp.states]


def on_block(s, c, name, copies, A, build, operator, basis):
    S = int(name[2:])
    if S not in (2, 6):
        return
    B, n = seen['B'], len(A)
    v = signs(n)
    x = basis_times(B, ints(v))
    y = np.array([0] * B.sp.dim, object)
    add_terms(seen['terms'], B.sp, x, y)
    add_pair(seen['pair'], B.sp, x, y)
    compare(f'{c} {name}', A, build, v, transposed_times(B, y))


K.project, K.PairOperator, K.Report.block = recording, Pair, on_block
K.run_L2('L2_V', P, K.Report(P))
K.project, K.PairOperator = project, pair

# ---------------------------------------------------------------- L1, the block with the smallest eigenvalue
Se, n, J, chi = 2, 2, 2, (-1, -1)
terms, bases, close, sector_bases, product = [], {}, K.Terms.close, K.sector_bases, K.product


def closing(s):
    terms.append(close(s))
    return s


def keeping(sites, S, gens, only=None):
    out = sector_bases(sites, S, gens, only) if S <= J + Se else {}
    if chi in out:
        bases[S] = out[chi][0]
    return out


def on_l1(s, c, name, copies, A, build, operator, basis):
    if name == f'Se={Se} n={n} J={J} {chi}':
        s.result = A, build
        raise SystemExit


K.Terms.close, K.sector_bases, K.Report.block = closing, keeping, on_l1
K.product = lambda *a, repeat=1: [chi] if a == ((1, -1),) else product(*a, repeat=repeat)
rep = K.Report(P)
try:
    K.run_L1('L1', P, rep)
except SystemExit:
    pass
K.Terms.close, K.sector_bases, K.Report.block, K.product = close, sector_bases, block, product
A, build = rep.result
T0, T1, TV = terms
nine, four, two = (K.DIMER,) * 9, (K.DIMER,) * 4, root(Fr(2))
field, mu = [Fr(0)] * 9, Fr(0)
frames = []
for w, scalar, op, F in K.cluster_terms('L1', '3D'):
    if F[-1][0] == 9:
        if op == 'TT':
            field[F[0][0]] += w * P.exact[scalar]
        if op == 'PT':
            mu += w * P.exact[scalar]
        if op == 'WVT':
            frames.append(F[:4])
Tp = np.zeros((4, 4), object)
Tp[2, 1] = Tp[3, 2] = two
WVT = fixed(K.full_matrix(P.op['WVT'])).reshape(256, 4, 256, 4)
Ap = sum(times(WVT[:, a, :, b], Tp[b, a]) for a, b in ((1, 2), (2, 3))) // 2


def v_plus(S, x, transposed=False):
    """V^+ x from S^z = S to S + 1, or its transpose from S + 1 to S, with V^+ = sum_d c_d T_d^+ + sum_F A_F^+."""
    a, b = K.space(nine, S), K.space(nine, S + 1)
    y = np.array([0] * (a if transposed else b).dim, object)
    for d in range(9):
        k = np.flatnonzero((a.digits[d] == 1) | (a.digits[d] == 2))
        i, j = k, b.index[a.states[k] + a.stride[d]]
        if transposed:
            i, j = j, i
        y[j] += times(times(x[i], two), rational(field[d]))
    m4 = K.space_sz(four)
    for F in frames:
        loc = {s: sum(s.digits[d] * 4 ** (3 - k) for k, (d, _) in enumerate(F)) for s in (a, b)}
        rest = {s: s.states - sum(s.digits[d] * s.stride[d] for d, _ in F) for s in (a, b)}
        sign = np.ones(256, int)
        for k, (_, f) in enumerate(F):
            sign = sign * np.where((np.arange(256) // 4 ** (3 - k) % 4 == 0) & (f == 1), -1, 1)
        for m in range(-4, 4):
            i, j = np.flatnonzero(m4[loc[a]] == m), np.flatnonzero(m4[loc[b]] == m + 1)
            if not len(i) or not len(j):
                continue
            cols, rows = np.flatnonzero(m4 == m), np.flatnonzero(m4 == m + 1)
            u = np.unique(rest[a][i])
            assert (np.unique(rest[b][j]) == u).all() and len(i) == len(cols) * len(u) and len(j) == len(rows) * len(u)
            Q, frm, to = Ap[np.ix_(rows, cols)], (a, i, cols), (b, j, rows)
            if transposed:
                Q, frm, to = Q.T, to, frm
            X = np.zeros((len(frm[2]), len(u)), object)
            l = loc[frm[0]][frm[1]]
            X[np.searchsorted(frm[2], l), np.searchsorted(u, rest[frm[0]][frm[1]])] = x[frm[1]] * ints(sign[l])
            l = loc[to[0]][to[1]]
            y[to[1]] += dot(Q, X)[np.searchsorted(to[2], l), np.searchsorted(u, rest[to[0]][to[1]])] * ints(sign[l])
    return y


Ss = sorted(bases)
off = dict(zip(Ss, np.cumsum([0] + [bases[S].n for S in Ss])))
v = signs(len(A))
exact = np.array([0] * len(A), object)
part = {S: basis_times(bases[S], ints(v[off[S] : off[S] + bases[S].n])) for S in Ss}
for S in Ss:
    B, x = bases[S], part[S]
    y = np.array([0] * B.sp.dim, object)
    add_terms(T0, B.sp, x, y)
    add_terms(T1, B.sp, x, y, n << BITS)
    k = rational(Fr(J * (J + 1) - S * (S + 1) - Se * (Se + 1), 2 * S)) if S else 0
    add_terms(TV, B.sp, x, y, k)
    y += times(times(sum(rational(field[d]) * ints(nine[d].m[B.sp.digits[d]]) for d in range(9)), x), k)
    exact[off[S] : off[S] + B.n] += transposed_times(B, y) + ints(v[off[S] : off[S] + B.n]) * rational(n * mu)
    if S - 1 in bases:
        k2 = root(Fr((J + S + Se + 1) * (J + S - Se) * (J - S + Se + 1) * (S + Se - J), 8 * S * (2 * S - 1)))
        low = bases[S - 1]
        exact[off[S] : off[S] + B.n] += times(transposed_times(B, v_plus(S - 1, part[S - 1])), k2)
        exact[off[S - 1] : off[S - 1] + low.n] += times(transposed_times(low, v_plus(S - 1, x, True)), k2)
compare(f'L1 Se={Se} n={n} J={J} {chi}', A, build, v, exact)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
