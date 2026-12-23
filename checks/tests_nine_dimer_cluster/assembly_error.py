"""Rounding errors in the assembly of the largest blocks of C9 and L1 in ../certificate/check.py, compared with the claimed bound.
Usage: assembly_error.py folder
As in ../../extended/tests/assembly_error.py, A v and B^T H B v are evaluated for a random vector v of signs, the second with integers
in which every double (basis B, matrices of the local operators) has its exact value.
In L1 the exact side does not use the tensor operators or the recoupling coefficients of check.py: the coupled states
|(S Se) J> = sum_m cg |S, J - m> |Se, m> are written out on nine dimers times the states m of the outer pair, with |S, J - m> obtained by
lowering the basis vectors, and X2 acts there as an operator on four dimers and the outer pair."""

import sys, os, numpy as np
from fractions import Fraction as Fr
from math import factorial, sqrt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
import check as K

np.seterr(all='ignore')
text = open(os.path.join(here, '..', '..', 'extended', 'tests', 'assembly_error.py')).read()
exec(text[text.index('from math import fsum') : text.index('here =')])
exec(text[text.index('np.seterr') : text.index('P = K.Parameters')])  # expect, fixed, rational, root, times, dot, add_terms, basis_times, transposed_times, lower_times, compare

P = K.Parameters(sys.argv[1])
rng = np.random.default_rng(11)
signs = lambda n: rng.choice([-1, 1], n)
ints = lambda v: np.array([int(a) for a in v], object)
zeros = lambda *n: np.zeros(n, int).astype(object)

# ---------------------------------------------------------------- C9
seen = {}
project, pair, block, sector_bases = K.project, K.PairOperator, K.Report.block, K.sector_bases


def recording(B, terms, extra=None):
    seen.update(B=B, terms=terms)
    return project(B, terms, extra)


class Pair(pair):
    def __init__(s, *a):
        super().__init__(*a)
        seen['pair'] = s


def add_pair(E, sp, x, y):
    """The pair operator on the first eight dimers: sum_k K_k x Pi_k + Pi_k x K'_k + (V x V)^T PP (V x V)."""
    full = zeros(4**9)
    full[sp.states] = x
    out = zeros(4**9)
    V, PP = fixed(P.V), fixed(K.full_matrix(E.PP))
    left = [(fixed(K.full_matrix(E.K[0][k])), fixed(K.full_matrix(E.Pi[k])), fixed(K.full_matrix(E.K[1][k]))) for k in range(3)]
    for d in range(4):
        x8 = full[d::4].reshape(256, 256)
        y8 = zeros(256, 256)
        for K1, Pi, K2 in left:
            y8 += dot(K1, dot(x8, Pi.T)) + dot(dot(Pi, x8), K2.T)
        z = dot(dot(V, x8), V.T).ravel()
        out[d::4] = (y8 + dot(dot(V.T, dot(PP, z).reshape(23, 23)), V)).ravel()
    y += out[sp.states]


def on_block(s, c, name, copies, A, build, operator, basis):
    B, n = seen['B'], len(A)
    v = signs(n)
    x = basis_times(B, ints(v))
    y = zeros(B.sp.dim)
    add_terms(seen['terms'], B.sp, x, y)
    add_pair(seen['pair'], B.sp, x, y)
    compare(f'{c} {name}', A, build, v, transposed_times(B, y))


K.project, K.PairOperator, K.Report.block = recording, Pair, on_block
K.sector_bases = lambda sites, S, *a: sector_bases(sites, S, *a) if S in (2, 6) else {}
K.run_L2('C9', P, K.Report(P))
K.project, K.PairOperator, K.sector_bases = project, pair, sector_bases

# ---------------------------------------------------------------- L1
nine, four, two = (K.DIMER,) * 9, (K.DIMER,) * 4, root(Fr(2))
m4 = K.space_sz(four)
cases = {(2, 2, 2): (1, 1), (1, 1, 2): (1, 1)}  # (Se, n, J): signs; the largest blocks for two and for one outer triplet
full = {
    (2, 2): K.full_matrix(P.load('X.two', four + (K.TWO_TRIPLETS,))).reshape(256, 9, 256, 9)[:, 4:, :, 4:],
    (1, 1): K.full_matrix(P.load('X.one', four + (K.TRIPLET,))).reshape(256, 3, 256, 3),
}
field, mu, frames = [Fr(0)] * 9, Fr(0), []
for w, scalar, op, F in K.cluster_terms('L1', P.model):
    if F[-1][0] == 9:
        if op == 'TT':
            field[F[0][0]] += w * P.exact[scalar]
        if op == 'PT':
            mu += w * P.exact[scalar]
        if op == 'WVT':
            assert w == 1
            frames.append(F[:4])
    if op == 'X2':
        assert w == 1 and F[:4] in K.SQUARES
WVT = fixed(K.full_matrix(P.op['WVT'])).reshape(256, 4, 256, 4)
Tz = np.diag([0, -1, 0, 1])
Tp = zeros(4, 4)
Tp[2, 1] = Tp[3, 2] = two
Az = (WVT[:, 3, :, 3] - WVT[:, 1, :, 1]) // 2
Ap = sum(times(WVT[:, a, :, b], Tp[b, a]) for a, b in ((1, 2), (2, 3))) // 2


def clebsch(j1, m1, j2, m2, J):
    """Fixed-point value of <j1 m1 j2 m2 | J J> from Racah's formula."""
    M = m1 + m2
    if M != J or abs(m1) > j1 or abs(m2) > j2 or not abs(j1 - j2) <= J <= j1 + j2:
        return 0
    f = factorial
    s = sum(
        Fr((-1) ** k, f(k) * f(j1 + j2 - J - k) * f(j1 - m1 - k) * f(j2 + m2 - k) * f(J - j2 + m1 + k) * f(J - j1 - m2 + k))
        for k in range(max(0, j2 - J - m1, j1 - J + m2), min(j1 + j2 - J, j1 - m1, j2 + m2) + 1)
    )
    pre = Fr((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J), f(j1 + j2 + J + 1))
    pre *= f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2)
    return (1 if s > 0 else -1) * root(pre * s * s) if s else 0


def ladder(M, x, up):
    """S^+ x from S^z = M to M + 1, or S^- x from M + 1 to M."""
    a, b = K.space(nine, M), K.space(nine, M + 1)
    y = zeros((b if up else a).dim)
    for d in range(9):
        k = np.flatnonzero((a.digits[d] == 1) | (a.digits[d] == 2))
        j = b.index[a.states[k] + a.stride[d]]
        if up:
            y[j] += times(x[k], two)
        else:
            y[k] += times(x[j], two)
    return y


def norm(S, M):
    """|(S^-)^(S - M) |S, S>|"""
    p = 1
    for m in range(M, S):
        p *= S * (S + 1) - m * (m + 1)
    return root(Fr(p))


def add_frame(Q, step, F, M, x, y):
    """y += Q x for a matrix Q on the four dimers of the frame F that raises their S^z by step; x has S^z = M on the nine dimers."""
    a, b = K.space(nine, M), K.space(nine, M + step)
    loc = {s: sum(s.digits[d] * 4 ** (3 - k) for k, (d, _) in enumerate(F)) for s in {a, b}}
    rest = {s: s.states - sum(s.digits[d] * s.stride[d] for d, _ in F) for s in {a, b}}
    sign = np.ones(256, int)
    for k, (_, f) in enumerate(F):
        sign = sign * np.where((np.arange(256) // 4 ** (3 - k) % 4 == 0) & (f == 1), -1, 1)
    for m in range(-4, 5):
        i, j = np.flatnonzero(m4[loc[a]] == m), np.flatnonzero(m4[loc[b]] == m + step)
        if not len(i) or not len(j):
            continue
        cols, rows, u = np.flatnonzero(m4 == m), np.flatnonzero(m4 == m + step), np.unique(rest[a][i])
        assert (np.unique(rest[b][j]) == u).all() and len(i) == len(cols) * len(u) and len(j) == len(rows) * len(u)
        X = zeros(len(cols), len(u))
        X[np.searchsorted(cols, loc[a][i]), np.searchsorted(u, rest[a][i])] = x[i] * ints(sign[loc[a][i]])
        y[j] += dot(Q[np.ix_(rows, cols)], X)[np.searchsorted(rows, loc[b][j]), np.searchsorted(u, rest[b][j])] * ints(sign[loc[b][j]])


for (Se, n, J), chi in cases.items():
    terms, bases, close, product = [], {}, K.Terms.close, K.product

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
    T0, T1 = terms[:2]
    Ss = sorted(S for S in bases if abs(S - Se) <= J <= S + Se)
    off = dict(zip(Ss, np.cumsum([0] + [bases[S].n for S in Ss])))
    v = signs(len(A))
    ms = [m for m in range(-Se, Se + 1)]
    x = {m: zeros(K.space(nine, J - m).dim) for m in ms}
    for S in Ss:
        z = basis_times(bases[S], ints(v[off[S] : off[S] + bases[S].n]))
        for M in range(S, max(-S, J - Se) - 1, -1):
            if M < S:
                z = ladder(M, z, False)
            if J - M in ms:
                x[J - M] += times(z, clebsch(S, M, Se, J - M, J)) * (1 << BITS) // norm(S, M)
    y = {m: zeros(len(x[m])) for m in ms}
    X = fixed(full[Se, n])
    for m in ms:
        sp = K.space(nine, J - m)
        add_terms(T0, sp, x[m], y[m])
        add_terms(T1, sp, x[m], y[m], n << BITS)
        y[m] += times(x[m], rational(n * mu))
        # sum_d c_d T_d + sum_F A_F, times the spin of the outer pair
        y[m] += m * times(sum(rational(field[d]) * ints(nine[d].m[sp.digits[d]]) for d in range(9)), x[m])
        for F in frames:
            add_frame(Az, 0, F, J - m, m * x[m], y[m])
        if m + 1 in ms:
            half = root(Fr(Se * (Se + 1) - m * (m + 1))) // 2  # <m| S_e^- |m + 1> / 2 = <m + 1| S_e^+ |m> / 2
            a, b = K.space(nine, J - m - 1), K.space(nine, J - m)
            for d in range(9):
                k = np.flatnonzero((a.digits[d] == 1) | (a.digits[d] == 2))
                j = b.index[a.states[k] + a.stride[d]]
                c = times(times(two, half), rational(field[d]))
                y[m][j] += times(x[m + 1][k], c)
                y[m + 1][k] += times(x[m][j], c)
            for F in frames:
                add_frame(times(Ap, half), 1, F, J - m - 1, x[m + 1], y[m])
                add_frame(times(Ap, half).T, -1, F, J - m, x[m], y[m + 1])
        for m1 in ms:
            for F in K.SQUARES:
                add_frame(X[:, m1 + Se, :, m + Se], m - m1, F, J - m, x[m], y[m1])
    exact = zeros(len(A))
    for S in Ss:
        z = None
        for M in range(max(-S, J - Se), S + 1):  # adjoint of the construction of x
            if z is not None:
                z = ladder(M - 1, z, True)
            if J - M in ms:
                part = times(y[J - M], clebsch(S, M, Se, J - M, J)) * (1 << BITS) // norm(S, M)
                z = part if z is None else z + part
        exact[off[S] : off[S] + bases[S].n] = transposed_times(bases[S], z)
    compare(f'L1 Se={Se} n={n} J={J} {chi}', A, build, v, exact)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
