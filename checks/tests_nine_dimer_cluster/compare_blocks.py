"""All blocks of C9 and L1 of ../certificate/check.py compared with independent floating-point code. Usage:
compare_blocks.py folder dense_blocks.log [C9] [L1]   (folder: the certificate made from the same solution, without MV+= and MH3D+=)
1. Lowest eigenvalues of the blocks in the log against p57/dense_blocks.py, which reads the matrices of the solver and in L1 keeps the
   outer pair as a further site.
2. H v against A v for random v and A = the assembled block. H acts here on the full space of nine or eleven dimers, term by term as
   listed in cluster_terms, without the tables, tensor operators and recoupling coefficients of check.py. All blocks of C9 and the L1
   blocks in PRODUCTS. H v must also lie in the space of the block.
3. The dimensions against binomial coefficients."""

import re, sys, os, numpy as np
from collections import defaultdict
from math import comb, sqrt
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'certificate'))
import check as K

np.seterr(all='ignore')
bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


reference = {}
for line in open(sys.argv[2]):
    m = re.match(r'(C9|L1) (.*): dimension (\d+), lowest eigenvalue (\S+)', line)
    if m:
        name = m[2].replace(' dimer 8 triplet', ' (1,)').replace(' dimer 8 singlet', ' (-1,)')
        reference[m[1], name] = int(m[3]), float(m[4])


def lowest(A):
    if len(A) < 1500:
        return float(np.linalg.eigvalsh(A)[0])
    L, info = dpotrf(A, lower=1, overwrite_a=1)
    if info:
        return -np.inf
    solve = lambda x: solve_triangular(L, solve_triangular(L, x, lower=True, check_finite=False), lower=True, trans=1, check_finite=False)
    return 1 / float(eigsh(LinearOperator(L.shape, solve, dtype=float), k=1, which='LA', return_eigenvectors=False, tol=1e-9)[0])


P = K.Parameters(sys.argv[1])
rng = np.random.default_rng(8)
TX = {op: K.full_matrix(P.op[op]) for op in P.op if op in K.SYMMETRY}
cls = np.minimum(np.array(K.PLAQUETTE.spins), 2)[K.PLAQUETTE.type]
Pi = [K.full_matrix(p) for p in P.spin_projector]
outside = [p - P.V.T @ np.diag(cls == k) @ P.V for k, p in enumerate(Pi)]


def on_slots(x, m, F):
    """Matrix m on the frame F applied to the tensor x with one index of size four per dimer."""
    n, k = x.ndim, len(F)
    d = [a for a, _ in F]
    y = np.moveaxis(x, d, range(k)).copy()
    for i, (_, f) in enumerate(F):
        if f:
            y[(slice(None),) * i + (0,)] *= -1
    y = (m @ y.reshape(4**k, -1)).reshape((4,) * n)
    for i, (_, f) in enumerate(F):
        if f:
            y[(slice(None),) * i + (0,)] *= -1
    return np.moveaxis(y, range(k), d)


def on_pair(x, op):
    """The pair operator on the first eight dimers, from its definition."""
    pp, pq, qp, qq = P.pairs[op]
    V, shape = P.V, x.shape
    x = x.reshape(256, 256, -1)
    left = lambda m, x: np.tensordot(m, x, (1, 0))
    right = lambda m, x: np.tensordot(m, x, (1, 1)).transpose(1, 0, 2)
    c = right(V, left(V, x))
    y = right(V.T, left(V.T, (K.full_matrix(pp) @ c.reshape(529, -1)).reshape(c.shape)))
    for k in range(3):
        y += left(V.T @ K.full_matrix(pq[k]) @ V, right(outside[k], x)) + right(V.T @ K.full_matrix(qp[k]) @ V, left(outside[k], x))
        for j in range(3):
            y += qq[j, k] * left(outside[j], right(outside[k], x))
    return y.reshape(shape)


def hamiltonian(name, x):
    y = np.zeros_like(x)
    sums = defaultdict(float)
    for w, scalar, op, F in K.cluster_terms(name, P.model):
        sums[scalar, op, F] += float(w)
    for (scalar, op, F), w in sums.items():
        y += P.value(scalar) * w * (on_pair(x, op) if op in P.pairs else on_slots(x, TX[op], F))
    return y


def full(sp, x):
    out = np.zeros(4 ** len(sp.sites))
    out[sp.states] = x
    return out


def product_test(c, name, A, embed, extract):
    v = rng.standard_normal(len(A))
    v /= np.linalg.norm(v)
    x = embed(v)
    y = hamiltonian(c, x)
    y.flat[0] += x.flat[0]  # the projector on the product of singlets
    got, want = np.tril(A) @ v + np.tril(A, -1).T @ v, extract(y)
    error, leak = np.linalg.norm(got - want), abs(np.sum(y * y) - want @ want) / np.sum(y * y)
    worst[c, 'product'] = max(worst[c, 'product'], error)
    worst[c, 'leak'] = max(worst[c, 'leak'], leak)
    compared[c, 'product'] += 1
    if error > 1e-11 or leak > 1e-11 or c == 'L1':
        expect(f'{c} {name}: product with a random vector', error < 1e-11 and leak < 1e-11, f'|A v - H v| {error:.1e}, part of |H v|^2 outside the block {leak:.1e}')


worst, compared, total, dims = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
PRODUCTS = {(Se, n, J) for Se, n in ((0, 0), (1, 1), (0, 2), (1, 2), (2, 2)) for J in (2, 5)} | {(2, 2, 0), (1, 1, 0), (0, 0, 0), (2, 2, 7)}
bases, current = K.sector_bases, {}
trip, one = np.eye(4)[1:], np.eye(4)[0]


def keeping(sites, S, gens, only=None):
    out = bases(sites, S, gens, only)
    if S == 0:
        current.clear()
    for chi, (B, _) in out.items():
        current[S, chi] = B
    return out


def coupled(Se, n, J, Ss, chi):
    """Maps between the coefficients of a block of L1 and the full space of eleven dimers."""
    if n == 0:
        pair = {0: np.kron(one, one)}
    elif n == 1:
        pair = {m: np.kron(trip[m + 1], one) for m in (-1, 0, 1)}
    else:
        pair = {M: sum(K.cg(1, a, 1, M - a, Se, M) * np.kron(trip[a + 1], trip[M - a + 1]) for a in (-1, 0, 1) if abs(M - a) < 2) for M in range(-Se, Se + 1)}
    nine = (K.DIMER,) * 9
    off = np.cumsum([0] + [current[S, chi].n for S in Ss])

    def states(S):
        """(M, coefficient, factor from |S, M + 1> to |S, M>)"""
        for M in range(S, max(-S, J - Se) - 1, -1):
            yield M, K.cg(S, M, Se, J - M, J, J) if abs(J - M) <= Se else 0.0, 1 / sqrt(S * (S + 1) - M * (M + 1)) if M < S else 1.0

    def embed(v):
        x = np.zeros((4**9, 16))
        for i, S in enumerate(Ss):
            z = current[S, chi].mat @ v[off[i] : off[i + 1]]
            for M, c, f in states(S):
                if M < S:
                    z = f * (K.raising(nine, M).T @ z)
                if c:
                    x += np.outer(full(K.space(nine, M), c * z), pair[J - M])
        return x.reshape((4,) * 11)

    def extract(y):
        y, out = y.reshape(4**9, 16), []
        for S in Ss:
            z = 0.0
            for M, c, f in reversed(list(states(S))):
                if c:
                    z = z + c * (y @ pair[J - M])[K.space(nine, M).states]
                if M < S and np.ndim(z):
                    z = f * (K.raising(nine, M) @ z)
            out.append(current[S, chi].mat.T @ z)
        return np.concatenate(out)

    return embed, extract


def block(s, c, name, copies, A, *errors):
    n = len(A)
    total[c] += copies * n
    dims[c, name.split(' (')[0]] += n
    label, chi = name[: name.index('(') - 1], eval(name[name.index('(') :])
    q = {k: int(v) for k, v in (x.split('=') for x in label.split())}
    if c == 'C9':
        B = current[q['S'], chi]
        product_test(c, name, A, lambda v: full(B.sp, B.mat @ v).reshape((4,) * 9), lambda y: B.mat.T @ y.ravel()[B.sp.states])
    elif (q['Se'], q['n'], q['J']) in PRODUCTS:
        Ss = [S for S in range(10) if (S, chi) in current and abs(S - q['Se']) <= q['J'] <= S + q['Se']]
        product_test(c, name, A, *coupled(q['Se'], q['n'], q['J'], Ss, chi))
    if (c, name) not in reference:
        return
    low = lowest(A)
    d, ref = reference[c, name]
    worst[c] = max(worst[c], abs(low - ref) / max(ref, 1e-6))
    compared[c] += 1
    if d != n or abs(low - ref) > 1e-5 * ref or n > 11000 or ref < 1e-5:
        expect(f'{c} {name}: dimension {n}', d == n and abs(low - ref) <= 1e-5 * ref, f'lowest eigenvalue {low:.6e}, dense_blocks {ref:.6e}')


K.Report.block, K.sector_bases = block, keeping
clusters = sys.argv[3:] or ['C9', 'L1']
for c in clusters:
    (K.run_L2 if c == 'C9' else K.run_L1)(c, P, K.Report(P))
    expect(f'{c}: lowest eigenvalues of {compared[c]} blocks', compared[c] == sum(k[0] == c for k in reference) >= 10, f'largest relative difference {worst[c]:.1e} (seven digits are printed in the log)')
    expect(f'{c}: products with random vectors in {compared[c, "product"]} blocks', compared[c, 'product'] >= 10, f'largest |A v - H v| {worst[c, "product"]:.1e} for |v| = 1, part outside the block {worst[c, "leak"]:.1e}')
multiplets = lambda dimers, S: comb(2 * dimers, dimers - S) - (comb(2 * dimers, dimers - S - 1) if S < dimers else 0)
ok = True
for (c, name), n in dims.items():
    q = dict((k, int(v)) for k, v in (x.split('=') for x in name.split()))
    want = multiplets(9, q['S']) if c == 'C9' else sum(multiplets(9, S) for S in range(10) if abs(S - q['Se']) <= q['J'] <= S + q['Se'])
    ok &= n == want
expect('dimensions summed over the reflection signs equal the binomial formula', ok, f'{len(dims)} spins')
expect('dimensions with multiplicity', all(total[c] == 4 ** {'C9': 9, 'L1': 11}[c] for c in clusters), f'{dict(total)}')
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
