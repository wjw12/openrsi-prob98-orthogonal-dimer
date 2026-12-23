"""Small blocks of L1 and L2_V in ../certificate/check.py compared with exact rational arithmetic. Usage: exact_blocks.py folder
As in certify/tests/exact_blocks.py, the matrices of the local operators are read as rational numbers and "lowest eigenvalue > d" is
decided by an exact LDL^T factorization of N^T (H - d) N, where the rational columns of N span the space of the block.
L1 is built here on all eleven dimers from the five- and six-dimer operators, without V^z, V^+ and the recoupling coefficients of
check.py. N is the exact kernel of S^+, of S_e^2 - Se (Se + 1) and of (reflection - sign), on the states with n outer triplets."""

import sys, os, numpy as np
from fractions import Fraction as Fr

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
import check as K

np.seterr(all='ignore')

text = open(os.path.join(here, '..', '..', 'tests', 'exact_blocks.py')).read()
start, end = text.index('bad = 0'), text.index('P = K.Parameters')
exec(text[start:end])  # expect, nullspace, positive_definite, raising_rows, dense, lowest

P = K.Parameters(sys.argv[1])


def blocks_of(run, wanted):
    """{name: (A, sum of the claimed errors)} for the wanted blocks."""
    out = {}
    block = K.Report.block

    def keep(s, c, name, copies, A, *errors):
        if name in wanted:
            out[name] = (np.tril(A) + np.tril(A, -1).T, sum(errors))

    K.Report.block = keep
    run()
    K.Report.block = block
    return out


def exact_test(name, A, errors, N, norm, h, agree=True):
    """N: rational kernel vectors in the scaled basis sqrt(norm[k]) |k>; h: {column: [(row, element in the scaled basis)]}.
    agree = False: h lacks WVT and WS, and the exact factorization must notice it."""
    e = float(np.linalg.eigvalsh(A)[0])
    m = len(N)
    G = [[sum((a * b[k] * norm[k] for k, a in c.items() if k in b), Fr(0)) for b in N] for c in N]
    Y = []
    for c in N:
        y = {}
        for k, v in c.items():
            for i, x in h.get(k, ()):
                y[i] = y.get(i, 0) + x * v
        Y.append(y)
    M = [[sum((v * y[k] for k, v in d.items() if k in y), Fr(0)) for y in Y] for d in N]
    M = [[(M[a][b] + M[b][a]) / 2 for b in range(m)] for a in range(m)]
    test = lambda d: positive_definite([[M[a][b] - Fr(d) * G[a][b] for b in range(m)] for a in range(m)])
    below, above = test(e - 1e-11), test(e + 1e-11)
    if not agree:
        expect(f'{name} without WVT and WS disagrees', not (below and not above), f'positive at -1e-11: {below}, at +1e-11: {above}')
        return
    bound = K.lower_bound(np.asfortranarray(A.copy()), e - 1e-9)[0] - errors
    expect(
        f'{name}, dimension {m}',
        m == len(A) and below and not above and bound < e,
        f'eigenvalue {e:.12f}, exact factorization positive at -1e-11, not positive at +1e-11, certified bound {bound:.12f}',
    )


def scaled(H, norm):
    root = [Fr(float(x)) for x in np.sqrt(np.array([float(v) for v in norm]))]
    h = {}
    for i, j in zip(*np.nonzero(H)):
        h.setdefault(int(j), []).append((int(i), Fr(float(H[i, j])) * root[i] * root[j]))
    return h


# ---------------------------------------------------------------- L2_V
kept, project = {}, K.project


def recording(B, terms, extra=None):
    if B.sp.dim <= 700 and B.n <= 110:
        kept[B.sp.M] = dense(B.sp.sites, B.sp.M, terms, extra)
    return project(B, terms, extra)


K.project = recording
got = blocks_of(lambda: K.run_L2('L2_V', P, K.Report(P)), {'S=6', 'S=7', 'S=8'})
K.project = project
for S in (6, 7, 8):
    A, errors = got[f'S={S}']
    rows, norm = raising_rows((K.DIMER,) * 8, S)
    N = nullspace(rows, len(kept[S]))
    exact_test(f'L2_V S={S}', A, errors, N, norm, scaled(kept[S], norm))
    new = K.Terms((K.DIMER,) * 8, [tuple(range(4)) + (d,) for d in range(4, 8)] + [tuple(range(4, 8)) + (d,) for d in range(4)] + [tuple(d for d, _ in F) for F in K.WALLS])
    for w, scalar, op, F in K.cluster_terms('L2_V', '3D'):
        if op in ('WVT', 'WS'):
            new.add(P.value(scalar, w), K.transform(P.op[op], [(i, K.dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
    exact_test(f'L2_V S={S}', A, errors, N, norm, scaled(kept[S] - dense((K.DIMER,) * 8, S, new.close()), norm), False)

# ---------------------------------------------------------------- L1
wanted = {(1, 1): (8, 9, 10), (1, 2): (9, 10), (2, 2): (9, 10, 11)}
chis = list(K.product((1, -1), repeat=2))
bases = K.sector_bases
K.sector_bases = lambda sites, S, *a: bases(sites, S, *a) if S >= 6 else {}  # the wanted blocks contain no smaller spin of the nine dimers
got = blocks_of(lambda: K.run_L1('L1', P, K.Report(P)), {f'Se={Se} n={n} J={J} {chi}' for (Se, n), Js in wanted.items() for J in Js for chi in chis})
K.sector_bases = bases
eleven = (K.DIMER,) * 11
hosts = [tuple(d for d, _ in F) for F in K.RECTANGLES] + [tuple(d for d, _ in F) + (e,) for F in K.SQUARES for e in (9, 10)]
T, without = (K.Terms(eleven, hosts + [(0, e, d) for e in (9, 10) for d in range(1, 9)]) for _ in range(2))
for w, scalar, op, F in K.cluster_terms('L1', '3D'):
    for t in (T, without) if op != 'WVT' else (T,):
        t.add(P.value(scalar, w), K.transform(P.op[op], [(i, K.dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
T.close()
without.close()
mirrors = K.reflections('L1', '3D')
for J in (8, 9, 10, 11):
    sp = K.space(eleven, J)
    rows, norm = raising_rows(eleven, J)
    h, h0 = (scaled(dense(eleven, J, t), norm) for t in (T, without))
    a, b = sp.digits[9], sp.digits[10]
    images = []
    for g in mirrors:
        y, s = 0, 1
        for d, (to, f) in enumerate(g):
            y = y + sp.digits[d] * sp.stride[to]
            s = s * np.where((sp.digits[d] == 0) & (f == 1), -1, 1)
        images.append((sp.index[y], s))
    for (Se, n), Js in wanted.items():
        if J not in Js:
            continue
        inside = np.flatnonzero((a > 0) & (b == 0)) if n == 1 else np.flatnonzero((a > 0) & (b > 0))
        new = {int(k): i for i, k in enumerate(inside)}
        base = [{new[k]: v for k, v in r.items() if k in new} for r in rows]
        if n == 2:  # S_e^- S_e^+ + M (M + 1) - Se (Se + 1) = 0; in the scaled basis S^+ |m> = |m + 1>, S^- |m + 1> = 2 |m>
            for k in inside:
                r, ma, mb = {}, int(eleven[9].m[a[k]]), int(eleven[10].m[b[k]])

                def put(da, db, x):
                    if abs(ma + da) <= 1 and abs(mb + db) <= 1:
                        i = new[int(sp.index[sp.states[k] + da * sp.stride[9] + db * sp.stride[10]])]
                        r[i] = r.get(i, 0) + Fr(x)

                # row k of S_e^- S_e^+: the states i with <k| S^- S^+ |i> != 0
                M = ma + mb
                put(0, 0, M * (M + 1) - Se * (Se + 1) + 2 * (ma < 1) + 2 * (mb < 1))
                put(1, -1, 2)
                put(-1, 1, 2)
                base.append({i: v for i, v in r.items() if v})
        for chi in chis:
            name = f'Se={Se} n={n} J={J} {chi}'
            if name not in got:
                continue
            R = [r for r in base if r]
            for (y, s), c in zip(images, chi):
                for k in inside:  # psi[y[k]] = c s[k] psi[k]
                    r = {new[int(y[k])]: Fr(1)}
                    r[new[int(k)]] = r.get(new[int(k)], 0) - int(c * s[k])
                    R.append({i: v for i, v in r.items() if v})
            N = nullspace([r for r in R if r], len(inside))
            for g, agree in ((h, True), (h0, False)) if chi == (1, 1) else ((h, True),):
                sub = {new[k]: [(new[i], x) for i, x in v if i in new] for k, v in g.items() if k in new}
                exact_test('L1 ' + name, *got[name], N, [norm[k] for k in inside], sub, agree)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
