"""Small blocks of L1 and C9 in ../certificate/check.py compared with exact rational arithmetic. Usage: exact_blocks.py folder
As in ../../tests/exact_blocks.py, the matrices of the local operators are read as rational numbers and "lowest eigenvalue > d" is
decided by an exact LDL^T factorization of N^T (H - d) N, where the rational columns of N span the space of the block.
Here all nine dimers of C9 and all eleven dimers of L1 are kept, and X1, X2, Y act as six-dimer operators; the tensor operators, the
raised states and the recoupling coefficients of check.py do not occur. N is the exact kernel of S^+, of S_e^2 - Se (Se + 1) and of
(reflection - sign), on the states with n outer triplets."""

import sys, os, numpy as np
from fractions import Fraction as Fr

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
import check as K

np.seterr(all='ignore')

text = open(os.path.join(here, '..', '..', 'tests', 'exact_blocks.py')).read()
start, end = text.index('bad = 0'), text.index('P = K.Parameters')
exec(text[start:end])  # expect, nullspace, positive_definite, raising_rows, dense, lowest
text = open(os.path.join(here, '..', '..', 'extended', 'tests', 'exact_blocks.py')).read()
start, end = text.index('def blocks_of'), text.index('# ----------------------------------------------------------------')
exec(text[start:end].replace('without WVT and WS disagrees', 'without the operators of C9 disagrees'))  # blocks_of, exact_test, scaled

P = K.Parameters(sys.argv[1])
NINE = ('X1', 'X2', 'Y', 'PA', 'PB', 'M9') + K.WALLS_9 + tuple(f'A.{i}' for i in range(8)) + tuple(f'T.{i}' for i in range(9))


def images_of(sites, sp, mirrors):
    """(state, sign) to which every product state goes, for every reflection."""
    out = []
    for g in mirrors:
        y, s = 0, 1
        for d, (to, f) in enumerate(g):
            y = y + sp.digits[d] * sp.stride[to]
            s = s * np.where((sp.digits[d] == 0) & (f == 1), -1, 1)
        out.append((sp.index[y], s * np.ones(sp.dim, int)))
    return out


def sign_rows(images, chi, inside, new):
    for (y, s), c in zip(images, chi):
        for k in inside:  # psi[y[k]] = c s[k] psi[k]
            r = {new[int(y[k])]: Fr(1)}
            r[new[int(k)]] = r.get(new[int(k)], 0) - int(c * s[k])
            r = {i: v for i, v in r.items() if v}
            if r:
                yield r


# ---------------------------------------------------------------- C9
nine = (K.DIMER,) * 9
kept, project, terms_of = {}, K.project, K.cluster_terms


def recording(B, terms, extra=None):
    if B.sp.M >= 6 and B.sp.M not in kept:
        kept[B.sp.M] = dense(nine, B.sp.M, terms, extra)
    return project(B, terms, extra)


K.project = recording
bases = K.sector_bases
K.sector_bases = lambda sites, S, *a: bases(sites, S, *a) if S >= 6 else {}
labels = {(S, c): f'S={S} ({c},)' for S in (6, 7, 8, 9) for c in (1, -1) if (S, c) not in ((6, 1), (9, -1))}
got = blocks_of(lambda: K.run_L2('C9', P, K.Report(P)), set(labels.values()))
full = kept
kept = {}
K.cluster_terms = lambda name, model: [t for t in terms_of(name, model) if t[2] not in NINE]
blocks_of(lambda: K.run_L2('C9', P, K.Report(P)), set())
K.cluster_terms, K.project, K.sector_bases = terms_of, project, bases
for (S, c), name in labels.items():
    A, errors = got[name]
    sp = K.space(nine, S)
    rows, norm = raising_rows(nine, S)
    everything = np.arange(sp.dim)
    new = {k: k for k in range(sp.dim)}
    N = nullspace([r for r in rows if r] + list(sign_rows(images_of(nine, sp, K.reflections('C9', P.model)), (c,), everything, new)), sp.dim)
    exact_test('C9 ' + name, A, errors, N, norm, scaled(full[S], norm))
    exact_test('C9 ' + name, A, errors, N, norm, scaled(kept[S], norm), False)

# ---------------------------------------------------------------- L1
wanted = {(1, 1): (8, 9, 10), (0, 2): (8, 9), (1, 2): (8, 9, 10), (2, 2): (9, 10, 11)}
chis = list(K.product((1, -1), repeat=2))
K.sector_bases = lambda sites, S, *a: bases(sites, S, *a) if S >= 6 else {}  # the wanted blocks contain no smaller spin of the nine dimers
got = blocks_of(lambda: K.run_L1('L1', P, K.Report(P)), {f'Se={Se} n={n} J={J} {chi}' for (Se, n), Js in wanted.items() for J in Js for chi in chis})
K.sector_bases = bases
eleven = (K.DIMER,) * 11
hosts = [tuple(d for d, _ in F) for F in K.RECTANGLES] + [tuple(d for d, _ in F) + (9, 10) for F in K.SQUARES]
T, without = (K.Terms(eleven, hosts + [(0, e, d) for e in (9, 10) for d in range(1, 9)]) for _ in range(2))
for w, scalar, op, F in K.cluster_terms('L1', P.model):
    for t in (T, without) if op not in NINE else (T,):
        t.add(P.value(scalar, w), K.transform(P.op[op], [(i, K.dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
T.close()
without.close()
mirrors = K.reflections('L1', P.model)
for J in (8, 9, 10, 11):
    sp = K.space(eleven, J)
    rows, norm = raising_rows(eleven, J)
    h, h0 = (scaled(dense(eleven, J, t), norm) for t in (T, without))
    a, b = sp.digits[9], sp.digits[10]
    images = images_of(eleven, sp, mirrors)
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
            N = nullspace([r for r in base if r] + list(sign_rows(images, chi, inside, new)), len(inside))
            for g, agree in ((h, True), (h0, False)) if chi == (1, 1) else ((h, True),):
                sub = {new[k]: [(new[i], x) for i, x in v if i in new] for k, v in g.items() if k in new}
                exact_test('L1 ' + name, *got[name], N, [norm[k] for k in inside], sub, agree)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
