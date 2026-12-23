"""Block dimensions of C9 and L1, and the number of independent new parameters.
Operators that annihilate the product of singlets are graded by the dimers on which they differ from the identity relative to the singlet
(X = sum over Q of X_Q x 1 with <singlet| X_Q |singlet> = 0 on every dimer of Q), so sums over overlapping frames are counted once per set Q."""
import os
from functools import lru_cache
from itertools import combinations, product
import numpy as np
from c9_operators import *

install()
sites, gens = (C.DIMER,) * 9, [((tuple(range(9))), [C.dimer_flip(i == 8) for i in range(9)])]
dim = {S: C.exact_dimensions(sites, gens, S, [(1,), (-1,)]) for S in range(10)}
print('C9, dimer 8 a singlet:', [dim[S][-1,] for S in range(9)])
print('C9, dimer 8 a triplet:', [dim[S][1,] for S in range(10)])
print('largest block', max(v for d in dim.values() for v in d.values()), 'states', sum((2 * S + 1) * v for S, d in dim.items() for v in d.values()), '=', 4**9)

m4, m5 = [14, 28, 20, 7, 1], [42, 90, 75, 35, 9, 1]
tri = [28, 62, 55, 28, 8, 1]
quint = [20, 55, 70, 56, 28, 8, 1]
sym = lambda m: sum(x * (x + 1) // 2 for x in m)
rank2 = sum(m4[S] * (m4[S] + 1) // 2 for S in range(1, 5)) + sum(m4[a] * m4[b] for a in range(5) for b in range(a + 1, 5) if b - a <= 2 <= a + b)
print('operators on a plaquette and a triplet %d, of them with quadrupole of the triplet %d' % (sym(tri), rank2))
x_new = sym(tri) + sym(m4) + sym(tri) + sym(quint) - (sym(tri) - rank2)
y_new = sum(tri[J] * ((m4 + [0, 0])[J] + quint[J]) for J in range(6))
print('X: X1 %d, X20 %d, X21 %d, X22 %d; the scalar and vector parts of X1 follow from WV, WVT and G5, leaves %d. Y %d' % (sym(tri), sym(m4), sym(tri), sym(quint), x_new, y_new))


# ---- space group: g = (matrix, shift) with the exchange of the spins of a dimer when its direction is reversed
def group():
    out = []
    for a, b in (((1, 0), (0, 1)), ((0, 1), (1, 0))):
        for s, t in product((1, -1), repeat=2):
            for u in (1, -1):
                out.append(((s * a[0], s * a[1]), (t * b[0], t * b[1]), u))
    return out


def act(g, shift, d):
    p, f = d
    r1, r2, u = g
    q = (r1[0] * p[0] + r1[1] * p[1] + shift[0], r2[0] * p[0] + r2[1] * p[1] + shift[1], u * p[2] + shift[2])
    e = (0, 1) if sum(p) % 2 else (1, 0)
    v = (r1[0] * e[0] + r1[1] * e[1], r2[0] * e[0] + r2[1] * e[1])
    want = (0, 1) if sum(q) % 2 else (1, 0)
    if v == want:
        return q, f
    if v == (-want[0], -want[1]):
        return q, f ^ 1
    return None


GROUP = group()


def maps(Q, P):
    """Symmetries of the lattice that map the set Q to the set P, as (slot, exchange) for every dimer of Q."""
    out = set()
    for g in GROUP:
        for target in P:
            img0 = act(g, (0, 0, 0), (Q[0], 0))
            base = (g[0][0] * Q[0][0] + g[0][1] * Q[0][1], g[1][0] * Q[0][0] + g[1][1] * Q[0][1], g[2] * Q[0][2])
            shift = tuple(target[i] - base[i] for i in range(3))
            im = [act(g, shift, (q, 0)) for q in Q]
            if None in im or {q for q, _ in im} != set(P):
                continue
            out.add(tuple((P.index(q), f) for q, f in im))
    return out


@lru_cache(None)
def characters(perm):
    """Trace on the multiplicity spaces of spin J; perm[k] = (new slot, exchange) of slot k."""
    n = len(perm)
    s = np.arange(4**n)
    d = [(s // 4**k) % 4 for k in range(n)]
    m = sum(np.array([0, -1, 0, 1])[x] for x in d) if n else np.zeros(1, int)
    to, sign = np.zeros(4**n, int), np.ones(4**n)
    for k, (j, f) in enumerate(perm):
        to += d[k] * 4**j
        if f:
            sign *= np.where(d[k] == 0, -1, 1)
    fix = np.where(to == s, sign, 0)
    tr = [fix[m == M].sum() for M in range(n + 2)]
    return [tr[J] - tr[J + 1] for J in range(n + 1)], np.prod([-1 if f else 1 for _, f in perm])


def compose(a, b):
    return tuple((b[j][0], f ^ b[j][1]) for j, f in a)


@lru_cache(None)
def trace_all(perm):
    c, e = characters(perm)
    c2, _ = characters(compose(perm, perm))
    c, c2 = [c[0] - e] + c[1:], [c2[0] - 1] + c2[1:]
    return sum((x * x + y) / 2 for x, y in zip(c, c2))


@lru_cache(None)
def trace_connected(perm):
    n, tot = len(perm), trace_all(perm)
    for k in range(1, n):
        for q in combinations(range(n), k):
            if {perm[i][0] for i in q} == set(q):
                tot -= trace_connected(tuple((q.index(perm[i][0]), perm[i][1]) for i in q))
    return tot


loc = [c for c, _ in C.placement('C9', (0, 0, 0), 0)]
regions = [[d for d, _ in F] for F in FIVE[:8]] + [[d for d, _ in F] for F in walls()]
sets = sorted({tuple(sorted(q)) for R_ in regions for k in range(1, len(R_) + 1) for q in combinations(R_, k)}, key=lambda q: (len(q), q))
free = sum(trace_connected(tuple((i, 0) for i in range(len(q)))) for q in sets)
classes, fixed = [], 0
for q in sets:
    Q = tuple(loc[d] for d in q)
    if any(len(q) == len(c) and maps(Q, c) for c in classes):
        continue
    classes.append(Q)
    st = maps(Q, Q)
    fixed += sum(trace_connected(g) for g in st) / len(st)
print('sets of dimers in the cube %d, classes under the symmetries of the lattice %d' % (len(sets), len(classes)))
cube = free + sym(tri) - fixed
print('G5, PA, PB, W: %d operators in the cube, %d with dimer 8, %d conditions from the lattice sum, leaves %d' % (free, sym(tri), fixed, cube))
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'count.npy'), [cube, x_new, y_new])
print('sum without M9 and before removing the present operators: %d' % (cube + x_new + y_new))

# ---- M9: 23 states of each plaquette, or total spin 0, 1, >= 2 outside them
def turned_states(k):
    y, s = C.plaquette_turn(k)
    X = np.zeros((23, 23))
    X[np.arange(23), y] = s
    return X


one_m = C.PLAQUETTE.m
RT = [turned_states(k) for k in range(4)]


def multiplicity_traces(diag, m):
    tr = [diag[m == M_].sum() for M_ in range(m.max() + 2)]
    return [tr[J] - tr[J + 1] for J in range(m.max() + 1)]


def invariant(elements):
    """Dimension of the invariant symmetric operators that annihilate state 0, from the traces of g and g^2 for every g."""
    tot = 0
    for (c, e), (c2, e2) in elements:
        c, c2 = [c[0] - e] + c[1:], [c2[0] - e2] + c2[1:]
        tot += sum((x * x + y) / 2 for x, y in zip(c, c2))
    return tot / len(elements)


def two(a, b, swap):
    X = np.einsum('ij,kl->ikjl', RT[a % 4], RT[b % 4]).reshape(529, 529)
    return X.reshape(529, 23, 23).transpose(0, 2, 1).reshape(529, 529) if swap else X


m2 = np.add.outer(one_m, one_m).ravel()
el = []
for k in range(4):
    for sw in (0, 1):
        X = two(k, -k, sw)
        el.append(tuple((multiplicity_traces(np.diag(Z), m2), round(Z[0, 0])) for Z in (X, X @ X)))
pp, pp_inv = invariant(el[:1]), invariant(el)
one_el = [tuple((multiplicity_traces(np.diag(Z), one_m), 0) for Z in (RT[k], RT[k] @ RT[k])) for k in range(4)]
pq, pq_inv = invariant(one_el[:1]), invariant(one_el)
vac_el = [tuple((multiplicity_traces(np.diag(Z), one_m), round(Z[0, 0])) for Z in (RT[k], RT[k] @ RT[k])) for k in range(4)]
m9 = pp - pp_inv + 6 * pq - 3 * pq_inv + 9 - 6
shared = 2 * (invariant(vac_el[:1]) + 3) - (invariant(vac_el) + 3)
ws = 170
print('M9: %d independent, %d of them on a single plaquette and contained in PA, PB' % (m9, shared))
print('WS, which the walls W contain: %d' % ws)
print('independent new parameters: %d' % (cube + x_new + y_new + m9 - shared - ws))
