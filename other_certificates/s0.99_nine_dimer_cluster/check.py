#!/usr/bin/env python3
"""Certificate that the product of dimer singlets is the unique ground state of the 3D orthogonal-dimer model.

Sites of the lattice are dimers at p = (x, y, z); a dimer lies along x if x + y + z is even and along y if it is odd.
With T = S_0 + S_1 the total spin of a dimer and P_T = S_0.S_1 + 3/4,
    H = sum_p P_T(p) + g sum_<p,q> S_{p,a}.T_q + h sum_<p,q> T_p.T_q ,
where g acts on neighbours in a layer (a is the spin of the dimer that points at the other one) and h on neighbours
in adjacent layers. H annihilates the product Phi of all dimer singlets.
If certificate.json says model = 2D, the statement is about a single layer, without the term h. With model = 3D+C9 the statement is
that of 3D, and the cluster C9 takes the place of L2_V.

Proof. (1) H = sum_c w_c H_c with w_c > 0, checked in rational arithmetic on the infinite lattice modulo translations by
even vectors; every cluster fits into the box, so the identity holds on every periodic box of the stated sizes.
(2) H_c Phi_c = 0 and H_c >= lambda_c (1 - |Phi_c><Phi_c|) with lambda_c > 0 for every cluster, checked block by block.
A state of energy zero is therefore a singlet on every dimer of every cluster, and the gap is at least
sum_c w_c (clusters of type c per dimer) lambda_c, because 1 - |Phi_c><Phi_c| >= P_T(p) for every dimer p of c.

Operators. Every operator X except P_T, S.T and T.T is free apart from its symmetry: real symmetric, invariant under total
spin, invariant under (or alternating under) the slot transformations in SYMMETRY, and zero on Phi where stated. The numbers
in parameters.npz give a floating-point matrix; the exact X is its orthogonal projection onto the linear space with these
properties. The projections commute, so the distance is at most the sum of the single distances, which are measured:
for spin, |X - PX|_F^2 <= |[S^+, X]|_F^2 / 2, because sum_a ad(S^a)^2 >= 2 on everything that is not invariant.
WVT and WS are not projected in floating point: their matrices stay as stored, and the distance to the projection is measured.

WVT acts on four dimers and the dimer e above or below the first of them: WVT = sum_a A^a T_e^a. The exact A^a, equal to
tr_e(WVT T_e^a) / 2, form a vector operator on the four dimers. In L1 they add to the vector operator V in V.S_e, where S_e is the
total spin of the dimers above and below. For every vector operator V^+ = [V^z, S^+], so that between highest-weight vectors
<S|V^+|S - 1> = -<S|S^+ V^z|S - 1>. WS acts on a side wall of L2_V; it changes sign under the transformation in ODD.

C9 is L2_V and dimer 8 below its dimer 0, with weight 1/8 in each of the eight positions given by CUBE, the symmetries of two stacked
plaquettes. The terms of L2_V are invariant under CUBE, so with these terms alone the eight positions add up to L2_V. The other terms
of C9 are (the fifth dimer of A and T lies above or below the first of the other four, X and Y act on both of these dimers)
  A.i, T.i  four dimers and a fifth one, in the i-th such position in C9. T.i is the part of the stored matrix G5.i in which the fifth
            dimer is a triplet before and after, A.i the rest; T.8 = G5.8 contains dimer 8.
  PA, PB, W.j, M9  the two plaquettes, the four side walls, and both plaquettes together (retained states as for MV).
  X1, X2    one or both of the outer dimers are triplets. X2 conserves their combined spin; X1 leaves the triplet on the same dimer.
  Y         both are triplets, and their combined spin changes between 1 and 0 or 2. It is odd under their exchange, because
            the combined spins 0 and 2 are even and 1 is odd, and therefore cancels between the two cubes that contain it.
X1 and X2 also enter L1 and cancel between L1 and C9. From the others the mean over equivalent positions in C9 is subtracted, in
cluster_terms or, for M9, in the matrix. X1, X2, Y are defined by the invariant operator nearest to the stored one, on four dimers and
one site that carries the combined spin; the isometry from this site to the outer dimers is exact.

L1 with X1, X2: for n triplets with combined spin s on the outer dimers, X = sum_k sum_q (-1)^q A^k_q t^k_-q with the tensor operators
t^k of rank k <= 2 s on the spin s and A^k_0 = (2 k + 1) / (2 s + 1) sum_m cg(s, m, k, 0, s, m) <s, m|X|s, m>. By the theorem of Wigner
and Eckart all matrix elements follow from <S1, S|A^k_0|S, S> with S1 >= S, and |S1, S> = (S^-)^(S1 - S) |S1, S1> / norm.

Blocks. A block is the space of highest-weight vectors of spin S with given signs under commuting lattice reflections.
B holds approximately orthonormal vectors of that space. If B has as many columns as the exact dimension (a trace of signed
permutations), |B^T B - 1| <= e and the columns are within r of the space, then an exact orthonormal basis lies within
beta = e + r + r^2 of B. The distance of x to the highest-weight space is at most |S^+ x| / sqrt(2 (S + 1)).
The smallest eigenvalue of a block is at least
    shift - |A - shift - L L^T| - |A - B^T X B| - |X - H_c| - (2 beta + beta^2) |H_c|
for any matrix L; L is a Cholesky factor from LAPACK that need not be accurate.

Assumption on the arithmetic: IEEE-754 binary64, round to nearest, and matrix products by the ordinary summation formula in
any order, with or without fused multiply-add, so that |fl(AB) - AB| <= gamma_k |A||B| for inner dimension k. Underflow is
counted in the Cholesky step only; elsewhere the entries are far from the underflow threshold or exactly zero.

The exact operators are the projections of the matrices computed in the same run, so all clusters must be checked in one run.
Printed bounds are rounded down.

The gap in (2) counts the clusters per dimer: the anchor of a cluster is one of its dimers, and every dimer is the anchor of
ORIENTATIONS[c] clusters of type c.

Usage: python3 check.py            (numpy and scipy; reads parameters.npz and certificate.json from its own folder)
       python3 check.py L2_V L1    (only some clusters, which proves nothing about H)"""

import json, os, sys, time
from collections import defaultdict
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import product
from math import factorial, prod, sqrt
import numpy as np
from scipy import sparse
from scipy.linalg.lapack import dpotrf

U, UP, TINY = 2.0**-53, 1 + 1e-6, 1e-280  # unit roundoff; inflation for the rounding of the bounds themselves; underflow


def down(x, digits):
    return f'{x - abs(x) * 10.0**-digits:.{digits}e}'


def gam(k):
    return UP * k * U / (1 - k * U)


def fro(x):
    return UP * float(np.sqrt(np.sum(np.square(x.data if sparse.issparse(x) else x))))


def require(ok, what):
    if not ok:
        raise SystemExit('CERTIFICATE REJECTED: ' + what)


# ==================================================================== clusters and the lattice sum
# A frame is a tuple of (dimer, flip); slot k of an operator acts on the k-th dimer, and flip = 1 exchanges its two spins.
# A slot transformation has the same form, (source slot, flip).
ROT = ((1, 0), (2, 1), (3, 0), (0, 1))


def move(F, g):
    return tuple((F[s][0], F[s][1] ^ f) for s, f in g)


def rot(F, k):
    for _ in range(k % 4):
        F = move(F, ROT)
    return F


def unit(n, start=0):
    return tuple((start + i, 0) for i in range(n))


def pair(k, l, swap):
    a, b = rot(unit(4), k), rot(unit(4, 4), l)
    return b + a if swap else a + b


def flip(n, *slots):
    return tuple((i, int(i in slots)) for i in range(n))


TURNS = tuple(rot(unit(4), r) for r in range(4))
CUBE = tuple(pair(r, -r, False) for r in range(4)) + tuple(pair(-r, r, True) for r in range(4))  # symmetries of two stacked plaquettes
EXCHANGE = ((0, 0), (1, 0), (2, 0), (3, 0), (5, 0), (4, 0))  # of the dimers above and below
WALLS_9 = tuple('W.%d' % j for j in range(4))
# The 2D model uses O4 and O4b on different squares of L1 and the operators O6b, W6b without the reflection of O6, W6.
SYMMETRY = {
    'PT': [flip(1, 0)],
    'ST': [flip(2, 1)],
    'TT': [flip(2, 0), flip(2, 1), ((1, 0), (0, 0))],
    'O4': [],
    'O4b': [],
    'O4R': [],
    'WP': [ROT],
    'WC': [ROT],
    'WB': [rot(unit(4), 2)],
    'WV': [flip(5, 4)],
    'WVT': [flip(5, 4)],
    'WS': [((2, 1), (3, 0), (0, 1), (1, 0)), flip(4, 1, 3)],
    'O6b': [],
    'W6b': [],
    'O6': [((2, 0), (1, 1), (0, 0), (5, 1), (4, 0), (3, 1))],
    'W6': [((2, 0), (1, 1), (0, 0), (5, 1), (4, 0), (3, 1))],
    'MH2D': [pair(2, 2, True)],
    'MH3D': [pair(2, 2, True)],
    'MV': [pair(0, 0, True), pair(1, 3, False)],
    'M9': [],
    'PA': [],
    'PB': [],
    **{op: [] for op in WALLS_9},
    **{'A.%d' % i: [] for i in range(8)},
    **{'T.%d' % i: [flip(5, 4)] for i in range(9)},
    **{op: [EXCHANGE, flip(6, 4), flip(6, 5)] for op in ('X1', 'X2', 'Y')},
}
ALTERNATING = {'O4': TURNS, 'O4b': TURNS, 'O4R': TURNS, 'M9': CUBE}  # the sum over these transformations of the frame vanishes
ODD = {'WS': flip(4, 1, 3), 'Y': EXCHANGE}  # the operator changes sign under this transformation
ANNIHILATES = ('O4', 'O4b', 'O4R', 'WP', 'WC', 'WB', 'WS', 'O6', 'O6b', 'W6', 'W6b', 'MH2D', 'MH3D', 'MV', 'M9')
AS_STORED = ('WS', 'PA', 'PB') + WALLS_9  # the distance to the class is measured without a projection


def orbit(op, F):
    """Frames related to F by the symmetry of the operator, with the sign of the operator on them."""
    seen, todo = {F: 1}, [F]
    while todo:
        x = todo.pop()
        for g in SYMMETRY[op]:
            y, sign = move(x, g), -seen[x] if ODD.get(op) == g else seen[x]
            if y not in seen:
                seen[y] = sign
                todo.append(y)
            require(seen[y] == sign, 'the operator vanishes by symmetry')
    return seen


DIAMOND = ((0, 0), (1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (-1, 1), (1, -1))  # dimers 0..8 of L1
SQUARES = (
    ((0, 0), (1, 0), (2, 0), (3, 0)),
    ((0, 1), (4, 1), (5, 1), (6, 1)),
    ((0, 1), (4, 0), (7, 1), (3, 0)),
    ((0, 0), (1, 1), (8, 0), (6, 1)),
)
RECTANGLES = (
    ((4, 0), (0, 0), (1, 0), (7, 0), (3, 0), (2, 0)),
    ((1, 1), (0, 1), (4, 1), (8, 1), (6, 1), (5, 1)),
    ((8, 1), (1, 0), (2, 1), (6, 0), (0, 1), (3, 0)),
    ((7, 0), (4, 1), (5, 0), (3, 1), (0, 0), (6, 1)),
)
WALLS = (  # side walls of L2_V
    ((0, 0), (1, 0), (7, 0), (4, 0)),
    ((1, 0), (2, 1), (6, 0), (7, 1)),
    ((2, 1), (3, 1), (5, 1), (6, 1)),
    ((3, 1), (0, 0), (4, 1), (5, 0)),
)
CLUSTERS = {
    '3D': ('L2_V', 'L2_H', 'L3_3D', 'L3_2D', 'L1'),
    '3D+C9': ('C9', 'L2_H', 'L3_3D', 'L3_2D', 'L1'),
    '2D': ('L2_H', 'L3_2D', 'L1'),
}
WEIGHT = {'L1': Fr(1), 'L2_H': Fr(1, 4), 'L2_V': Fr(1), 'C9': Fr(1, 8), 'L3_2D': Fr(1, 4), 'L3_3D': Fr(1, 4)}
ORIENTATIONS = {'L1': 1, 'L2_H': 2, 'L2_V': 1, 'C9': 8, 'L3_2D': 1, 'L3_3D': 2}


def centred(op, F, frames):
    """The operator on F minus its mean over equivalent frames."""
    return [(Fr(1), '1', op, F)] + [(Fr(-1, len(frames)), '1', op, G) for G in frames]


def cluster_terms(name, model):
    """List of (rational coefficient, scalar, operator, frame)."""
    T, three, nine = [], model != '2D', model == '3D+C9'
    O6, W6 = ('O6', 'W6') if three else ('O6b', 'W6b')
    if name == 'L1':  # dimers 9 and 10 lie above and below dimer 0
        for i, F in enumerate(SQUARES):
            T += [(Fr(1, 4), '1', 'PT', F[:1])]
            T += [(Fr(1, 8), 'g', 'ST', ((F[a][0], F[a][1] ^ s), F[b])) for a, s, b in ((0, 1, 1), (1, 1, 2), (2, 0, 3), (3, 0, 0))]
            if three:
                T += [(Fr(1), '1', 'O4', F), (Fr(-1, 16), '1', 'WP', F), (Fr(-1, 8), '1', 'WB', F), (Fr(-1, 4), '1', 'WC', F)] + [
                    (Fr(1), '1', op, F + ((e, 0),)) for op in ('WV', 'WVT') for e in (9, 10)
                ]
                T += [(Fr(1), '1', op, F + ((9, 0), (10, 0))) for op in ('X1', 'X2') if nine]
            elif i < 2:
                T += [(Fr(1), '1', 'O4', F), (Fr(-1, 8), '1', 'WP', F)]
            else:
                T += [(Fr(1), '1', 'O4b', F), (Fr(-1, 4), '1', 'WB', F)]
        for r, F in enumerate(RECTANGLES):
            T += [(Fr(1 if r < 2 else -1), '1', O6, F), (Fr(-1, 4), '1', W6, F)]
        if three:
            T += [(Fr(-2), 'cv0', 'PT', ((0, 0),))] + [(Fr(1), 'cv0', 'PT', ((e, 0),)) for e in (9, 10)]
            for e in (9, 10):
                T += [(Fr(1, 2), 'h', 'TT', ((0, 0), (e, 0))), (Fr(-1, 2), 'a', 'TT', ((0, 0), (e, 0)))]
                T += [(Fr(1), 'ct1' if d in (1, 3, 4, 6) else 'ct2', 'TT', ((d, 0), (e, 0))) for d in range(1, 9)]
    A, B = unit(4), unit(4, 4)
    if name == 'L2_H':
        T += [
            (Fr(1, 4), '1', 'WP', A),
            (Fr(1, 4), '1', 'WP', B),
            (Fr(1), '1', 'O4R', A),
            (Fr(1), '1', 'O4R', rot(B, 2)),
            (Fr(1), '1', 'WB', ((4, 1), (1, 0), (2, 1), (7, 0))),
            (Fr(1), '1', W6, ((1, 0), (4, 0), (5, 0), (2, 0), (7, 0), (6, 0))),
            (Fr(1), '1', W6, ((7, 1), (2, 1), (3, 1), (4, 1), (1, 1), (0, 1))),
            (Fr(-1), '1', 'MH2D', A + B),
        ]
        if three:
            T += [(Fr(-1), '1', 'MH3D', A + B)]
    if name in ('L2_V', 'C9'):  # dimers 4, 7, 6, 5 lie above dimers 0, 1, 2, 3
        for F, partner in ((A, (4, 7, 6, 5)), (B, (0, 3, 2, 1))):
            T += [(Fr(1, 2), '1', 'WC', F)] + [
                (Fr(-1), '1', op, rot(F, r) + ((partner[r], 0),)) for op in ('WV', 'WVT') for r in range(4)
            ]
        T += [(Fr(1), '1', 'WS', F) for F in WALLS]
        T += [(Fr(1, 4), 'a', 'TT', ((u, 0), (v, 0))) for u, v in ((0, 4), (1, 7), (2, 6), (3, 5))]
        T += [(Fr(-1), 'ct1', 'TT', ((u, 0), (v, 0))) for u, v in ((0, 7), (1, 4), (1, 6), (2, 7), (2, 5), (3, 6), (3, 4), (0, 5))]
        T += [(Fr(-2), 'ct2', 'TT', ((u, 0), (v, 0))) for u, v in ((0, 6), (2, 4), (1, 5), (3, 7))]
        T += [(Fr(-1, 2), '1', 'MV', A + B)]
    if name == 'C9':  # dimer 8 lies below dimer 0
        five, both = [g[:5] for g in CUBE], A + ((4, 0), (8, 0))
        for i, F in enumerate(five):
            T += centred('A.%d' % i, F, five)
        five.append(A + ((8, 0),))
        for i, F in enumerate(five):
            T += centred('T.%d' % i, F, five)
        for op, F in (('PA', A), ('PB', B)):
            T += centred(op, F, [g[:4] for g in CUBE])
        for op, F in zip(WALLS_9, WALLS):
            T += centred(op, F, [G for W in WALLS for G in sorted(orbit('WS', W))])
        T += [(Fr(1), '1', 'M9', A + B), (Fr(-4), '1', 'X1', both), (Fr(-4), '1', 'X2', both), (Fr(4), '1', 'Y', both)]
    P = lambda p, k: rot(unit(4, 4 * p), k)  # plaquette p holds dimers 4p .. 4p + 3
    if name == 'L3_2D':
        T += [(Fr(1, 2), '1', 'MH2D', P(u, k) + P(v, k)) for u, v, k in ((0, 1, 0), (2, 3, 0), (0, 2, 3), (1, 3, 3))]
    if name == 'L3_3D':
        T += [(Fr(1, 2), '1', 'MH3D', P(u, k) + P(v, k)) for u, v, k in ((0, 1, 0), (2, 3, 1))]
        T += [(Fr(1, 2), '1', 'MV', P(u, 0) + P(v, 0)) for u, v in ((0, 2), (1, 3))]
    return T


def dimers_of(sites):
    return tuple((4 * q + d, f) for q, k in sites for d, f in rot(unit(4), k))


def reflections(name, model):
    """Commuting symmetries of order two of a cluster: dimer d goes to dimer g[d][0], with its spins exchanged if g[d][1] = 1."""
    if name == 'L1':
        both = [
            tuple(zip((0, 4, 5, 6, 1, 2, 3, 8, 7, 9, 10), (1,) * 9 + (0, 0))),
            tuple(zip((0, 4, 7, 3, 1, 8, 6, 2, 5, 9, 10), (1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0))),
        ]
        return both if model != '2D' else both[:1]
    if name == 'C9':
        return [flip(9, 8)]
    if name == 'L3_2D':
        return [dimers_of(((3, 2), (2, 2), (1, 2), (0, 2)))]
    if name == 'L3_3D':
        return [dimers_of(((1, 2), (0, 2), (3, 2), (2, 2))), dimers_of(((2, 1), (3, 1), (0, 3), (1, 3)))]
    return []


def add(p, *v):
    return tuple(p[i] + sum(q[i] for q in v) for i in range(3))


def times(k, v):
    return tuple(k * c for c in v)


def parity(p):
    return sum(p) & 1


def placement(name, p, s):
    """Lattice site and flip of every dimer of the cluster with anchor p and orientation s."""
    if name == 'L1':
        if parity(p):  # turned by 90 degrees, which exchanges the spins of the dimers along y
            plane = [(add(p, (-b, a, 0)), (a + b) % 2) for a, b in DIAMOND]
        else:
            plane = [(add(p, (a, b, 0)), 0) for a, b in DIAMOND]
        return tuple(plane + [(add(p, (0, 0, 1)), 0), (add(p, (0, 0, -1)), 0)])

    def square(q):
        a, b = ((0, 1, 0), (1, 0, 0)) if parity(q) else ((1, 0, 0), (0, 1, 0))
        return tuple((c, 0) for c in (q, add(q, a), add(q, a, b), add(q, b)))

    def shift(F, v):
        return tuple((add(c, v), f) for c, f in F)

    if name == 'C9':
        F = put(CUBE[s], placement('L2_V', p, 0))
        return F + ((add(times(2, F[0][0]), times(-1, F[4][0])), 0),)
    F, top = rot(square(p), s), rot(square(add(p, (0, 0, 1))), -s)
    a, b = (times(2, add(G[1][0], times(-1, G[0][0]))) for G in (F, rot(F, 1)))
    if name == 'L2_H':
        return F + shift(F, a)
    if name == 'L2_V':
        return F + top
    if name == 'L3_2D':
        return F + shift(F, a) + shift(F, times(-1, b)) + shift(F, add(a, times(-1, b)))
    if name == 'L3_3D':
        return F + shift(F, a) + top + shift(top, a)


def put(F, loc):
    return tuple((loc[d][0], loc[d][1] ^ f) for d, f in F)


def even_translate(F):
    p = F[0][0]
    t = times(-1, p) if parity(p) == 0 else add((1, 0, 0), times(-1, p))
    return tuple((add(q, t), f) for q, f in F)


class Ledger:
    """Formal sum of operators on frames; two frames are identified, up to the sign, if a symmetry of the operator relates them."""

    def __init__(self, normal):
        self.normal, self.c = normal, defaultdict(Fr)

    def add(self, w, scalar, op, F):
        if op in ALTERNATING:
            turns = [self.normal(move(F, g)) for g in ALTERNATING[op]]
            low, last = min(turns), len(turns) - 1
            require(len(set(turns)) == last + 1, 'frame orbit')
            for j in range(last):
                self.c[scalar, op, low, j] += w * ((turns.index(low) == j) - (turns.index(low) == last))
        else:
            images = orbit(op, F)
            low = min(self.normal(x) for x in images)
            sign = {s for x, s in images.items() if self.normal(x) == low}
            require(len(sign) == 1, 'the operator vanishes in the sum')
            self.c[scalar, op, low] += w * sign.pop()

    def value(self):
        return {k: v for k, v in self.c.items() if v}


def anchors(name, model):
    """Anchors modulo even translations. In the 2D model L2_H and L3_2D start only at even sites, with twice the weight."""
    return ((0, 0, 0),) if model == '2D' and name != 'L1' else ((0, 0, 0), (1, 0, 0))


def check_lattice_sum(model):
    led, up, size, dimension = Ledger(even_translate), (0, 0, 1), [0, 0, 0], 3 if model != '2D' else 2
    require(set(CUBE) == set(orbit('MV', unit(8))), 'CUBE is not a group')
    for name in CLUSTERS[model]:
        terms = cluster_terms(name, model)
        used = sorted({d for t in terms for d, _ in t[3]})
        start = anchors(name, model)
        for p in start:
            for s in range(ORIENTATIONS[name]):
                loc = placement(name, p, s)
                sites = [loc[d][0] for d in used]
                require(len(set(sites)) == len(sites), 'overlapping sites')
                require(p in sites, 'anchor')  # used for the gap
                size = [max(m, max(q[i] for q in sites) - min(q[i] for q in sites) + 1) for i, m in enumerate(size)]
                for w, scalar, op, F in terms:
                    led.add(WEIGHT[name] * Fr(2, len(start)) * w, scalar, op, put(F, loc))
    nonzero = len(led.value())
    for p in ((0, 0, 0), (1, 0, 0)):
        led.add(Fr(-1), '1', 'PT', ((p, 0),))
        for axis, e in enumerate(((1, 0, 0), (0, 1, 0))):
            q = add(p, e)
            led.add(Fr(-1), 'g', 'ST', ((p, 1), (q, 0)) if parity(p) == axis else ((q, 0), (p, 0)))
        if dimension == 3:
            led.add(Fr(-1), 'h', 'TT', ((p, 0), (add(p, up), 0)))
    require(nonzero > 0 and not led.value(), 'the cluster operators do not add up to H')
    return [2 * ((m + 1) // 2) for m in size[:dimension]]


def check_reflections(name, model):
    terms = cluster_terms(name, model)
    gens = reflections(name, model)
    n = len(gens[0]) if gens else 0

    def total(g):
        led = Ledger(lambda F: F)
        for w, scalar, op, F in terms:
            led.add(w, scalar, op, put(F, g))
        return led.value()

    for g in gens:
        require(put(g, g) == unit(n), name + ': not of order two')
        require(total(g) == total(unit(n)), name + ': not a symmetry')
        for f in gens:
            require(put(g, f) == put(f, g), name + ': symmetries do not commute')


# ==================================================================== spins
class Site:
    """Direct sum of multiplets with integer spins; states of a multiplet are ordered m = -j .. j."""

    def __init__(s, spins):
        s.spins = tuple(spins)
        s.first = np.cumsum([0] + [2 * j + 1 for j in spins])[:-1]
        s.m = np.concatenate([np.arange(-j, j + 1) for j in spins])
        s.type = np.repeat(np.arange(len(spins)), [2 * j + 1 for j in spins])
        j = np.repeat(spins, [2 * j + 1 for j in spins])
        s.d = len(s.m)
        s.up = np.sqrt(np.maximum(j * (j + 1) - s.m * (s.m + 1), 0).astype(float))


DIMER = Site((0, 1))  # singlet; triplet
TRIPLET, TWO_TRIPLETS = Site((1,)), Site((0, 1, 2))  # the second by combined spin
PLAQUETTE = Site((0,) * 6 + (1,) * 4 + (2,))  # the 23 retained states of four dimers


# Label maps (y, sign): the state x of the frame F, seen from the transformed frame, is sign[x] times the state y[x].
def dimer_flip(f):
    return np.arange(4), np.array([-1.0 if f else 1.0, 1, 1, 1])


def plaquette_turn(k):
    y, s = np.arange(23), np.ones(23)
    y1, s1 = y.copy(), s.copy()
    y1[4], y1[5], y1[9:12], y1[12:15] = 5, 4, np.arange(12, 15), np.arange(9, 12)
    s1[[2, 5, 6, 7, 8, 12, 13, 14]] = -1
    for _ in range(k % 4):
        s = s1 * s[y1]
        y = y[y1]
    return y, s


@lru_cache(None)
def cg(j1, m1, j2, m2, J, M):
    if m1 + m2 != M or not abs(j1 - j2) <= J <= j1 + j2 or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    f = factorial
    pre = (
        Fr((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J), f(j1 + j2 + J + 1))
        * f(J + M)
        * f(J - M)
        * f(j1 - m1)
        * f(j1 + m1)
        * f(j2 - m2)
        * f(j2 + m2)
    )
    s = sum(
        Fr((-1) ** k, f(k) * f(j1 + j2 - J - k) * f(j1 - m1 - k) * f(j2 + m2 - k) * f(J - j2 + m1 + k) * f(J - j1 - m2 + k))
        for k in range(max(0, j2 - J - m1, j1 - J + m2), min(j1 + j2 - J, j1 - m1, j2 + m2) + 1)
    )
    return (1 if s > 0 else -1) * sqrt(pre * s * s) if s else 0.0


@lru_cache(None)
def couple(js, top_only):
    """Sequential coupling. conf[M]: rows of m-values; comp[J, M]: coupled states by configurations (only M = J if top_only)."""
    if not js:
        return {0: np.zeros((1, 0), int)}, {(0, 0): np.ones((1, 1))}
    conf0, comp0 = couple(js[:-1], False)
    j, top = js[-1], sum(js[:-1])
    conf, comp = {}, {}
    for M in range(-top - j, top + j + 1):
        ms = [m for m in range(-j, j + 1) if abs(M - m) <= top]
        conf[M] = np.concatenate([np.hstack([conf0[M - m], np.full((len(conf0[M - m]), 1), m)]) for m in ms])
        for K in range(abs(M), top + j + 1):
            if top_only and M != K:
                continue
            rows = [
                np.hstack(
                    [
                        cg(J, M - m, j, m, K, M) * comp0[J, M - m] if abs(M - m) <= J else np.zeros((len(comp0[J, J]), len(conf0[M - m])))
                        for m in ms
                    ]
                )
                for J in range(top + 1)
                if (J, J) in comp0 and abs(J - j) <= K <= J + j
            ]
            if rows:
                comp[K, M] = np.concatenate(rows)
    return conf, comp


class Space:
    """Product states of the sites with total S^z = M."""

    def __init__(s, sites, M):
        s.sites, s.M, n = sites, M, len(sites)
        s.stride = np.ones(n, int)
        for i in range(n - 2, -1, -1):
            s.stride[i] = s.stride[i + 1] * sites[i + 1].d
        tot = np.zeros(1, int)
        for x in sites:
            tot = np.add.outer(tot, x.m).ravel()
        s.states = np.flatnonzero(tot == M)
        s.dim = len(s.states)
        s.index = np.full(len(tot), -1)
        s.index[s.states] = np.arange(s.dim)
        s.digits = [s.states // s.stride[i] % sites[i].d for i in range(n)]


@lru_cache(None)
def space(sites, M):
    return Space(sites, M)


@lru_cache(None)
def raising(sites, M, coef=None):
    """sum_i coef_i S_i^+ from S^z = M to M + 1."""
    a, b = space(sites, M), space(sites, M + 1)
    r, c, v = [], [], []
    for i, x in enumerate(sites):
        k = np.flatnonzero(x.up[a.digits[i]] > 0)
        r.append(b.index[a.states[k] + a.stride[i]])
        c.append(k)
        v.append((1.0 if coef is None else coef[i]) * x.up[a.digits[i][k]])
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (b.dim, a.dim))


# ==================================================================== local operators
class Op:
    """Real symmetric matrix that conserves S^z: one block per M on space(sites, M). err bounds the distance to the exact operator."""

    def __init__(s, sites, mats, err=0.0):
        s.sites, s.mats, s.err = sites, mats, err

    def fro(s):
        return UP * sqrt(sum(fro(m) ** 2 for m in s.mats.values()))

    def norm(s):
        return UP * max(
            sqrt(np.abs(m).sum(0).max() * np.abs(m).sum(1).max()) if m.size else 0.0 for m in s.mats.values()
        )  # of |X|, hence of X


def spins_of(sites):
    return range(-sum(max(x.spins) for x in sites), sum(max(x.spins) for x in sites) + 1)


def zero_op(sites):
    return Op(sites, {M: np.zeros((space(sites, M).dim,) * 2) for M in spins_of(sites)})


def transform(X, slots):
    """X on a transformed frame, written in the original one. slots[k] = (source site, label map)."""
    out = {}
    for M, m in X.mats.items():
        sp = space(X.sites, M)
        y, s = 0, 1.0
        for k, (src, (lab, sign)) in enumerate(slots):
            d = sp.digits[src]
            y = y + lab[d] * sp.stride[k]
            s = s * sign[d]
        i = sp.index[y]
        out[M] = m[np.ix_(i, i)] * np.multiply.outer(s, s) if sp.dim else m
    return Op(X.sites, out, X.err)


def plaquette_slots(F):
    """Writes a frame of whole plaquettes as (plaquette, turn)."""
    out = []
    for h in range(0, len(F), 4):
        hit = [(q, k) for q in range(4) for k in range(4) if rot(unit(4, 4 * q), k) == F[h : h + 4]]
        require(len(hit) == 1, 'plaquette frame')
        out += hit
    return out


def slot_maps(sites, F):
    if sites[0] is PLAQUETTE:
        return [(q, plaquette_turn(k)) for q, k in plaquette_slots(F)]
    return [(d, dimer_flip(f)) for d, f in F]


@lru_cache(None)
def coupled_basis(sites):
    """Complete coupled basis {(J, M): matrix over space(sites, M)}; the first vector of J = 0 has every site in its state 0."""
    out = defaultdict(list)
    for t in product(*[range(len(x.spins)) for x in sites]):
        js = tuple(x.spins[a] for x, a in zip(sites, t))
        conf, comp = couple(js, False)
        for (J, M), c in comp.items():
            sp = space(sites, M)
            code = sum((sites[i].first[t[i]] + js[i] + conf[M][:, i]) * sp.stride[i] for i in range(len(sites)))
            full = np.zeros((len(c), sp.dim))
            full[:, sp.index[code]] = c
            out[J, M].append(full)
    return {k: np.concatenate(v) for k, v in out.items()}


def spin_distance(X):
    tot = 0.0
    n = len(X.sites)
    smax = sum(x.up.max() for x in X.sites)
    for M, m in X.mats.items():
        if M + 1 in X.mats and m.size and X.mats[M + 1].size:
            R = raising(X.sites, M)
            tot += fro(R @ m - (R.T @ X.mats[M + 1].T).T) ** 2
    return UP * (sqrt(tot / 2) + 2 * smax * gam(n + 2) * X.fro())


def symmetrize(name, X, sites):
    """Applies the symmetries of the operator class and bounds the distance of the result to the class."""
    n = len(SYMMETRY[name][0]) if SYMMETRY[name] else 4
    start = unit(n)

    def mean(X, frames):
        Y = zero_op(sites)
        for F in frames:
            Z = transform(X, slot_maps(sites, F))
            for M in Y.mats:
                Y.mats[M] += Z.mats[M] / len(frames)
        return Y

    turns = ALTERNATING.get(name)
    signs = orbit(name, start)
    group = sorted(signs) if SYMMETRY[name] and name not in ('WV', 'WVT') else [start]
    stored = name in AS_STORED
    if turns:
        Y = mean(X, turns)
        X.mats = {M: X.mats[M] - Y.mats[M] for M in X.mats}
    elif len(group) > 1 and not stored:
        X = mean(X, group)
    if name in ANNIHILATES and not stored:
        X.mats[0][0, :] = 0
        X.mats[0][:, 0] = 0
    err = spin_distance(X)
    if turns:
        err += mean(X, turns).fro() + (4 + len(turns)) * U * X.fro()
    elif len(group) > 1:
        err += (
            max(Op(sites, {M: signs[F] * transform(X, slot_maps(sites, F)).mats[M] - X.mats[M] for M in X.mats}).fro() for F in group)
            + 2 * U * X.fro()
        )
    if stored:
        err += 2 * fro(X.mats[0][0])
    X.err = UP * err
    return X


# ==================================================================== parameters
class Parameters:
    def __init__(s, folder):
        info = json.load(open(os.path.join(folder, 'certificate.json')))
        s.info, s.model = info, info['model']
        require(s.model in CLUSTERS, 'model')
        raw = np.load(os.path.join(folder, 'parameters.npz'))
        s.raw = raw
        s.shift = info['shift']
        unit_ = 2.0 ** -info['bits']
        s.exact = {k: Fr(info[k]) for k in ('g', 'h') if k in info}
        s.exact['1'] = Fr(1)
        for k in ('a', 'cv0', 'ct1', 'ct2') if s.model != '2D' else ():
            s.exact[k] = Fr(int(raw[k]), 2 ** info['bits'])
        s.unit, s.op, D4, D6 = unit_, {}, (DIMER,) * 4, (DIMER,) * 6
        three = s.model != '2D'
        for name in ('O4', 'WP', 'WB', 'O4R') + (('WC', 'WV', 'WS') if three else ('O4b',)):
            s.op[name] = s.load(name, D4)
        for name in ('O6', 'W6') if three else ('O6b', 'W6b'):
            s.op[name] = s.load(name, D6)
        nine = s.model == '3D+C9'
        s.pairs = {name: s.load_pair(name) for name in ('MH2D',) + (('MH3D', 'MV') if three else ()) + (('M9',) if nine else ())}
        r = sqrt(0.5)
        Tz, Tp = np.diag([0.0, -1, 0, 1]), np.zeros((4, 4))
        Tp[2, 1] = Tp[3, 2] = sqrt(2.0)
        Sz, Sp = Tz / 2, Tp / 2
        Sz[0, 2] = Sz[2, 0] = 0.5
        Sp[3, 0], Sp[0, 1] = -r, r  # spin 0 of the dimer; singlet = (up down - down up) / sqrt 2

        def dot(az, ap, bz, bp):
            return np.kron(az, bz) + (np.kron(ap, bp.T) + np.kron(ap.T, bp)) / 2

        s.op['PT'] = s.dense(np.diag([0.0, 1, 1, 1]), 1)
        s.op['ST'] = s.dense(dot(Sz, Sp, Tz, Tp), 2)
        s.op['TT'] = s.dense(dot(Tz, Tp, Tz, Tp), 2)
        if three:
            five = D4 + (DIMER,)
            X = zero_op(five)
            add_embedded(X, 1.0, s.op['WV'], (0, 1, 2, 3))
            for M in X.mats:
                t = space(five, M).digits[4] > 0
                X.mats[M] *= np.multiply.outer(t, t)
            X.err = s.op['WV'].err
            s.op['WV4'] = s.op['WV']
            s.op['WV'] = X
            X = s.op['WVT'] = s.load('WVT', five)
            full = full_matrix(X)
            Az, Ap = (np.einsum('iajb,ba->ij', full.reshape(256, 4, 256, 4), t) / 2 for t in (Tz, Tp))
            X.err = UP * (X.err + fro(full - dot(Az, Ap, Tz, Tp)) + gam(24) * X.fro())
            s.op['WVTz'] = restrict(D4, Az)
            s.op['WVTz'].err = X.err  # |tr_e(Y T^z) / 2|_F <= |Y|_F
        if nine:
            s.load_nine(D4)
        s.frame()

    def load_nine(s, D4):
        def load(name, sites):
            X = s.load(name, sites)
            X.err = UP * (spin_distance(X) + (2 * fro(X.mats[0][0]) if sites == D4 + (DIMER,) else 0.0))
            return X

        for name in ('PA', 'PB') + WALLS_9:
            s.op[name] = s.load(name, D4)
        triplet, one = np.eye(4)[1:], np.eye(4)[:1]
        for i in range(8):
            X = load('G5.%d' % i, D4 + (DIMER,))
            inside = {M: np.logical_and.outer(*[space(X.sites, M).digits[4] > 0] * 2) for M in X.mats}
            s.op['T.%d' % i] = Op(X.sites, {M: m * inside[M] for M, m in X.mats.items()}, X.err)
            s.op['A.%d' % i] = Op(X.sites, {M: m * ~inside[M] for M, m in X.mats.items()}, X.err)
        s.op['T.8'] = attach(load('G5.8', D4 + (TRIPLET,)), triplet)
        X1, both = load('X.one', D4 + (TRIPLET,)), load('X.two', D4 + (TWO_TRIPLETS,))
        X2, Y = zero_op(both.sites), zero_op(both.sites)
        for M, m in both.mats.items():
            j = np.array(TWO_TRIPLETS.spins)[TWO_TRIPLETS.type[space(both.sites, M).digits[4]]]
            d = np.abs(np.subtract.outer(j, j))
            X2.mats[M], Y.mats[M] = m * (d == 0), m * (d == 1)
        X2.err = Y.err = UP * (both.err + sqrt(sum(fro(m - X2.mats[M] - Y.mats[M]) ** 2 for M, m in both.mats.items())))
        up, down_ = attach(X1, np.kron(triplet, one)), attach(X1, np.kron(one, triplet))
        s.op['X1'] = Op(up.sites, {M: m + down_.mats[M] for M, m in up.mats.items()}, 2 * up.err)
        pairs = [
            sum(cg(1, a, 1, M - a, S, M) * np.kron(triplet[a + 1], triplet[M - a + 1]) for a in (-1, 0, 1) if abs(M - a) < 2)
            for S in TWO_TRIPLETS.spins
            for M in range(-S, S + 1)
        ]
        s.op['X2'], s.op['Y'] = attach(X2, np.array(pairs)), attach(Y, np.array(pairs))
        s.tensors = {(1, 1): tensors(X1, 0), **{(S, 2): tensors(X2, i) for i, S in enumerate(TWO_TRIPLETS.spins)}}

    def value(s, scalar, w=Fr(1)):
        return float(s.exact[scalar] * w)  # correctly rounded

    def dense(s, m, n):
        q = np.round(4 * m) / 4
        require(np.abs(q - m).max() < 1e-12, 'exact matrix elements')
        sites = (DIMER,) * n  # products of multiples of 1/2 and 1/sqrt 2
        return Op(sites, {M: q[np.ix_(space(sites, M).states, space(sites, M).states)] for M in spins_of(sites)})

    def load(s, name, sites):
        U_ = coupled_basis(sites)
        X = zero_op(sites)
        flat = s.raw[name].astype(float) * s.unit
        o = 0
        for J in range(sum(max(x.spins) for x in sites) + 1):
            if (J, J) not in U_:
                continue
            n = len(U_[J, J])
            i = np.tril_indices(n)
            p = np.zeros((n, n))
            p[i] = flat[o : o + len(i[0])]
            p.T[i] = p[i]
            o += len(i[0])
            for M in range(-J, J + 1):
                X.mats[M] += U_[J, M].T @ (p @ U_[J, M])
        require(o == len(flat), 'size of ' + name)
        X.mats = {M: (m + m.T) / 2 for M, m in X.mats.items()}
        return symmetrize(name, X, sites) if name in SYMMETRY else X

    def load_pair(s, name):
        """Operator on two plaquettes: PP on retained states, PQ[c] on one of them while the other is outside with spin class c (0, 1, >= 2), QQ."""
        one = (PLAQUETTE,)
        PP = s.load(name, one * 2)
        PQ = []
        if name == 'M9':
            return s.load_m9(PP, one)
        for c in range(3):
            X = s.load(name + '.PQ' + str(c), one)
            if name == 'MV':  # follows from the symmetry pair(1, 3) of MV
                T = [transform(X, [(0, plaquette_turn(k))]) for k in range(4)]
                X = Op(one, {M: sum(t.mats[M] for t in T) / 4 for M in X.mats})
                X.err = (
                    max(Op(one, {M: transform(X, [(0, plaquette_turn(k))]).mats[M] - X.mats[M] for M in X.mats}).fro() for k in range(4))
                    + 2 * U * X.fro()
                )
            X.err = UP * (X.err + spin_distance(X))
            PQ.append(X)
        q = s.raw[name + '.QQ'] * s.unit
        QQ = np.array([[q[0], q[1], q[2]], [q[1], q[3], q[4]], [q[2], q[4], q[5]]])
        QP = PQ if name == 'MV' else [transform(X, [(0, plaquette_turn(2))]) for X in PQ]  # from the symmetry that exchanges the plaquettes
        return PP, PQ, QP, QQ

    def load_m9(s, PP, one):
        """As load_pair; the mean over CUBE, which exchanges PQ with QP and QQ with its transpose, is subtracted."""
        PQ, QP = ([s.load(f'M9.{kind}{c}', one) for c in range(3)] for kind in ('PQ', 'QP'))

        def mean(X, Y):
            Z = [transform(x, [(0, plaquette_turn(k))]) for x in (X, Y) for k in range(4)]
            return Op(one, {M: sum(z.mats[M] for z in Z) / 8 for M in X.mats})

        for X, Y in zip(PQ, QP):
            m = mean(X, Y)
            for Z in (X, Y):
                Z.mats = {M: z - m.mats[M] for M, z in Z.mats.items()}
            left = mean(X, Y).fro() + 12 * U * (X.fro() + Y.fro())
            for Z in (X, Y):
                Z.err = UP * (left + spin_distance(Z))
        q = s.raw['M9.QQ'] * s.unit
        return PP, PQ, QP, np.array([[0, q[0], q[1]], [-q[0], 0, q[2]], [-q[1], -q[2], 0]])

    def frame(s):
        """Isometry V from the 23 states into four dimers, projectors on total spin 0, 1, >= 2, and the bounds on their errors."""
        four = (DIMER,) * 4
        U_ = coupled_basis(four)
        V = np.zeros((23, 256))
        for J, first, n in ((0, 0, 6), (1, 6, 4), (2, 18, 1)):
            c = s.raw['V%d' % J].astype(float) * s.unit
            for M in range(-J, J + 1):
                V[np.ix_(first + (2 * J + 1) * np.arange(n) + M + J, space(four, M).states)] = c.reshape(n, -1) @ U_[J, M]
        require(V[0, 0] == 1 and not V[0, 1:].any() and not V[1:, 0].any(), 'state 0 of the plaquette is the product of singlets')
        Sp = np.zeros((256, 256))
        S23 = np.zeros((23, 23))
        for M in range(-4, 4):
            Sp[np.ix_(space(four, M + 1).states, space(four, M).states)] = raising(four, M).toarray()
        for M in range(-2, 2):
            S23[np.ix_(space((PLAQUETTE,), M + 1).states, space((PLAQUETTE,), M).states)] = raising((PLAQUETTE,), M).toarray()
        spin = 0.5 * sqrt(fro(V @ Sp - S23 @ V) ** 2 + fro(V @ Sp.T - S23.T @ V) ** 2)  # X -> S X - X S has gap 2 as above
        c = np.arange(256)
        y, sign = 0, 1.0
        for k, (src, f) in enumerate(ROT):
            d = c // 4 ** (3 - src) % 4
            y = y + d * 4 ** (3 - k)
            sign = sign * np.where((d == 0) & (f == 1), -1, 1)
        lab, s23 = plaquette_turn(1)
        R = np.zeros((23, 23))
        R[np.arange(23), lab] = s23  # |a> of the turned frame = sum_b |b> R[b, a]
        turn = 2 * fro(V[:, y] * sign - R.T @ V)
        d = UP * (spin + turn + gam(8) * 200)
        e = fro(V @ V.T - np.eye(23)) + gam(72) * 23
        s.V, s.eV = V, UP * (d + e + 2 * d * (1 + e) + d * d)
        # projectors on total spin: residual of the Casimir operator (gap at least 2) and of orthonormality for the complete basis
        rows = {J: np.concatenate([np.eye(256)[space(four, M).states].T @ U_[J, M].T for M in range(-J, J + 1)], 1).T for J in range(5)}
        full = np.concatenate([rows[J] for J in range(5)])
        require(full.shape == (256, 256), 'complete basis')
        mz = space_sz(four)
        cas = Sp.T @ Sp + np.diag(mz * (mz + 1.0))
        r = UP * (sum(fro(rows[J] @ cas - J * (J + 1) * rows[J]) for J in range(5)) / 2 + gam(30) * 16 * 60)
        o = fro(full @ full.T - np.eye(256)) + gam(72) * 115
        beta = UP * (o + r + r * r)
        require(o + r * r < 0.5, 'spin projectors')
        P = [rows[0].T @ rows[0], rows[1].T @ rows[1], sum(rows[J].T @ rows[J] for J in (2, 3, 4))]
        s.spin_projector = [Op(four, {M: p[np.ix_(space(four, M).states, space(four, M).states)] for M in range(-4, 5)}) for p in P]
        s.eP = UP * (3 * (2 * beta + beta * beta) + gam(72) * 115)


def space_sz(sites):
    tot = np.zeros(1, int)
    for x in sites:
        tot = np.add.outer(tot, x.m).ravel()
    return tot


def tables(sp, pos, X):
    """For every block of X on the sites pos: indices (local state, state of the other sites) into sp."""
    loc = space(X.sites, 0)
    lc = sum(sp.digits[p] * loc.stride[k] for k, p in enumerate(pos)) + np.zeros(sp.dim, int)
    rest = sp.states - sum(sp.digits[p] * sp.stride[p] for p in pos)
    lm = space_sz(X.sites)[lc]
    for M, m in X.mats.items():
        k = np.flatnonzero(lm == M)
        if not len(k):
            continue
        _, e = np.unique(rest[k], return_inverse=True)
        ne = e.max() + 1
        tab = np.full((len(m), ne), -1)
        tab[space(X.sites, M).index[lc[k]], e] = k
        require(len(k) == tab.size and tab.min() >= 0, 'incomplete table')
        yield m, tab


def add_embedded(X, w, Y, pos):
    """X += w * (Y on the sites pos of X)."""
    for M, m in X.mats.items():
        for y, tab in tables(space(X.sites, M), pos, Y):
            m[tab[:, None, :], tab[None, :, :]] += w * y[:, :, None]


def attach(X, E):
    """X on four dimers and one more site, with the states i of that site written as the orthonormal vectors E[i] of one or two dimers."""
    k, n = E.shape
    full = np.einsum('aibj,ip,jq->apbq', full_matrix(X).reshape(256, k, 256, k), E, E, optimize=True).reshape(256 * n, 256 * n)
    Y = restrict((DIMER,) * (5 if n == 4 else 6), full)
    Y.err = UP * (X.err + 3 * gam(40) * X.fro())  # the absolute values of E have norm at most sqrt 3
    return Y


def tensors(X, part):
    """X = sum_k sum_q (-1)^q A^k_q t^k_-q on four dimers and the multiplet part of the last site, of spin s, with
    t^k_q |s, m> = cg(s, m, k, q, s, m + q) |s, m + q>. Returns the operators A^k_0 for k = 0 .. 2 s."""
    site = X.sites[4]
    s, first = site.spins[part], site.first[part]
    full = full_matrix(X).reshape(256, site.d, 256, site.d)
    out = []
    for k in range(2 * s + 1):
        a = sum(cg(s, m, k, 0, s, m) * full[:, first + s + m, :, first + s + m] for m in range(-s, s + 1))
        A = restrict(X.sites[:4], a * (2 * k + 1) / (2 * s + 1))
        A.err = UP * sqrt(2.0) * (X.err + gam(12) * X.fro())  # sum_m cg^2 = (2 s + 1) / (2 k + 1), and (2 k + 1) / (2 s + 1) < 2
        out.append(A)
    return out


class Terms:
    """Sum of local operators, merged onto host sets of sites. bound >= the norm of the sum of |X|; err = distance to the exact sum."""

    def __init__(s, sites, hosts):
        s.sites, s.hosts, s.X, s.err, s.size, s.count = sites, hosts, [None] * len(hosts), 0.0, 0.0, [0] * len(hosts)

    def add(s, w, Y, pos):
        i = next(i for i, h in enumerate(s.hosts) if set(pos) <= set(h))
        if s.X[i] is None:
            s.X[i] = zero_op(tuple(s.sites[p] for p in s.hosts[i]))
        add_embedded(s.X[i], w, Y, [s.hosts[i].index(p) for p in pos])
        s.err += abs(w) * Y.err
        s.size += abs(w) * Y.norm()
        s.count[i] += 1

    def close(s):
        k = [i for i, x in enumerate(s.X) if x is not None]
        s.hosts, s.X = [s.hosts[i] for i in k], [s.X[i] for i in k]
        s.err = UP * (s.err + gam(max(s.count, default=0) + 4) * s.size)
        s.bound = UP * sum(x.norm() for x in s.X)
        s.tab = {}
        return s

    def chain(s):
        return max([m.shape[0] for x in s.X for m in x.mats.values()], default=0) + len(s.X) + 2

    def apply(s, sp, B):
        if sp.M not in s.tab:
            s.tab = {sp.M: [(m, t) for x, h in zip(s.X, s.hosts) for m, t in tables(sp, h, x)]}
        Y = np.zeros_like(B)
        for m, t in s.tab[sp.M]:
            i = t.ravel()
            Y[i] += (m @ B[i].reshape(len(t), -1)).reshape(len(i), -1)
        return Y


# ==================================================================== symmetry-adapted bases
class Basis:
    """Columns grouped into blocks with disjoint rows; blocks of equal shape are stored together as (rows, coefficients, first column)."""

    def __init__(s, sp, blocks):
        s.sp, s.batches, s.n = sp, [], 0
        shape = defaultdict(list)
        for r, c, key in blocks:
            shape[c.shape].append((r, c, key))
        s.block = {}
        for (nr, nc), v in sorted(shape.items()):
            for i, (r, c, key) in enumerate(v):
                s.block[key] = (r, c, s.n + i * nc)
            s.batches.append((np.array([r for r, _, _ in v]), np.array([c for _, c, _ in v]), s.n))
            s.n += nc * len(v)
        r, c, v = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        for rows, coef, first in s.batches:
            k, nr, nc = coef.shape
            col = first + np.arange(k * nc).reshape(k, nc)
            r.append(np.repeat(rows, nc, 1).ravel())
            c.append(np.repeat(col[:, None, :], nr, 1).ravel())
            v.append(coef.ravel())
        s.rows = np.concatenate(r)
        s.mat = sparse.csc_matrix((np.concatenate(v), (s.rows, np.concatenate(c))), (sp.dim, s.n))
        s.longest = max((b[1].shape[1] for b in s.batches), default=0)
        s.widest = max((b[1].shape[2] for b in s.batches), default=0)

    def left(s, Y, out):
        for rows, coef, first in s.batches:
            k, nr, nc = coef.shape
            out[first : first + k * nc] = np.matmul(coef.transpose(0, 2, 1), Y[rows.ravel()].reshape(k, nr, -1)).reshape(k * nc, -1)


def group_action(sites, gens, sp):
    """Signed permutation of the product states for every product of the generators, with the exponents."""
    act = [(np.arange(sp.dim), np.ones(sp.dim), ())]
    for to, maps in gens:
        y, s = 0, 1.0
        for p, x in enumerate(sites):
            d = sp.digits[p]
            y = y + maps[p][0][d] * sp.stride[to[p]]
            s = s * maps[p][1][d]
        y = sp.index[y] if sp.dim else np.zeros(0, int)
        s = s * np.ones(sp.dim)
        require((y[y] == np.arange(sp.dim)).all() and (s * s[y] == 1).all(), 'reflection')
        act = [(i, v, e + (0,)) for i, v, e in act] + [(y[i], v * s[i], e + (1,)) for i, v, e in act]
    return act


def character(chi, e):
    return int(np.prod([c for c, k in zip(chi, e) if k])) if e else 1


def exact_dimensions(sites, gens, S, chis):
    tr = [[int(round(v[i == np.arange(len(i))].sum())) for i, v, _ in group_action(sites, gens, space(sites, M))] for M in (S, S + 1)]
    out = {}
    ex = [e for _, _, e in group_action(sites, gens, space(sites, S))]
    for chi in chis:
        t = sum(character(chi, e) * (a - b) for e, a, b in zip(ex, *tr))
        require(t % len(ex) == 0, 'trace')
        out[chi] = t // len(ex)
    return out


def sector_bases(sites, S, gens, only=None):
    """Highest-weight vectors of spin S for all sign patterns chi; returns {chi: (Basis, beta)} after the a posteriori check."""
    sp = space(sites, S)
    act = group_action(sites, gens, sp)
    chis = [only] if only else list(product((1, -1), repeat=len(gens)))
    blocks = {c: [] for c in chis}
    seen = set()
    first = [x.first for x in sites]
    tmap = []
    for _, _, e in act:

        def image(t, e=e):
            for g, k in zip(gens, e):
                if k:
                    t = tuple(sites[g[0][p]].type[g[1][p][0][first[p][t[p]]]] for p in sorted(range(len(t)), key=lambda p: g[0][p]))
            return tuple(int(a) for a in t)

        tmap.append(image)
    for t in product(*[range(len(x.spins)) for x in sites]):
        if t in seen:
            continue
        images = [f(t) for f in tmap] if gens else [t]
        seen.update(images)
        js = [x.spins[a] for x, a in zip(sites, t)]
        pos = [i for i, j in enumerate(js) if j]
        if sum(js) < S:
            continue
        conf, comp = couple(tuple(js[i] for i in pos), True)
        if (S, S) not in comp:
            continue
        hw = comp[S, S]
        code = (
            sum(int(first[i][t[i]]) * int(sp.stride[i]) for i in range(len(t)))
            + conf[S] @ sp.stride[pos]
            + sum(js[i] * int(sp.stride[i]) for i in pos)
        )
        idx = sp.index[code]
        stab = [k for k, i in enumerate(images) if i == t]
        reps = [images.index(i) for i in dict.fromkeys(images)]
        if len(stab) > 1:
            order = np.argsort(idx)
            R = []
            for k in stab:
                to, sign, _ = act[k]
                q = order[np.searchsorted(idx, to[idx], sorter=order)]
                m = np.zeros_like(hw)
                m[:, q] = hw * sign[idx]
                R.append(hw @ m.T)
        for chi in chis:
            C = hw
            if len(stab) > 1:
                w, E = np.linalg.eigh(sum(character(chi, act[k][2]) * r for k, r in zip(stab, R)) / len(stab))
                C = E[:, w > 0.5].T @ hw
            if len(C):
                blocks[chi].append(
                    (
                        np.concatenate([act[k][0][idx] for k in reps]),
                        np.concatenate([character(chi, act[k][2]) * act[k][1][idx] * C for k in reps], 1).T / sqrt(len(reps)),
                        t,
                    )
                )
    dims = exact_dimensions(sites, gens, S, chis)
    out = {}
    up = raising(sites, S)
    smax = sum(x.up.max() for x in sites)
    for chi in chis:
        B = Basis(sp, blocks[chi])
        require(B.n == dims[chi], 'dimension of a sector')
        if not B.n:
            continue
        used = np.bincount(np.concatenate([b[0].ravel() for b in B.batches]), minlength=sp.dim)
        require(used.max() <= 1, 'overlapping blocks')
        size = sqrt(2.0 * B.n)
        gram = UP * (
            sqrt(sum(fro(np.matmul(c.transpose(0, 2, 1), c) - np.eye(c.shape[2])) ** 2 for _, c, _ in B.batches))
            + gam(B.longest + 1) * sqrt(2.0 * B.widest) * size
        )
        require(gram < 0.5, 'basis')
        out_of = (fro(up @ B.mat) + gam(len(sites) + 2) * smax * size) / sqrt(2.0 * (S + 1))
        for i, c in enumerate(chi):
            to, sign, _ = act[2**i]
            m = sparse.csc_matrix((B.mat.data * sign[B.mat.indices], to[B.mat.indices], B.mat.indptr), B.mat.shape)
            out_of += 0.5 * fro(m - c * B.mat) + U * size
        out_of *= UP
        beta = UP * (gram + out_of + out_of**2)
        require(beta < 1e-6, 'basis')
        out[chi] = (B, beta)
    return out


def project(B, terms, extra=None):
    """A = B^T H B for the sum of local terms, with a bound on |A - B^T H B|_F when only the lower triangle of A is used."""
    sp, n = B.sp, B.n
    A = np.zeros((n, n), order='F')
    step = max(32, min(512, 12_000_000 // sp.dim))
    y2 = 0.0
    for c in range(0, n, step):
        X = B.mat[:, c : c + step].toarray()
        Y = terms.apply(sp, X)
        if extra:
            Y += extra(X)
        y2 += float(np.sum(Y * Y))
        out = np.empty((n, X.shape[1]))
        B.left(Y, out)
        A[:, c : c + step] = out
    err = 1.01 * sqrt(n) * gam(terms.chain()) * terms.bound * 1.01 + gam(B.longest + 1) * sqrt(1.01 * B.widest) * sqrt(y2) * UP
    return A, UP * sqrt(2.0) * err


def project_plus(B, low, terms):
    """F = -B^T S^+ V^z low, with a bound on its rounding error in the Frobenius norm; V^z = terms, and low has spin S - 1."""
    F, up, y2 = np.zeros((B.n, low.n)), raising(B.sp.sites, low.sp.M), 0.0
    for c in range(0, low.n, 256):
        Y = up @ terms.apply(low.sp, low.mat[:, c : c + 256].toarray())
        y2 += float(np.sum(Y * Y))
        out = np.empty((B.n, Y.shape[1]))
        B.left(Y, out)
        F[:, c : c + 256] = -out
    k = len(B.sp.sites)
    err = 1.01 * sqrt(low.n) * (gam(terms.chain()) + gam(k + 2)) * k * sqrt(2.0) * terms.bound * 1.01
    return F, UP * (err + gam(B.longest + 1) * sqrt(1.01 * B.widest) * sqrt(y2) * UP)


def project_raised(bases, S, terms, reach):
    """{S1: (F, bound on the distance to the exact matrix)} for S1 = S .. S + reach, with F = <S1, S| X |S, S>, X = terms and
    |S1, S> = (S^-)^(S1 - S) |S1, S1> / norm."""
    low, beta = bases[S]
    sites = low.sp.sites
    F = {S1: np.zeros((bases[S1][0].n, low.n)) for S1 in range(S, S + reach + 1) if S1 in bases}
    y2 = dict.fromkeys(F, 0.0)
    for c in range(0, low.n, 256):
        Y = terms.apply(low.sp, low.mat[:, c : c + 256].toarray())
        for S1 in range(S, max(F) + 1):
            if S1 > S:
                Y = raising(sites, S1 - 1) @ Y
            if S1 in F:
                out = np.empty((bases[S1][0].n, Y.shape[1]))
                bases[S1][0].left(Y, out)
                F[S1][:, c : c + 256] = out
                y2[S1] += float(np.sum(Y * Y))
    result = {}
    for S1, f in F.items():
        b, beta1 = bases[S1]
        norm, k = sqrt(prod(S1 * (S1 + 1) - M * (M + 1) for M in range(S, S1))), S1 - S
        grow = UP * (len(sites) * sqrt(2.0)) ** k / norm  # >= |(S^+)^k| / norm, also for the absolute values
        build = 1.01 * sqrt(low.n) * (gam(terms.chain()) + k * gam(len(sites) + 2) + 4 * U) * grow * terms.bound * 1.01
        build += gam(b.longest + 4) * sqrt(1.01 * b.widest) * sqrt(y2[S1]) / norm
        result[S1] = f / norm, UP * (sqrt(2.0) * build + grow * ((beta + beta1 + beta * beta1) * terms.bound + terms.err))
    return result


# ==================================================================== positivity of one block
def lower_bound(A, shift, panel=1024, inner=512):
    """Lower bound on the smallest eigenvalue of the symmetric matrix in the lower triangle of A (overwritten)."""
    n = len(A)
    diag = A.diagonal().copy() - shift
    for j in range(0, n, panel):
        e = min(n, j + panel)
        D = A[j:e, j:e]
        D[:] = np.tril(D) + np.tril(D, -1).T
        if e < n:
            A[j:e, e:] = A[e:, j:e].T
    A[np.arange(n), np.arange(n)] = diag
    a2 = fro(A)
    L, info = dpotrf(A, lower=1, clean=0, overwrite_a=1)
    if info:
        return -np.inf, 0.0, 0.0
    res = l2 = 0.0
    for j in range(0, n, panel):
        e = min(n, j + panel)
        LJ = L[j:e, :e].copy()
        own = np.triu(LJ[:, j:], 1)
        LJ[:, j:] = np.tril(LJ[:, j:])
        l2 += float(np.sum(LJ * LJ))
        for i in range(j, n, panel):
            f = min(n, i + panel)
            LI = LJ if i == j else L[i:f, :e]
            R = own.T + np.diag(diag[j:e]) if i == j else L[j:e, i:f].T.copy()
            for p in range(0, e, inner):
                R -= LI[:, p : min(e, p + inner)] @ LJ[:, p : min(e, p + inner)].T
            if i == j:
                R = np.tril(R)
                res += 2 * float(np.sum(R * R)) - float(np.sum(np.diagonal(R) ** 2))
            else:
                res += 2 * float(np.sum(R * R))
    res = UP * sqrt(res)
    rnd = gam(inner + n // inner + 4) * (a2 + l2 + abs(shift) * sqrt(n)) + TINY
    return shift - UP * (res + rnd), res, rnd


class Report:
    def __init__(s, P):
        s.P, s.t0, s.low, s.total, s.count, s.worst, s.largest, s.rows = (
            P,
            time.time(),
            {},
            defaultdict(int),
            defaultdict(int),
            defaultdict(float),
            defaultdict(int),
            [],
        )

    def block(s, cluster, name, copies, A, build, operator, basis):
        """Requires A minus all errors to be positive; the block stands for copies * len(A) states of the cluster."""
        n = len(A)
        shift = s.P.shift[cluster]
        low, res, rnd = lower_bound(A, shift)
        err = UP * (build + operator + basis)
        low -= err
        if n >= 1500 or not low > 0:
            print(
                f'  [{time.time() - s.t0:5.0f} s] {cluster} {name}: dimension {n}, lowest eigenvalue >= {down(low, 5)}; errors: factorization {res + rnd:.1e}, assembly {build:.1e}, operator {operator:.1e}, basis {basis:.1e}',
                flush=True,
            )
        require(low > 0, f'{cluster} {name} is not proved positive')
        s.low[cluster] = min(low, s.low.get(cluster, np.inf))
        s.total[cluster] += copies * n
        s.rows.append((cluster, name, n, low, res + rnd, build, operator, basis))
        s.count[cluster] += 1
        s.largest[cluster] = max(s.largest[cluster], n)
        s.worst[cluster] = max(s.worst[cluster], res + rnd + err)


def add_vacuum(A, B, S):
    """Adds |Phi_c><Phi_c| to the block that contains Phi_c."""
    if S == 0 and (0,) * len(B.sp.sites) in B.block:
        r, c, k = B.block[(0,) * len(B.sp.sites)]
        require(c.shape[1] == 1 and c.shape[0] == 1 and abs(c[0, 0]) == 1 and B.sp.states[r[0]] == 0, 'vacuum')
        A[k, k] += 1.0


# ==================================================================== clusters
def full_matrix(X):
    out = np.zeros((prod(x.d for x in X.sites),) * 2)
    for M, m in X.mats.items():
        i = space(X.sites, M).states
        out[np.ix_(i, i)] = m
    return out


def restrict(sites, a):
    return Op(sites, {M: a[np.ix_(space(sites, M).states, space(sites, M).states)] for M in spins_of(sites)})


class PairOperator:
    """Sum of c * M over operators M on two complete plaquettes (eight dimers).
    With Q_k = Pi_k - V^T d_k V (Pi_k projects on spin class k, d_k on the retained states of that class) the sum over
    V^T PQ_k V x Q_k, Q_k x V^T QP_k V and QQ_jk Q_j x Q_k becomes (V x V)^T PP' (V x V) + sum_k K_k x Pi_k + Pi_k x K'_k."""

    def __init__(s, P, terms):
        two, four, cls = (PLAQUETTE,) * 2, (DIMER,) * 4, np.minimum(np.array(PLAQUETTE.spins), 2)[PLAQUETTE.type]
        V, Pi = P.V, P.spin_projector
        PP, A, B, QQ = zero_op(two), np.zeros((3, 23, 23)), np.zeros((3, 23, 23)), np.zeros((3, 3))
        size = err = 0.0
        for c, op in terms:
            pp, pq, qp, qq = P.pairs[op]
            QQ += c * qq
            err += abs(c) * (pp.err + sum(x.err for x in pq + qp))
            size += abs(c) * (pp.norm() + sum(x.norm() for x in pq + qp) + float(np.abs(qq).sum()))
            for M in PP.mats:
                PP.mats[M] += c * pp.mats[M]
            for k in range(3):
                A[k] += c * full_matrix(pq[k])
                B[k] += c * full_matrix(qp[k])
        for M, m in PP.mats.items():
            a, b = space(two, M).digits
            same_a, same_b = np.equal.outer(a, a), np.equal.outer(b, b)
            for k in range(3):
                m -= A[k][np.ix_(a, a)] * (same_b & (cls[b] == k)) + B[k][np.ix_(b, b)] * (same_a & (cls[a] == k))
            m[np.arange(len(a)), np.arange(len(a))] += QQ[cls[a], cls[b]]

        def one(X, Q, k):
            y = V.T @ (X[k] - np.diag(Q[cls, k])) @ V
            z = restrict(four, (y + y.T) / 2)
            return Op(four, {M: m + sum(0.5 * Q[j, k] * Pi[j].mats[M] for j in range(3)) for M, m in z.mats.items()})

        s.K, s.Pi, s.PP = [[one(A, QQ, k) for k in range(3)], [one(B, QQ.T, k) for k in range(3)]], Pi, PP
        s.W = sparse.kron(sparse.csr_matrix(V), sparse.csr_matrix(V), format='csr')
        vv = UP * float(np.abs(V).sum(0).max() * np.abs(V).sum(1).max())  # |V| has norm at most sqrt(vv)
        s.normK, s.normP, s.vv = UP * sum(s.K[i][k].norm() * Pi[k].norm() for i in range(2) for k in range(3)), PP.norm(), vv
        s.err = UP * (err + 20 * (P.eV + P.eP) * size + 4 * gam(60) * (1 + vv) * size)

    def prepare(s, sp):
        two, nine = (PLAQUETTE,) * 2, len(sp.sites) == 9
        s.PV = []  # (rows, (V x V) on them, PP') for every state of the ninth dimer
        for d in range(DIMER.d if nine else 1):
            M = sp.M - (DIMER.m[d] if nine else 0)
            i = np.flatnonzero(sp.digits[8] == d) if nine else np.arange(sp.dim)
            if M in s.PP.mats and len(i):
                s.PV.append((i, s.W[space(two, M).states][:, sp.states[i] // (DIMER.d if nine else 1)], s.PP.mats[M]))
        a, b = (0, 1, 2, 3), (4, 5, 6, 7)
        s.tab = [(list(tables(sp, p, s.K[i][k])), list(tables(sp, q, s.Pi[k]))) for i, p, q in ((0, a, b), (1, b, a)) for k in range(3)]
        s.chain = max(
            [gam(int(np.diff(w.indptr).max()) + 2) + gam(int(np.diff(w.tocsc().indptr).max()) + 2) + gam(len(m) + 8) for _, w, m in s.PV],
            default=0.0,
        )
        s.rounding = UP * 1.01 * (s.chain * s.vv**2 * s.normP + gam(160) * s.normK)  # relative to |X|_F

    def apply(s, X):
        def act(tab, X):
            Y = np.empty_like(X)
            for m, t in tab:
                i = t.ravel()
                Y[i] = (m @ X[i].reshape(len(t), -1)).reshape(len(i), -1)
            return Y

        Y = sum(act(k, act(p, X)) for k, p in s.tab)
        for i, w, m in s.PV:
            Y[i] += w.T @ (m @ (w @ X[i]))
        return Y


def run_L2(name, P, rep):
    n = 9 if name == 'C9' else 8
    sites, terms = (DIMER,) * n, cluster_terms(name, P.model)
    T = Terms(
        sites,
        (
            [(1, 2, 4, 5, 6, 7), (0, 1, 2, 3, 4, 7)]
            if name == 'L2_H'
            else [(0, 1, 2, 3, 4, 8)] * (n == 9)
            + [(0, 1, 2, 3, d) for d in (4, 5, 6, 7)]
            + [(4, 5, 6, 7, d) for d in (0, 1, 2, 3)]
            + [tuple(d for d, _ in F) for F in WALLS]
        ),
    )
    for w, scalar, op, F in terms:
        if op not in P.pairs:
            T.add(P.value(scalar, w), transform(P.op[op], [(i, dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
        else:
            require(F == unit(8) and scalar == '1', 'pair frame')
    T.close()
    E = PairOperator(P, [(float(w), op) for w, _, op, _ in terms if op in P.pairs])
    size = T.bound + E.normK + 1.01 * E.normP + 1
    gens = dimer_generators(name, P.model, n)
    for S in range(n + 1):
        E.prepare(space(sites, S))
        for chi, (B, beta) in sector_bases(sites, S, gens).items():
            A, build = project(B, T, E.apply)
            add_vacuum(A, B, S)
            text = f'S={S}' + (f' {chi}' if gens else '')
            rep.block(name, text, 2 * S + 1, A, build + UP * sqrt(2.0 * B.n) * E.rounding + 2 * U, T.err + E.err, (2 * beta + beta**2) * size)


@lru_cache(None)
def plain_bases(n, S):
    return sector_bases((PLAQUETTE,) * n, S, [])[()]


def run_L3(name, P, rep):
    """Every plaquette is retained (one of the 23 states) or outside with spin class 0, 1, >= 2; no operator changes this label."""
    edges = []
    states = [len(coupled_basis((DIMER,) * 4)[J, J]) * (2 * J + 1) for J in range(5)]
    outside = [states[0] - 6, states[1] - 12, sum(states[2:]) - 5]
    for w, scalar, op, F in cluster_terms(name, P.model):
        (u, k), (v, l) = plaquette_slots(F)
        pp, pq, qp, qq = P.pairs[op]
        require(scalar == '1', 'scalar')
        a, b = plaquette_turn(k), plaquette_turn(l)
        edges.append(
            (
                u,
                v,
                float(w),
                transform(pp, [(0, a), (1, b)]),
                [transform(x, [(0, a)]) for x in pq],
                [transform(x, [(0, b)]) for x in qp],
                qq,
            )
        )
    gens = [([q for q, _ in plaquette_slots(g)], [plaquette_turn(-k) for _, k in plaquette_slots(g)]) for g in reflections(name, P.model)]
    for label in sorted(product((None, 0, 1, 2), repeat=4), key=lambda t: -sum(x is None for x in t)):
        act = [q for q in range(4) if label[q] is None]
        n = len(act)
        sites = (PLAQUETTE,) * n
        const = csize = 0.0
        copies = 1
        for x in label:
            copies *= 1 if x is None else outside[x]
        T = Terms(sites, [(act.index(u), act.index(v)) for u, v, *_ in edges if u in act and v in act] + [(i,) for i in range(n)])
        for u, v, w, pp, pq, qp, qq in edges:
            if u in act and v in act:
                T.add(w, pp, (act.index(u), act.index(v)))
            elif u in act:
                T.add(w, pq[label[v]], (act.index(u),))
            elif v in act:
                T.add(w, qp[label[u]], (act.index(v),))
            else:
                const += w * qq[label[u], label[v]]
                csize += abs(w * qq[label[u], label[v]])
        T.close()
        text = ''.join('.' if x is None else str(x) for x in label)
        if n == 0:
            rep.block(name, text, copies, np.array([[const]], order='F'), gam(8) * csize, 0.0, 0.0)
            continue
        for S in range(2 * n + 1):
            for chi, (B, beta) in (sector_bases(sites, S, gens) if n == 4 else {(): plain_bases(n, S)}).items():
                A, build = project(B, T)
                add_vacuum(A, B, S if n == 4 else -1)
                A[np.arange(B.n), np.arange(B.n)] += const
                rep.block(
                    name,
                    f'{text} S={S} {chi}',
                    copies * (2 * S + 1),
                    A,
                    build + sqrt(2.0 * B.n) * gam(8) * (T.bound + 1 + csize),
                    T.err,
                    (2 * beta + beta**2) * (T.bound + 1 + csize),
                )


def tensor_recoupling(J, S1, S, Se, k):
    """<(S1 Se) J| sum_q (-1)^q A^k_q t^k_-q |(S Se) J> / <S1, S| A^k_0 |S, S> for a tensor operator A^k and t^k as in tensors, and the
    same with the absolute values of the terms. By Wigner and Eckart <S1, m'| A^k_q |S, m> is proportional to cg(S, m, k, q, S1, m')."""
    x = [
        (-1) ** (q % 2)
        * cg(S1, m + q, Se, J - m - q, J, J)
        * cg(S, m, k, q, S1, m + q)
        * cg(Se, J - m, k, -q, Se, J - m - q)
        * cg(S, m, Se, J - m, J, J)
        / cg(S, S, k, 0, S1, S)
        for m in range(-S, S + 1)
        for q in range(-k, k + 1)
    ]
    return sum(x), sum(map(abs, x))


def recoupling(J, S, Se):
    """<(S Se) J| V.S_e |(S-1 Se) J> / <S,S| V^+ |S-1,S-1> for a vector operator V."""
    return sqrt((J + S + Se + 1) * (J + S - Se) * (J - S + Se + 1) * (S + Se - J) / (8.0 * S * (2 * S - 1)))


def dimer_generators(name, model, n):
    for g in reflections(name, model):
        require(g[n:] == tuple((d, 0) for d in range(n, len(g))) and {d for d, _ in g[:n]} == set(range(n)), 'the outer dimers are fixed')
    return [([d for d, _ in g[:n]], [dimer_flip(f) for _, f in g[:n]]) for g in reflections(name, model)]


def check_recoupling():
    """Compares with the sum over Clebsch-Gordan coefficients for a vector operator with <S' m'|V_q|S m> = cg(S, m, 1, q, S', m')."""

    def element(S1, S, Se, J):
        return sum(
            (-1) ** (q % 2)
            * cg(S1, m + q, Se, J - m - q, J, J)
            * cg(S, m, 1, q, S1, m + q)
            * sqrt(Se * (Se + 1))
            * cg(Se, J - m, 1, -q, Se, J - m - q)
            * cg(S, m, Se, J - m, J, J)
            for m in range(-S, S + 1)
            for q in (-1, 0, 1)
        )

    for S in range(1, 10):
        for Se in (1, 2):
            for J in range(abs(S - Se), S + Se + 1):
                K = (J * (J + 1) - S * (S + 1) - Se * (Se + 1)) / (2.0 * S)
                require(abs(element(S, S, Se, J) - K * cg(S, S, 1, 0, S, S)) < 1e-12, 'recoupling, equal spins')
                require(abs(sqrt(Se * (Se + 1)) * tensor_recoupling(J, S, S, Se, 1)[0] - K) < 1e-12, 'recoupling of a tensor of rank 1')
                if abs(S - 1 - Se) <= J <= S - 1 + Se:
                    require(  # V^+ = -sqrt 2 V_1
                        abs(element(S, S - 1, Se, J) + recoupling(J, S, Se) * sqrt(2.0) * cg(S - 1, S - 1, 1, 1, S, S)) < 1e-12,
                        'recoupling, different spins',
                    )


def run_L1(name, P, rep):
    """Nine dimers in a layer; the dimers above and below enter through their number n of triplets and their total spin Se."""
    check_recoupling()
    sites, three = (DIMER,) * 9, P.model != '2D'
    T0, T1 = Terms(sites, [tuple(d for d, _ in F) for F in RECTANGLES]), Terms(sites, [tuple(d for d, _ in F) for F in SQUARES])
    TV = Terms(sites, T1.hosts)  # z component of the sum of the vector operators A of WVT
    TX = {}  # sums of the tensor operators of X1, X2 for every spin and number of triplets of the outer dimers
    field = [[Fr(0)] * 9, [Fr(0)] * 9]
    chem = [Fr(0), Fr(0)]
    seen = [[], []]
    for w, scalar, op, F in cluster_terms(name, P.model):
        outer = [d for d, _ in F if d > 8]
        if not outer:
            T0.add(P.value(scalar, w), transform(P.op[op], [(i, dimer_flip(f)) for i, (_, f) in enumerate(F)]), [d for d, _ in F])
            continue
        if op in ('X1', 'X2'):
            require(F[4:] == ((9, 0), (10, 0)) and scalar == '1', 'outer dimers')
            for key, X in P.tensors.items():
                if key[1] == int(op[1]):
                    t = TX.setdefault(key, [Terms(sites, T1.hosts) for _ in X])
                    for a, x in zip(t, X):
                        a.add(float(w), transform(x, [(i, dimer_flip(f)) for i, (_, f) in enumerate(F[:4])]), [d for d, _ in F[:4]])
            continue
        e = outer[0] - 9
        require(F[-1][0] == outer[0] and len(outer) == 1, 'outer dimer')
        seen[e].append((w, scalar, op, F[:-1]))
        if op in ('WV', 'WVT'):
            require(scalar == '1', 'scalar')
            if e == 0:
                T, X = (T1, P.op['WV4']) if op == 'WV' else (TV, P.op['WVTz'])
                T.add(float(w), transform(X, [(i, dimer_flip(f)) for i, (_, f) in enumerate(F[:-1])]), [d for d, _ in F[:-1]])
        elif op == 'PT':
            chem[e] += w * P.exact[scalar]
        else:
            require(op == 'TT', 'outer operator')
            field[e][F[0][0]] += w * P.exact[scalar]
    require(
        sorted(seen[0]) == sorted(seen[1]) and field[0] == field[1] and chem[0] == chem[1],
        'the dimers above and below enter in the same way',
    )
    T0.close()
    T1.close()
    TV.close()
    TX = {key: [a.close() for a in t] for key, t in TX.items()}
    c = tuple(float(x) for x in field[0])
    mu = float(chem[0])
    v = UP * sqrt(2.0) * sum(map(abs, c))
    up = UP * 9 * sqrt(2.0)  # >= |S^+|
    vt = v + up * TV.bound
    gens = dimer_generators(name, P.model, 9)
    outer_sectors = {(0, 0): 1, (1, 1): 2, (0, 2): 1, (1, 2): 1, (2, 2): 1} if three else {(0, 0): 1}
    for chi in product((1, -1), repeat=len(gens)):
        B, H = {}, {}
        for S in range(10):
            got = sector_bases(sites, S, gens, chi)
            if chi not in got:
                continue
            b, beta = B[S] = got[chi]
            bb = 2 * beta + beta**2
            A0, e0 = project(b, T0)
            h = dict(A0=A0, e0=e0, b0=bb * (T0.bound + 1))
            H[S] = h
            if not three:
                continue
            h['A1'], h['e1'] = project(b, T1)
            h['b1'] = bb * T1.bound
            sp = b.sp
            vz = sum(c[d] * sites[d].m[sp.digits[d]] for d in range(9))
            g = []
            for key, (r, C, first) in b.block.items():
                g.append((first, C.T @ (vz[r, None] * C)))
            h['G'] = g
            h['eG'] = UP * v * (sqrt(2.0 * b.widest * b.n) * gam(b.longest + 16) * 1.01 + bb)
            h['GT'], e = project(b, TV)
            h['eG'] += UP * (e + bb * TV.bound + TV.err)
            if S - 1 in B:
                low, beta1 = B[S - 1]
                Vp = raising(sites, S - 1, c)
                h['F'] = []
                for key, (r, C, first) in b.block.items():
                    if key in low.block:
                        r1, C1, first1 = low.block[key]
                        h['F'].append((first, first1, C.T @ (Vp[r][:, r1] @ C1)))
                h['eF'] = UP * v * (sqrt(1.01 * b.widest * low.n) * gam(b.longest + 32) * 1.01 + (beta + beta1 + beta * beta1))
                h['FT'], e = project_plus(b, low, TV)
                h['eF'] += UP * (e + up * ((beta + beta1 + beta * beta1) * TV.bound + TV.err))
        print(f'  [{time.time() - rep.t0:6.0f} s] {name} {chi}: matrices of the nine dimers ready', flush=True)
        for (Se, n), copies in outer_sectors.items():
            X, tensor = None, TX.get((Se, n), [])
            X = [{S: project_raised(B, S, a, k) for S in B} for k, a in enumerate(tensor)]
            for J in range(10 + Se):
                Ss = [S for S in B if abs(S - Se) <= J <= S + Se]
                off = dict(zip(Ss, np.cumsum([0] + [B[S][0].n for S in Ss])))
                dim = sum(B[S][0].n for S in Ss)
                if not dim:
                    continue
                A = np.zeros((dim, dim), order='F')
                diag = side = basis = size = 0.0
                for S in Ss:
                    h, m, o = H[S], B[S][0].n, off[S]
                    K = (J * (J + 1) - S * (S + 1) - Se * (Se + 1)) / (2.0 * S) if S and Se else 0.0
                    D = A[o : o + m, o : o + m]
                    D += h['A0']
                    e, bas = h['e0'], h['b0']
                    if n == 0:
                        add_vacuum(D, B[S][0], S)
                    if n:
                        D += n * h['A1']
                        D[np.arange(m), np.arange(m)] += n * mu
                        e += n * h['e1']
                        bas += n * h['b1']
                    if K:
                        for first, x in h['G']:
                            k = first + len(x)
                            D[first:k, first:k] += K * x
                        D += K * h['GT']
                        e += abs(K) * h['eG']
                    if Se and S - 1 in off:
                        K2 = recoupling(J, S, Se)
                        q = off[S - 1]
                        side = max(side, K2 * h['eF'])
                        size = max(size, 2 * K2 * vt)
                        for i, j, x in h['F']:
                            A[o + i : o + i + x.shape[0], q + j : q + j + x.shape[1]] = K2 * x
                        A[o : o + m, q : q + B[S - 1][0].n] += K2 * h['FT']
                    size = max(size, abs(K) * vt)
                    diag, basis = max(diag, e), max(basis, bas)
                size = T0.bound + 1 + n * (T1.bound + abs(mu)) + 3 * size
                errX = np.zeros((10, 10))  # bounds for the norms of the blocks of the error, then for its norm
                for k, a in enumerate(tensor):
                    for S, S1 in ((S, S1) for S in Ss for S1 in Ss if abs(S - k) <= S1 <= S + k and S1 >= S):
                        x, x_abs = tensor_recoupling(J, S1, S, Se, k)
                        f, e = X[k][S][S1]
                        A[off[S1] : off[S1] + len(f), off[S] : off[S] + f.shape[1]] += x * f
                        errX[S1, S] += abs(x) * e + gam(70) * x_abs * fro(f)
                        size += 2 * abs(x) * a.bound
                errX = UP * float(np.maximum(errX, errX.T).sum(1).max())
                rep.block(
                    name,
                    f'Se={Se} n={n} J={J} {chi}',
                    copies * (2 * J + 1),
                    A,
                    diag + 2 * side + errX + gam(12 + len(tensor)) * sqrt(2.0 * dim) * size,
                    T0.err + n * T1.err,
                    basis,
                )


def verify(name, P, rep):
    check_reflections(name, P.model)
    dimers = {'L1': 11 if P.model != '2D' else 9, 'L2': 8, 'C9': 9, 'L3': 16}[name[:2]]
    {'L1': run_L1, 'L2': run_L2, 'C9': run_L2, 'L3': run_L3}[name[:2]](name, P, rep)
    require(rep.total[name] == 4**dimers, f'{name}: the dimensions add up to {rep.total[name]}, not 4^{dimers}')
    print(
        f'{name}: H_c >= {down(rep.low[name], 5)} (1 - |Phi><Phi|); {rep.count[name]} blocks, largest {rep.largest[name]}, dimensions with multiplicity add up to 4^{dimers}, largest total error {rep.worst[name]:.1e}  [{time.time() - rep.t0:.0f} s]',
        flush=True,
    )


# ====================================================================
def check_arithmetic():
    one = np.array([1.0])
    require((one + U)[0] == 1 and (one + 3 * U)[0] == 1 + 4 * U and (one - U / 2)[0] == 1 and (one - U)[0] < 1, 'rounding to nearest')
    rng = np.random.default_rng(1)
    n = 1500
    A, X = rng.standard_normal((2, n, n))
    d = 2.0 ** -rng.integers(0, 40, n)  # fails for Strassen-like products
    C = A @ X
    require(
        (np.abs((d[:, None] * A) @ (X * d) - d[:, None] * C * d) <= 2 * gam(n) * (d[:, None] * (np.abs(A) @ np.abs(X)) * d)).all(),
        'matrix products do not obey the componentwise error bound',
    )


def main():
    # Accelerate raises floating-point flags in matrix products with finite, correct results; a NaN fails every require below.
    np.seterr(divide='ignore', over='ignore', invalid='ignore')
    folder = os.path.dirname(os.path.abspath(__file__))
    check_arithmetic()
    P = Parameters(folder)
    names = CLUSTERS[P.model]
    only = sys.argv[1:] or names
    rep = Report(P)
    print(
        f"{P.model[:2]} model, g = {P.exact['g']} = {float(P.exact['g']):.6f}"
        + (f", h = {P.exact['h']} = {float(P.exact['h']):.6f}" if P.model != '2D' else ''),
        flush=True,
    )
    box = check_lattice_sum(P.model)
    print(
        'the weighted cluster operators add up to H, in rational arithmetic, on every periodic box with even sides of at least',
        tuple(box),
        flush=True,
    )
    print(
        f'distance of the operators to their exact symmetry class: at most {max(x.err for x in P.op.values()):.1e}; plaquette states {P.eV:.1e}; spin projectors {P.eP:.1e}',
        flush=True,
    )
    for name in only:
        verify(name, P, rep)
    if set(only) != set(names):
        print('INCOMPLETE: only the clusters', *only)
        return 1
    gap = sum(float(WEIGHT[c] * ORIENTATIONS[c]) * rep.low[c] for c in names) * (1 - 1e-9)
    print(
        f"PROVED for g = {P.exact['g']}" + (f" and h = {P.exact['h']}" if P.model != '2D' else '') + ' (larger couplings are not covered): '
        f'the product of dimer singlets is the unique ground state, with a gap of at least {down(gap, 3)}, for all these boxes  [{time.time() - rep.t0:.0f} s]'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
