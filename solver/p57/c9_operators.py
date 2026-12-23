"""Cluster C9 and its operators in the notation of certify/certificate/check.py.
C9 is the cube of L2_V (dimers 0-3 below, 4, 7, 6, 5 above them) and dimer 8 below dimer 0, with weight 1/8 in the eight positions that the
symmetries of the cube give. It takes over all terms of L2_V, which is dropped.
G5.i  operator on five dimers: a plaquette and the dimer above or below its slot 0; i = 0..7 are the positions in the cube, 8 is (plaquette 0-3, dimer 8).
      Split into T.i (nonzero only if the fifth dimer is a triplet, even under exchange of its spins) and A.i (the rest, only i < 8).
PA, PB, W.j  operators on the two plaquettes and the four side walls.   M9: operator on the two plaquettes (23 states of each, as MV).
X     operator on a plaquette and the dimers above and below its slot 0. X1: one of the two dimers is a triplet; X20, X21, X22: both, with combined spin 0, 1, 2.
Y     the same six dimers, both a triplet; connects combined spin 1 with 0 and 2, hence odd under the exchange of the two dimers. Only in C9.
G5, PA, PB, W and M9 occur only in C9: the mean over the equivalent positions is subtracted."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../p55'))
import new_operators as N
from new_operators import C, Fr, walls, R, M

A, B = C.unit(4), C.unit(4, 4)
TURN, SWAP = C.pair(1, 3, False), C.pair(0, 0, True)


def cube_group():
    seen, todo = {C.unit(8)}, [C.unit(8)]
    while todo:
        x = todo.pop()
        for g in (TURN, SWAP):
            y = C.put(x, g)
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return sorted(seen)


CUBE = cube_group()
FIVE = [C.rot(A, r) + C.rot(B, -r)[:1] for r in range(4)] + [C.rot(B, r) + C.rot(A, -r)[:1] for r in range(4)] + [A + ((8, 0),)]
X_OPS = ('X1', 'X20', 'X21', 'X22')
EXCHANGE = ((0, 0), (1, 0), (2, 0), (3, 0), (5, 0), (4, 0))
C.CLUSTERS['3D'] = ('C9', 'L2_H', 'L3_3D', 'L3_2D', 'L1')
C.WEIGHT['C9'], C.ORIENTATIONS['C9'] = Fr(1, 8), 8
for i in range(9):
    C.SYMMETRY['T.%d' % i] = [C.flip(5, 4)]
    C.SYMMETRY['A.%d' % i] = []
for name in ('PA', 'PB', 'M9', 'W.0', 'W.1', 'W.2', 'W.3'):
    C.SYMMETRY[name] = []
for name in X_OPS:
    C.SYMMETRY[name] = [EXCHANGE, C.flip(6, 4), C.flip(6, 5)]
C.SYMMETRY['Y'] = C.SYMMETRY['X1']
N.SIGNED['Y'] = [(EXCHANGE, -1), (C.flip(6, 4), 1), (C.flip(6, 5), 1)]
_placement, _reflections = C.placement, C.reflections


def placement(name, p, s):
    if name != 'C9':
        return _placement(name, p, s)
    F = C.put(CUBE[s], _placement('L2_V', p, 0))
    below = C.add(C.times(2, F[0][0]), C.times(-1, F[4][0]))
    return F + ((below, 0),)


C.placement = placement
C.reflections = lambda name, model: [C.flip(9, 8)] if name == 'C9' else _reflections(name, model)


def direct_terms(name):
    """New terms as they stand in the solver; the parameters already satisfy the conditions that make the sums over positions vanish."""
    if name == 'L1':
        return [(Fr(1), '1', op, F + ((9, 0), (10, 0))) for F in C.SQUARES for op in X_OPS]
    if name != 'C9':
        return []
    T = [(Fr(1), '1', 'G5.%d' % i, F) for i, F in enumerate(FIVE)] + [(Fr(1), '1', 'PA', A), (Fr(1), '1', 'PB', B), (Fr(1), '1', 'M9', A + B)]
    T += [(Fr(1), '1', 'W.%d' % j, F) for j, F in enumerate(walls())]
    return T + [(Fr(-4), '1', op, A + ((4, 0), (8, 0))) for op in X_OPS] + [(Fr(4), '1', 'Y', A + ((4, 0), (8, 0)))]


def formal_terms(name):
    """The same with unrestricted operators and the mean over the positions subtracted explicitly."""
    if name != 'C9':
        return direct_terms(name)
    T = [t for t in direct_terms(name) if t[2] in X_OPS + ('Y',)]
    for i in range(8):
        T += [(Fr(1), '1', 'A.%d' % i, FIVE[i])] + [(Fr(-1, 8), '1', 'A.%d' % i, F) for F in FIVE[:8]]
    for i in range(9):
        T += [(Fr(1), '1', 'T.%d' % i, FIVE[i])] + [(Fr(-1, 9), '1', 'T.%d' % i, F) for F in FIVE]
    for op, F in (('PA', A), ('PB', B)):
        T += [(Fr(1), '1', op, F)] + [(Fr(-1, 8), '1', op, C.rot(G, r)) for G in (A, B) for r in range(4)]
    for j, F in enumerate(walls()):
        T += [(Fr(1), '1', 'W.%d' % j, F)] + [(Fr(-1, 16), '1', 'W.%d' % j, H) for G in walls() for H in (G, C.move(G, R), C.move(G, M), C.move(C.move(G, R), M))]
    return T + [(Fr(1), '1', 'M9', A + B)] + [(Fr(-1, 8), '1', 'M9', g) for g in CUBE]


def terms_with(new):
    def terms(name, model='3D'):
        old = 'L2_V' if name == 'C9' else name
        return N.old_terms(old, '3D') + N.new_terms(old) + new(name)
    return terms


def install(new=formal_terms):
    C.Ledger = N.Ledger
    C.cluster_terms = terms_with(new)
