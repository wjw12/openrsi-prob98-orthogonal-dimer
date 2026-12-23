"""The two new operators in the notation of certify/certificate/check.py.
WVT: vector part sum_a A1^a x T_e^a of the operator on a plaquette and the dimer e above or below its first slot; frames as WV.
WS:  operator on a side wall of the cube L2_V, slots (0, 1, above 1, above 0). It is even under the rotation R of the wall by
     180 degrees that maps the cube to itself, and odd under the reflection M in the plane of the wall, which maps the cube
     to the cube on the other side of the wall and exchanges the spins of the two dimers perpendicular to the wall."""
import os, sys
from collections import defaultdict
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../certify/certificate'))
sys.dont_write_bytecode = True
import check as C

R, M = ((2, 1), (3, 0), (0, 1), (1, 0)), C.flip(4, 1, 3)
SIGNED = {'WS': [(R, 1), (M, -1)]}
WALL = ((0, 0), (1, 0), (7, 0), (4, 0))
CUBE_TURN = C.pair(1, 3, False)
C.SYMMETRY['WVT'] = [C.flip(5, 4)]
C.SYMMETRY['WS'] = [R, M]
old_terms = C.cluster_terms


def walls():
    F, out = WALL, []
    for _ in range(4):
        out.append(F)
        F = C.put(F, CUBE_TURN)
    return out


def new_terms(name):
    T = []
    if name == 'L1':
        T += [(Fr(1), '1', 'WVT', F + ((e, 0),)) for F in C.SQUARES for e in (9, 10)]
    if name == 'L2_V':
        for F, partner in ((C.unit(4), (4, 7, 6, 5)), (C.unit(4, 4), (0, 3, 2, 1))):
            T += [(Fr(-1), '1', 'WVT', C.rot(F, r) + ((partner[r], 0),)) for r in range(4)]
        T += [(Fr(1), '1', 'WS', F) for F in walls()]
    return T


def signed_orbit(op, F):
    gens = SIGNED.get(op) or [(g, 1) for g in C.SYMMETRY[op]]
    seen, todo = {F: 1}, [F]
    while todo:
        x = todo.pop()
        for g, s in gens:
            y = C.move(x, g)
            C.require(seen.get(y, s * seen[x]) == s * seen[x], 'the operator vanishes by symmetry')
            if y not in seen:
                seen[y] = s * seen[x]
                todo.append(y)
    return seen


class Ledger(C.Ledger):
    def add(self, w, scalar, op, F):
        if op not in SIGNED:
            return super().add(w, scalar, op, F)
        orb = defaultdict(set)
        for x, s in signed_orbit(op, F).items():
            orb[self.normal(x)].add(s)
        low = min(orb)
        C.require(len(orb[low]) == 1, 'the operator vanishes in the lattice sum')
        self.c[scalar, op, low] += w * min(orb[low])


def install(terms=new_terms):
    C.Ledger = Ledger
    C.cluster_terms = lambda name, model: old_terms(name, model) + terms(name)
