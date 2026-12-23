"""Attacks on the tables and the lattice sum: every changed definition must be rejected (own list)."""
import sys, copy
sys.dont_write_bytecode = True
sys.path.insert(0, 'run')
import check as K
from fractions import Fraction as Fr
def attempt(label, change, undo, what=lambda: K.check_lattice_sum('3D')):
    change()
    try: r = 'ACCEPTED ' + str(what())
    except SystemExit as e: r = str(e)
    except Exception as e: r = type(e).__name__ + ' ' + str(e)
    undo(); print(f'{label}: {r}', flush=True)
none = lambda: None
attempt('unchanged', none, none)
S0, O0, W0, C0 = dict(K.SYMMETRY), dict(K.ODD), K.WALLS, K.cluster_terms
def reset(): K.SYMMETRY.clear(); K.SYMMETRY.update(S0); K.ODD.clear(); K.ODD.update(O0); K.WALLS = W0; K.cluster_terms = C0
attempt('WS even under the reflection', lambda: K.ODD.clear(), reset)
attempt('WS without its rotation symmetry', lambda: K.SYMMETRY.update(WS=[S0['WS'][1]]), reset)
attempt('WS without its reflection', lambda: (K.SYMMETRY.update(WS=[S0['WS'][0]]), K.ODD.clear()), reset)
attempt('WS: contradictory signs (product of the generators declared even)', lambda: K.SYMMETRY.update(WS=S0['WS'] + [tuple(((2, 1), (3, 1), (0, 1), (1, 1)))]), reset)
attempt('WS odd under the rotation instead', lambda: K.ODD.update(WS=S0['WS'][0]), reset)
for i in range(4):
    def ch(i=i): K.WALLS = tuple(tuple((d, f ^ (k in (1, 3))) for k, (d, f) in enumerate(F)) if j == i else F for j, F in enumerate(W0))
    attempt(f'wall {i} reflected', ch, reset)
def ch(): K.WALLS = tuple(tuple((d, f ^ (k in (0, 2))) for k, (d, f) in enumerate(F)) for F in W0)
attempt('all walls with the in-plane dimers reversed', ch, reset)
def allref(): K.WALLS = tuple(tuple((d, f ^ (k in (1, 3))) for k, (d, f) in enumerate(F)) for F in W0)
attempt('all walls reflected (only a sign of WS, must be accepted)', allref, reset)
def ch(): K.WALLS = W0[:3]
attempt('one wall missing', ch, reset)
def ch(): K.cluster_terms = lambda n, m: [t for t in C0(n, m) if not (n == 'L1' and t[2] == 'WVT' and t[3][-1][0] == 10)]
attempt('WVT below missing in L1', ch, reset)
def ch(): K.cluster_terms = lambda n, m: [(-w if (n == 'L1' and o == 'WVT') else w, s, o, F) for w, s, o, F in C0(n, m)]
attempt('WVT sign in L1', ch, reset)
def ch(): K.cluster_terms = lambda n, m: [(w, s, o, F if not (n == 'L2_V' and o == 'WVT') else F[:4] + ((F[4][0], 1),)) for w, s, o, F in C0(n, m)]
attempt('WVT outer dimer reversed in L2_V (a symmetry, must be accepted)', ch, reset)
def ch(): K.cluster_terms = lambda n, m: [(w, s, o, F if not (n == 'L2_V' and o == 'WVT') else K.move(F, ((0, 1), (1, 0), (2, 1), (3, 0), (4, 0)))) for w, s, o, F in C0(n, m)]
attempt('WVT frame of the mirror image in L2_V', ch, reset)
for n in K.CLUSTERS['3D']:
    old = K.WEIGHT[n]
    attempt(f'weight of {n} changed', lambda: K.WEIGHT.update({n: old * 2}), lambda: K.WEIGHT.update({n: old}))
    allc = K.CLUSTERS['3D']
    attempt(f'{n} missing', lambda: K.CLUSTERS.update({'3D': tuple(x for x in allc if x != n)}), lambda: K.CLUSTERS.update({'3D': allc}))
print('--- reflections')
for n in K.CLUSTERS['3D']: attempt(f'{n} reflections', none, none, lambda: K.check_reflections(n, '3D'))
R0 = K.reflections
def bad(n, m):
    g = R0(n, m); return [g[0], tuple((d, f ^ (i == 0)) for i, (d, f) in enumerate(g[1]))] if n == 'L1' else g
def setr(f): K.reflections = f
attempt('L1 reflection with a wrong flip on the central dimer', lambda: setr(bad), lambda: setr(R0), lambda: K.check_reflections('L1', '3D'))
