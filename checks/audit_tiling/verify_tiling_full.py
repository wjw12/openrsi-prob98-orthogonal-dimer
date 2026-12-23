#!/usr/bin/env python3
"""Exact check that the weighted sum of the seven cluster operators of phase49_3d_victory.cpp equals H(g, h).
Usage: verify_tiling_full.py [symbolic] [boxes] [numeric [theta.bin]]   (default: symbolic boxes numeric)"""
import sys
from collections import defaultdict
from fractions import Fraction as Fr
from itertools import product
from clusters import *

ZH = (0, 0, 1)
D4_R90, D4_MX, V_PZ = (1,3,0,2), (1,0,3,2), (2,3,0,1)                  # lines 969-971

def generators(op):
    """Symmetries under which the projections in the C++ code leave each operator invariant."""
    R = lambda k: (lambda P: tuple(rot(F, k) for F in P))
    perm = lambda p, k: (lambda P: tuple(rot(P[i], k) for i in p))
    one = lambda n: [lambda P, j=j: tuple(rot(F, 2) if i == j else F for i, F in enumerate(P)) for j in range(n)]
    if op in ('WP', 'WC', 'O4', 'O4R'): return [lambda F: rot(F, 1)]                       # project_c4_sym / _traceless
    if op == 'WB': return [lambda F: rot(F, 2)]                                            # project_c2_sym
    if op in ('O6', 'W6'): return [lambda F: tuple((F[(2,1,0,5,4,3)[d]][0], F[(2,1,0,5,4,3)[d]][1] ^ (d & 1)) for d in range(6))]
    if op in ('MH2D', 'MH3D'): return [lambda P: (rot(P[1], 2), rot(P[0], 2))]             # project_horiz
    if op == 'MV': return [lambda P: (P[1], P[0]), lambda P: (rot(P[0], 1), rot(P[1], 3))] # project_vert
    if op in ('U2D', 'UH3D'): return [lambda P: (P[1], P[0])] + one(2)                     # project_2body; R180 = 1 on the subspace
    if op == 'UV3D': return [lambda P: (P[1], P[0]), R(1)] + one(2)                        # project_2body(c4_sym)
    if op in ('W42D', 'W4H3D'): return [perm(D4_R90, 1), perm(D4_MX, 0)] + one(4)          # project_w4_horiz
    if op == 'W4V3D': return [perm(D4_MX, 0), perm(V_PZ, 1)] + one(4)                      # project_w4_vert
    return []                                                                              # WV: none

def apply_variant(op, var, P):
    """X conjugated as in the C++ code equals X placed on rotated frames: X on r90(F) is R90^T X R90 on F."""
    if op in ('O4', 'O4R', 'WP', 'WB', 'WC'): return rot(P, var)
    if op == 'WV': return (rot(P[0], var), P[1])
    k = {'RtMR': 1, 'RMRt': 3, 'sgn': 1}.get(var, 0)
    return tuple(rot(F, k) for F in P) if k else P

def orbit(op, P):
    seen, todo, gens = {P}, [P], generators(op)
    while todo:
        x = todo.pop()
        for g in gens:
            y = g(x)
            if y not in seen: seen.add(y); todo.append(y)
    return seen

def first_site(P):
    while not (len(P) == 3 and isinstance(P[0], int)): P = P[0]
    return P

def translate(P, t):
    if isinstance(P, int): return P
    if len(P) == 3 and all(isinstance(c, int) for c in P): return add(P, t)
    return tuple(translate(x, t) for x in P)

def wrap(P, L):
    if isinstance(P, int): return P
    if len(P) == 3 and all(isinstance(c, int) for c in P): return tuple(c % l for c, l in zip(P, L))
    return tuple(wrap(x, L) for x in P)

def normal(P, L):
    """On the infinite lattice: representative modulo translations by even vectors. On a box: modulo the box."""
    if L: return wrap(P, L)
    s = first_site(P)
    return translate(P, mul(-1, s) if parity(s) == 0 else sub((1,0,0), s))

class Ledger:
    def __init__(self, L=None):
        self.L, self.c, self.use, self.cache = L, defaultdict(Fr), defaultdict(lambda: defaultdict(Fr)), {}
    def spin_pair(self, sym, a, b, w):
        self.c[('SS*' + sym, min(normal((a, b), self.L), normal((b, a), self.L)))] += w
    def add(self, cl, w, sym, op, var, P):
        name = {'PT': 'PT*' + sym, 'TT': 'TT*' + sym, 'HTRI': 'HTRI*g'}.get(op, op)
        self.use[name][cl] += w
        if op == 'PT': self.c[(name, normal((P,), self.L))] += w
        elif op == 'TT':
            for a, b in product((0, 1), repeat=2): self.spin_pair(sym, (P[0], a), (P[1], b), w)
        elif op == 'HTRI':
            bit = lambda k: (P[k // 2][0], (k & 1) ^ P[k // 2][1])
            for a, b in HTRI: self.spin_pair('g', bit(a), bit(b), w * Fr(1, 8))
        else:
            Q = apply_variant(op, var, P)
            key = Q if self.L is None else wrap(Q, self.L)
            if key not in self.cache:
                self.cache[key, op] = min(normal(x, self.L) for x in orbit(op, Q))
            rep = self.cache[key, op]
            if op in ('O4', 'O4R'):                                      # sum over the 4 rotations vanishes
                r = next(r for r in range(4) if normal(rot(Q, r), self.L) == rep)
                self.c[(op, rep, r)] += w
            else: self.c[(op, rep)] += w

def subtract_H(led, anchors):
    """H = sum P_T(i) + g sum S_{i,a}.T_j over in-plane neighbours + h sum T_i.T_k over vertical neighbours."""
    for p in anchors:
        led.c[('PT*1', normal((p,), led.L))] -= 1
        for e, o in (((1,0,0), 0), ((0,1,0), 1)):
            q = add(p, e)
            (tip, spin, other) = (p, 1, q) if parity(p) == o else (q, 0, p)   # dimer whose axis is along e points at the other
            for b in (0, 1): led.spin_pair('g', (tip, spin), (other, b), Fr(-1))
        for a, b in product((0, 1), repeat=2): led.spin_pair('h', (p, a), (add(p, ZH), b), Fr(-1))

def residual(led):
    bad = {}
    tl = defaultdict(lambda: [Fr(0)] * 4)
    for k, v in led.c.items():
        if k[0] in ('O4', 'O4R'): tl[k[:2]][k[2]] += v
        elif v: bad[k] = v
    bad.update({k: v for k, v in tl.items() if len(set(v)) > 1})
    return bad

def build(anchors, L=None, clusters=WEIGHT, **kw):
    led = Ledger(L)
    for cl in clusters:
        terms = local_terms(cl)
        for p in anchors:
            for s in range(ORIENT[cl]):
                loc = placement(cl, p, s, **kw)
                for w, sym, op, var, supp in terms:
                    led.add(cl, WEIGHT[cl] * w, sym, op, var, place(supp, op, loc))
    subtract_H(led, anchors)
    return led

def footprint(cl, p, s):
    loc = placement(cl, p, s)
    return [d[0] for d in loc] if cl in ('L1', 'L2H', 'L2V') else [d[0] for F in loc for d in F]

def symbolic():
    print('== Exact rational bookkeeping on the infinite lattice (anchors modulo even translations) ==')
    anchors = [(0,0,0), (1,0,0)]
    led = build(anchors)
    bad = residual(led)
    print(f"{'operator':12s} {'weighted coefficient per site and cluster':80s} residual")
    for name in sorted(led.use):
        fam = 'SS*' + name.split('*')[1] if name[:2] in ('TT', 'HT') else name
        print(f"{name:12s} {', '.join(f'{c}:{v/2}' for c, v in led.use[name].items()):80s}", sum(k[0] == fam for k in bad))
    print('nonzero classes:', len(bad)); assert not bad
    print('footprint extents (x, y, z), all sites distinct:')
    for cl in WEIGHT:
        ext = [0, 0, 0]
        for p in anchors:
            for s in range(ORIENT[cl]):
                f = footprint(cl, p, s); assert len(set(f)) == len(f)
                ext = [max(e, max(q[i] for q in f) - min(q[i] for q in f) + 1) for i, e in enumerate(ext)]
        print(f'  {cl}: {tuple(ext)}')
    print('negative controls (each must be nonzero):')
    import clusters as C
    orig = C.local_terms
    def swapped(cl, op, a, b):
        return [(w, y, o, b if o == op and v == a else v, s) for w, y, o, v, s in orig(cl)]
    for cl, op, a, b in (('L33D','MH3D','RtMR','RMRt'), ('L32D','MH2D','RMRt','RtMR'), ('L43D','W4H3D','sgn','id'), ('L43D','W4V3D','sgn','id'), ('L43D','UH3D','sgn','id'), ('L42D','U2D','sgn','id'), ('L2H','O4R',2,0)):
        globals()['local_terms'] = lambda c, cl=cl: swapped(c, op, a, b) if c == cl else orig(c)
        print(f"  {cl} {op} {a}->{b}: {len(residual(build(anchors)))}")
    globals()['local_terms'] = orig

def boxes():
    print('== Same bookkeeping on explicit periodic boxes ==')
    for L in ((6,6,4), (8,6,4), (6,8,4), (6,6,6), (8,8,4), (4,6,4)):
        led = build(list(product(*map(range, L))), L)
        inj = all(len(set(wrap(tuple(footprint(cl, p, s)), L))) == len(footprint(cl, p, s))
                  for cl in WEIGHT for p in ((0,0,0), (1,0,0)) for s in range(ORIENT[cl]))
        print(f'  {L}: nonzero classes {len(residual(led))}, all footprints injective: {inj}')

if __name__ == '__main__':
    args = sys.argv[1:] or ['symbolic', 'boxes', 'numeric']
    if 'symbolic' in args: symbolic()
    if 'boxes' in args: boxes()
    if 'numeric' in args:
        import numeric
        numeric.run(next((a for a in args if a.endswith('.bin')), None))
