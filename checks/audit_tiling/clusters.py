"""Cluster operators transcribed from phase49_3d_victory.cpp (line numbers refer to that file),
plus their placement on the lattice.

A frame is a tuple of (site, flip): slot k of the C++ operator sits on dimer `site`, and flip=1 exchanges
the two spins of that dimer. Spin 0 / spin 1 are left / right (parity 0) or bottom / top (parity 1).
A term is (coef, symbol, operator, variant, support)."""
from fractions import Fraction as Fr

SRC_SLOT, SRC_FLIP = (1, 2, 3, 0), (0, 1, 0, 1)                      # line 74
SQS = [((0,0),(1,0),(2,0),(3,0)), ((0,1),(4,1),(5,1),(6,1)),          # lines 1210-1213
       ((0,1),(4,0),(7,1),(3,0)), ((0,0),(1,1),(8,0),(6,1))]
RECTS1 = [((4,0),(0,0),(1,0),(7,0),(3,0),(2,0)), ((1,1),(0,1),(4,1),(8,1),(6,1),(5,1)),   # 1246-1249
          ((8,1),(1,0),(2,1),(6,0),(0,1),(3,0)), ((7,0),(4,1),(5,0),(3,1),(0,0),(6,1))]
R2X4_A, R2X4_B = ((0,0),(1,0),(2,0),(3,0)), ((4,0),(5,0),(6,0),(7,0))  # 1216-1217
R2X4_MID = ((4,1),(1,0),(2,1),(7,0))                                   # 1218
RECTS2 = [((1,0),(4,0),(5,0),(2,0),(7,0),(6,0)), ((7,1),(2,1),(3,1),(4,1),(1,1),(0,1))]   # 1252-1253
CUBE_VERT = [(0,4),(1,7),(2,6),(3,5)]                                  # 1220
CUBE_ADJ = [(0,7),(1,4),(1,6),(2,7),(2,5),(3,6),(3,4),(0,5)]           # 1221
CUBE_DIAG = [(0,6),(2,4),(1,5),(3,7)]                                  # 1222
BOT_PARTNER_TOP, TOP_PARTNER_BOT = (4,7,6,5), (0,3,2,1)                # 1223-1224
HTRI = [(1,2),(1,3),(3,4),(3,5),(4,6),(4,7),(6,0),(6,1)]               # 1263-1266, each 0.125
L4_EU, L4_EV, L4_ET = (0,1,3,4,0,1,2), (1,2,4,5,3,4,5), (0,0,0,0,1,1,1)                   # 1152-1154
C8_EU = (0,2,4,5, 0,1,4,6, 0,1,2,3)                                    # 1159
C8_EV = (1,3,6,7, 2,3,5,7, 4,5,6,7)                                    # 1160
C8_ET = (0,0,0,0, 1,1,1,1, 2,2,2,2)                                    # 1161
C8_EW = (Fr(1,4), Fr(1,4), Fr(1,2))                                    # 1162
C8_FACE = [(0,1,2,3),(4,5,6,7),(0,1,4,5),(2,3,6,7),(0,2,4,6),(1,3,5,7)]                   # 1164-1168
C8_FTYPE = (0,1,2,2,3,3)                                               # 1169
CDIM = ['h0','ct1','ct2','ct1','ct1','ct2','ct1','ct2','ct2']          # 3432
WEIGHT = dict(L1=Fr(1), L2H=Fr(1,4), L2V=Fr(1), L32D=Fr(1,4), L42D=Fr(1,4), L33D=Fr(1,4), L43D=Fr(1,4))
SIZE = dict(L1=11, L2H=8, L2V=8, L32D=4, L42D=6, L33D=4, L43D=8)       # dimers, or plaquettes for L3/L4


def local_terms(cl):
    T = []
    if cl == 'L1':                                                     # 3413-3475; dimers 9, 10 = above, below
        for q in range(4):
            F = SQS[q]
            T += [(Fr(1,4), '1', 'PT', None, F[0][0]), (Fr(1), 'g', 'HTRI', None, F), (Fr(1), '1', 'O4', 0, F),
                  (-Fr(1,16), '1', 'WP', 0, F), (-Fr(1,8), '1', 'WB', 0, F), (-Fr(1,4), '1', 'WC', 0, F),
                  (Fr(1), '1', 'WV', 0, (F, 9)), (Fr(1), '1', 'WV', 0, (F, 10))]
        T += [(Fr(1), 'cv0', 'PT', None, 9), (Fr(1), 'cv0', 'PT', None, 10), (Fr(-2), 'cv0', 'PT', None, 0)]
        for d in range(9):
            for e in (9, 10):
                if CDIM[d] == 'h0':
                    T += [(Fr(1,2), 'h', 'TT', None, (d, e)), (-Fr(1,2), 'alpha*h', 'TT', None, (d, e))]
                else:
                    T += [(Fr(1), CDIM[d], 'TT', None, (d, e))]
        for r in range(4):
            T += [(Fr(1 if r < 2 else -1), '1', 'O6', None, RECTS1[r]), (-Fr(1,4), '1', 'W6', None, RECTS1[r])]
    if cl == 'L2H':                                                    # 3479-3506
        T += [(Fr(1,4), '1', 'WP', 0, R2X4_A), (Fr(1), '1', 'O4R', 0, R2X4_A),
              (Fr(1,4), '1', 'WP', 0, R2X4_B), (Fr(1), '1', 'O4R', 2, R2X4_B), (Fr(1), '1', 'WB', 0, R2X4_MID)]
        T += [(Fr(1), '1', 'W6', None, R) for R in RECTS2]
        T += [(Fr(-1), '1', op, 'M', (R2X4_A, R2X4_B)) for op in ('MH2D', 'MH3D', 'U2D', 'UH3D')]
    if cl == 'L2V':                                                    # 3381-3410
        for F, partner in ((R2X4_A, BOT_PARTNER_TOP), (R2X4_B, TOP_PARTNER_BOT)):
            T += [(Fr(1,2), '1', 'WC', 0, F)] + [(Fr(-1), '1', 'WV', r, (F, partner[r])) for r in range(4)]
        T += [(Fr(1,4), 'alpha*h', 'TT', None, p) for p in CUBE_VERT]
        T += [(Fr(-1), 'ct1', 'TT', None, p) for p in CUBE_ADJ] + [(Fr(-2), 'ct2', 'TT', None, p) for p in CUBE_DIAG]
        T += [(-Fr(1,2), '1', op, 'M', (R2X4_A, R2X4_B)) for op in ('MV', 'UV3D')]
    if cl == 'L32D':                                                   # 3509-3546, 3754-3756
        T += [(Fr(1,2), '1', 'MH2D', v, e) for v, e in (('id',(0,1)), ('id',(2,3)), ('RMRt',(0,2)), ('RMRt',(1,3)))]
        T += [(Fr(-1), '1', op, 'id', (0,1,2,3)) for op in ('W42D', 'W4H3D')]
    if cl == 'L33D':                                                   # 3547-3552, 3755-3757
        T += [(Fr(1,2), '1', 'MH3D', 'id', (0,1)), (Fr(1,2), '1', 'MH3D', 'RtMR', (2,3)),
              (Fr(1,2), '1', 'MV', 'id', (0,2)), (Fr(1,2), '1', 'MV', 'id', (1,3)), (Fr(-1), '1', 'W4V3D', 'id', (0,1,2,3))]
    if cl == 'L42D':                                                   # 3595-3619
        T += [(Fr(1,7), '1', 'U2D', 'sgn' if t else 'id', (u, v)) for u, v, t in zip(L4_EU, L4_EV, L4_ET)]
        T += [(Fr(1,4), '1', 'W42D', 'id', p) for p in ((0,1,3,4), (1,2,4,5))]
    if cl == 'L43D':                                                   # 3340-3347, 3665-3703
        op, var = ('UH3D','UH3D','UV3D'), ('id','sgn','id')
        T += [(C8_EW[t], '1', op[t], var[t], (u, v)) for u, v, t in zip(C8_EU, C8_EV, C8_ET)]
        T += [(Fr(1,2), '1', ('W4H3D','W4H3D','W4V3D','W4V3D')[t], ('id','sgn','id','sgn')[t], f)
              for f, t in zip(C8_FACE, C8_FTYPE)]
    return T


# ---------------- lattice ----------------
def parity(p): return (p[0] + p[1] + p[2]) & 1
def add(p, *vs): return tuple(p[i] + sum(v[i] for v in vs) for i in range(3))
def sub(p, q): return tuple(p[i] - q[i] for i in range(3))
def mul(k, v): return tuple(k * c for c in v)

def r90(F): return tuple((F[SRC_SLOT[d]][0], F[SRC_SLOT[d]][1] ^ SRC_FLIP[d]) for d in range(4))
def rot(F, r):
    for _ in range(r % 4): F = r90(F)
    return F

def frame(p):
    """Frame of the plaquette with lower-left corner p: counter-clockwise if p is even, its x<->y mirror image if odd."""
    a, b = ((1,0,0), (0,1,0)) if parity(p) == 0 else ((0,1,0), (1,0,0))
    return tuple((s, 0) for s in (p, add(p, a), add(p, a, b), add(p, b)))

def axis(F): return sub(F[1][0], F[0][0])          # direction slot 0 -> slot 1
def shift(F, v): return tuple((add(s, v), f) for s, f in F)

L1_OFF = [(0,0),(1,0),(1,1),(0,1),(-1,0),(-1,-1),(0,-1),(-1,1),(1,-1)]

def placement(cl, p, s, l32d_down=True):
    """Local index -> (site, flip) for dimer clusters, or -> frame for plaquette clusters."""
    if cl == 'L1':
        o = parity(p)
        return [(add(p, (dy, dx, 0) if o else (dx, dy, 0)), 0) for dx, dy in L1_OFF] + [(add(p, (0,0,1)), 0), (add(p, (0,0,-1)), 0)]
    F = rot(frame(p), s)
    a = mul(2, axis(F))
    if cl == 'L2H':
        return list(F) + list(shift(F, a))
    top = rot(frame(add(p, (0,0,1))), -s)
    if cl == 'L2V':
        return list(F) + list(top)
    b = mul(2, axis(r90(F)))
    if cl == 'L32D':
        b = mul(-1, b) if l32d_down else b
        return [F, shift(F, a), shift(F, b), shift(F, add(a, b))]
    if cl == 'L42D':
        return [shift(F, add(mul(i, a), mul(j, b))) for j in range(2) for i in range(3)]
    if cl == 'L33D':
        return [F, shift(F, a), top, shift(top, a)]
    if cl == 'L43D':
        return [shift(G, add(mul(i, a), mul(j, b))) for G in (F, top) for j in range(2) for i in range(2)]

ORIENT = dict(L1=1, L2H=2, L2V=1, L32D=1, L42D=2, L33D=2, L43D=1)

def place(support, op, loc):
    """Map the local support of a term to the lattice."""
    pf = lambda F: tuple((loc[d][0], loc[d][1] ^ f) for d, f in F)
    if op == 'PT': return loc[support][0]
    if op == 'TT': return (loc[support[0]][0], loc[support[1]][0])
    if op == 'WV': return (pf(support[0]), loc[support[1]][0])
    if op in ('MH2D','MH3D','MV','U2D','UH3D','UV3D','W42D','W4H3D','W4V3D'):
        return tuple(loc[k] if isinstance(k, int) else pf(k) for k in support)
    return pf(support)
