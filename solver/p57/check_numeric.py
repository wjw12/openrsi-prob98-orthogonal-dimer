"""Independent checks of the matrices and products written by tests/dump, and the energy of H in random product states.
Usage: check_numeric.py <folder of dump>. Spin b of slot k is bit 2k + b, bit 1 = up. H is built from the positions of the dimers."""
import sys, warnings
from collections import defaultdict
from itertools import product
import numpy as np
from c9_operators import *

warnings.filterwarnings('ignore', message='.*encountered in matmul')
D = sys.argv[1] + '/'
install(direct_terms)
rng = np.random.default_rng(4)
big = lambda x: float(np.abs(x).max())
load = lambda f, n: np.fromfile(D + f).reshape(n, n)
sx, sy, sz = np.array([[0, 1], [1, 0]]) / 2, np.array([[0, 1j], [-1j, 0]]) / 2, np.diag([-0.5, 0.5])
r = 0.5**0.5
TRIP = {-1: np.eye(4)[0], 0: np.array([0, 1, 1, 0]) * r, 1: np.eye(4)[3]}  # triplet states of a dimer in the basis of the two bits
SING = np.array([0, 1, -1, 0]) * r
PT = sum(np.outer(v, v) for v in TRIP.values())


def spins(n):
    return [[np.kron(np.kron(np.eye(1 << (n - 1 - k)), s), np.eye(1 << k)) for s in (sx, sy, sz)] for k in range(n)]


# ---- matrices on whole dimers; first slot in the lowest bits
MAT = {'G5.%d' % i: load('G5.%d' % i, 1024) for i in range(8)}
for op in ('PA', 'PB', 'W.0', 'W.1', 'W.2', 'W.3'):
    MAT[op] = load(op, 256)


def lift(X, states):
    """X on (four dimers) x (abstract states), with the abstract states written as vectors of further dimers (rows of states)."""
    n, k = states.shape
    Y = np.einsum('aibj,ap,bq->piqj', X.reshape(n, 256, n, 256), states, states, optimize=True)
    return Y.reshape(256 * k, 256 * k)


one = np.array([TRIP[m] for m in (-1, 0, 1)])
MAT['G5.8'] = lift(load('G5.8', 768), one)
pair = lambda a, b: np.kron(b, a)  # a on the dimer in slot 4, b on the one in slot 5
two = lambda S: np.array([sum(C.cg(1, m, 1, Mz - m, S, Mz) * pair(TRIP[m], TRIP[Mz - m]) for m in (-1, 0, 1) if abs(Mz - m) < 2) for Mz in range(-S, S + 1)])
MAT['X20'], MAT['X21'], MAT['X22'] = lift(load('X20', 256), two(0)), lift(load('X21', 768), two(1)), lift(load('X22', 1280), two(2))
X1 = load('X1', 768)
MAT['X1'] = lift(X1, np.array([pair(SING, t) for t in one])) + lift(X1, np.array([pair(t, SING) for t in one]))
MAT['Y'] = lift(load('Y', 3072), np.array([pair(np.eye(4)[b], TRIP[m]) for m in (-1, 0, 1) for b in range(4)]))

print('--- symmetries of the matrices (largest violation)')
S4 = spins(4)
Tp4 = sum((S4[k][0] + 1j * S4[k][1]).real for k in range(8 // 2)) if False else None


def raising(n):
    s = np.arange(1 << n)
    return [(s[(s >> b) & 1 == 0], 1 << b) for b in range(n)]


def commutator(X):
    n = int(np.log2(len(X)))
    U = np.zeros_like(X)
    for low, bit in raising(n):
        U[low | bit] += X[low]  # S^+ X
        U[:, low] -= X[:, low | bit]  # X S^+
    return big(U)


def config(F, n):
    s = np.arange(1 << (2 * n))
    return sum(((s >> (2 * d + (b ^ f))) & 1) << (2 * k + b) for k, (d, f) in enumerate(F) for b in (0, 1))


def turned(X, g):
    k = config(g, len(g))
    return X[np.ix_(k, k)]


for op, X in MAT.items():
    n = int(np.log2(len(X))) // 2
    vac = np.ones(1)
    for _ in range(n):
        vac = np.kron(SING, vac)
    line = '%-5s largest %.2f, asymmetry %.0e, [S^+, X] %.0e, zero state %.0e' % (op, big(X), big(X - X.T), commutator(X), big(X @ vac))
    if op in X_OPS + ('Y', 'G5.8'):
        line += ', exchange of the spins of the outer dimers %.0e' % max(big(turned(X, C.flip(n, k)) - X) for k in range(4, n))
    if op in X_OPS + ('Y',):
        line += ', %s under their exchange %.0e' % (('odd', big(turned(X, EXCHANGE) + X)) if op == 'Y' else ('even', big(turned(X, EXCHANGE) - X)))
    print(line, flush=True)
trip = np.kron(PT, np.eye(256))
print('sum of the nine G5 on triplets of the fifth dimer %.0e, of the first eight on the rest %.0e' % (big(trip @ sum(MAT['G5.%d' % i] for i in range(9)) @ trip), big((lambda Z: Z - trip @ Z @ trip)(sum(MAT['G5.%d' % i] for i in range(8))))))

# ---- M9 from its parts
V = np.fromfile(D + 'V').reshape(23, 256)
tot = sum(1 for _ in ())
Sp = np.zeros((256, 256))
for low, bit in raising(8):
    Sp[low | bit, low] += 1
m4 = np.array([bin(s).count('1') - 4 for s in range(256)])
cas = Sp.T @ Sp + np.diag(m4 * (m4 + 1.0))
w, u = np.linalg.eigh(cas)
j4 = np.round((np.sqrt(1 + 4 * w) - 1) / 2).astype(int)
keep = V.T @ V
Q = [np.outer(np.zeros(256), np.zeros(256)) for _ in range(3)]
for c in range(3):
    k = (j4 == c) if c < 2 else (j4 >= 2)
    pj = u[:, k] @ u[:, k].T
    Q[c] = pj - pj @ keep @ pj
print('states outside the 23 per spin class:', [int(round(np.trace(q))) for q in Q], 'projectors %.0e' % max(big(q @ q - q) for q in Q))
PP = load('M9.PP', 529)
PQ, QP = ([V.T @ load('M9.%s%d' % (x, c), 23) @ V for c in range(3)] for x in ('PQ', 'QP'))
QQ = load('M9.QQ', 3)


def m9(v):
    """M9 on an array (second plaquette, first plaquette, rest)."""
    out = np.zeros_like(v)
    c = np.einsum('ia,jb,bax->ijx', V, V, v, optimize=True)
    c = (PP @ c.reshape(529, -1)).reshape(c.shape)
    out += np.einsum('ia,jb,ijx->bax', V, V, c, optimize=True)
    for q in range(3):
        out += np.einsum('ac,bd,dcx->bax', PQ[q], Q[q], v, optimize=True) + np.einsum('ac,bd,dcx->bax', Q[q], QP[q], v, optimize=True)
        for p in range(3):
            out += QQ[p, q] * np.einsum('ac,bd,dcx->bax', Q[p], Q[q], v, optimize=True)
    return out


print('--- products with random vectors: solver against the definition')


def apply(op, F, v, n):
    if op == 'M9':
        return m9(v.reshape(-1, 256, 256).transpose(1, 2, 0)).transpose(2, 0, 1).ravel()
    order = np.argsort(config(F, n), kind='stable')
    idx = order.reshape(4 ** len(F), -1)
    out = np.empty_like(v)
    out[idx] = MAT[op] @ v[idx]
    return out


def cluster(name, v, n):
    return sum(float(w) * apply(op, F, v, n) for w, _, op, F in direct_terms(name))


pc = np.array([bin(s).count('1') for s in range(1 << 18)])
for name, env in (('C9:0', {0: SING}), ('C9:1', TRIP), ('L1:S0', None), ('L1:S1', None), ('L1:S2', None), ('L1:S0n2', None), ('L1:S1n2', None)):
    x, y = np.fromfile(D + name + '.x'), np.fromfile(D + name + '.y')
    if env is None:
        S, n = int(name[4]), {'L1:S0': 0, 'L1:S1': 1, 'L1:S2': 2, 'L1:S0n2': 2, 'L1:S1n2': 2}[name]
        env = {m: pair(SING, SING) if n == 0 else pair(SING, TRIP[m]) if n == 1 else two(S)[m + S] for m in range(-S, S + 1)}
    nin, dims = (16, 9) if name[0] == 'C' else (18, 11)
    v, o, part = np.zeros((len(next(iter(env.values()))), 1 << nin)), 0, {}
    for m in sorted(env):
        s = np.flatnonzero(pc[: 1 << nin] == nin // 2 - m)
        part[m] = (s, o)
        v[:, s] += np.outer(env[m], x[o : o + len(s)])
        o += len(s)
    assert o == len(x)
    w = cluster('C9' if name[0] == 'C' else 'L1', v.ravel(), dims).reshape(len(v), -1)
    z = np.concatenate([env[m] @ w[:, part[m][0]] for m in sorted(env)])
    print('%-8s %6d: largest difference %.1e (largest %.2f), part of the image outside the sector %.1e' % (name, len(x), big(z - y), big(y), abs((w**2).sum() - (z**2).sum())), flush=True)

print('--- random complex product states, random operators in every other class')
g, h = 0.63, 0.09
value = {'1': 1.0, 'g': g, 'h': h, 'a': 0.37, 'cv0': 0.21, 'ct1': -0.13, 'ct2': 0.29}
s2, s4 = spins(2), S4
MAT['PT'] = PT
MAT['ST'] = sum((s4[0][a] @ (s4[2][a] + s4[3][a])).real for a in range(3))
MAT['TT'] = sum(((s4[0][a] + s4[1][a]) @ (s4[2][a] + s4[3][a])).real for a in range(3))
new = set(X_OPS) | {'Y', 'PA', 'PB', 'M9'} | {'W.%d' % j for j in range(4)} | {'G5.%d' % i for i in range(9)}


def run(L):
    sites = list(product(*map(range, L)))
    phi = {}
    for p in sites:
        a = rng.normal(size=4) + 1j * rng.normal(size=4)
        phi[p] = a / np.linalg.norm(a)
    RAW, seen = {}, {}
    wrap = lambda F: tuple((tuple(c % l for c, l in zip(p, L)), f) for p, f in F)

    def raw(op, F):
        F = wrap(F)
        if (op, F) not in seen:
            assert len({p for p, _ in F}) == len(F)
            v = np.ones(1)
            for p, f in F:
                v = np.kron(phi[p][[0, 2, 1, 3]] if f else phi[p], v)
            if op == 'M9':
                seen[op, F] = np.vdot(v, m9(v.reshape(256, 256, 1)).ravel()).real
            elif op in MAT:
                seen[op, F] = np.vdot(v, MAT[op] @ v).real
            else:
                U = RAW.setdefault(op, rng.normal(size=(2, len(v))) * 2.0 ** -len(F))
                seen[op, F] = (np.abs(U @ v) ** 2) @ (1, -0.7)
        return seen[op, F]

    def expectation(op, F):
        if op in MAT or op == 'M9':
            return raw(op, F)
        if op in C.ALTERNATING:
            turns = [raw(op, C.rot(F, k)) for k in range(4)]
            return turns[0] - sum(turns) / 4
        orb = N.signed_orbit(op, F)
        return sum(s * raw(op, x) for x, s in orb.items()) / len(orb)

    def energy(terms):
        out = defaultdict(lambda: [0.0, 0.0])
        for name in C.CLUSTERS['3D']:
            T = terms(name)
            for p in sites:
                for s in range(C.ORIENTATIONS[name]):
                    loc = C.placement(name, p, s)
                    for w, scalar, op, F in T:
                        e = float(C.WEIGHT[name] * w) * value[scalar] * expectation(op, C.put(F, loc))
                        key = 'new' if op in new else op
                        out[key][0] += e
                        out[key][1] += abs(e)
        return out

    H = sum(raw('PT', ((p, 0),)) for p in sites)
    for p in sites:
        for axis, e in enumerate(((1, 0, 0), (0, 1, 0))):
            q = C.add(p, e)
            H += g * raw('ST', ((p, 1), (q, 0)) if C.parity(p) == axis else ((q, 0), (p, 0)))
        H += h * raw('TT', ((p, 0), (C.add(p, (0, 0, 1)), 0)))
    E = energy(C.cluster_terms)
    print('box %s: sum of the clusters %.12f, <H> = %.12f, difference %.1e; new operators %.1e, sum of their absolute values %.2e' % (L, sum(v[0] for v in E.values()), H, sum(v[0] for v in E.values()) - H, *E['new']), flush=True)

    def wrong(name, op, change):
        return lambda c: [change(t) if c == name and t[2] == op else t for t in C.cluster_terms(c, '3D')]

    flipped = lambda k: lambda t: t[:3] + (t[3][:k] + ((t[3][k][0], 1 - t[3][k][1]),) + t[3][k + 1 :],)
    for what, terms in (
        ('sign of X22 in C9', wrong('C9', 'X22', lambda t: (-t[0],) + t[1:])),
        ('X1 in L1 with the plaquettes turned by 90 degrees', wrong('L1', 'X1', lambda t: t[:3] + (C.rot(t[3][:4], 1) + t[3][4:],))),
        ('sign of G5.3', wrong('C9', 'G5.3', lambda t: (-t[0],) + t[1:])),
        ('spins of the fifth dimer of G5.5 exchanged', wrong('C9', 'G5.5', flipped(4))),
        ('sign of W.2', wrong('C9', 'W.2', lambda t: (-t[0],) + t[1:])),
        ('sign of PB', wrong('C9', 'PB', lambda t: (-t[0],) + t[1:])),
    ):
        print('  error, %s: sum of the new operators %.1e' % (what, energy(terms)['new'][0]), flush=True)


run((6, 6, 4))
run((4, 4, 4))
