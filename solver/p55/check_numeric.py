"""Independent dense checks of the matrices and cluster products written by tests/dump_new, and the energy of H in a random product state.
Usage: check_numeric.py <folder of dump_new>. Spin b of slot k is bit 2k + b, bit 1 = up."""
import sys, warnings
from itertools import product
import numpy as np
from new_operators import *

warnings.filterwarnings('ignore', message='.*encountered in matmul')  # spurious with Accelerate
install()
D = sys.argv[1] + '/'
rng = np.random.default_rng(3)
sx, sy, sz = np.array([[0, 1], [1, 0]]) / 2, np.array([[0, 1j], [-1j, 0]]) / 2, np.diag([-0.5, 0.5])


def spins(n):
    return [[np.kron(np.kron(np.eye(1 << (n - 1 - k)), s), np.eye(1 << k)) for s in (sx, sy, sz)] for k in range(n)]


def config(F, n):
    """Index of the configuration read in the slots of F, for every configuration of n dimers."""
    s = np.arange(1 << (2 * n))
    return sum(((s >> (2 * d + (b ^ f))) & 1) << (2 * k + b) for k, (d, f) in enumerate(F) for b in (0, 1))


big = lambda x: float(np.abs(x).max())
print('--- matrices of the new operators')
S10 = spins(10)
tot = [sum(S10[k][a] for k in range(10)) for a in range(3)]
T = [S10[8][a] + S10[9][a] for a in range(3)]
PT = sum((S10[8][a] @ S10[9][a]).real for a in range(3)) + 0.75 * np.eye(1024)
rank = lambda X: sum(t @ (t @ X - X @ t) - (t @ X - X @ t) @ t for t in T)
X = np.fromfile(D + 'wvt.bin').reshape(1024, 1024)
print('WVT: asymmetry %.1e, [X, total spin] %.1e, zero on the singlet of e %.1e, C X - 2 X %.1e, |X|^2 %.10e' % (big(X - X.T), max(big(X @ t - t @ X) for t in tot), big(PT @ X - X), big(rank(X) - 2 * X), (X**2).sum()))
t3 = spins(2)
t3 = [t3[0][a] + t3[1][a] for a in range(3)]
A1 = [np.einsum('iajb,ba->ij', np.moveaxis(X.reshape(4, 256, 4, 256), (0, 1, 2, 3), (1, 0, 3, 2)), t) / 2 for t in t3]
print('WVT = sum_a A1^a x T_e^a: %.1e' % big(X - sum(np.kron(t, a) for a, t in zip(A1, t3)).real))
Y = rng.normal(size=(1024, 1024))
Y = PT @ (Y + Y.T) @ PT
Z = Y - rank(rank(Y) - 2 * Y) / 24
A0 = np.einsum('iaja->ij', np.moveaxis(Z.reshape(4, 256, 4, 256), (0, 1, 2, 3), (1, 0, 3, 2))) / 3
B1 = [np.einsum('iajb,ba->ij', np.moveaxis(Z.reshape(4, 256, 4, 256), (0, 1, 2, 3), (1, 0, 3, 2)), t) / 2 for t in t3]
P3 = PT[::256, ::256]
print('C(C - 2)(C - 6) Y = 0: %.1e; Y - C(C - 2)Y/24 = A0 x P_T + sum_a A1^a x T_e^a: %.1e' % (big(rank(rank(rank(Y)) - 2 * rank(Y)) - 6 * (rank(rank(Y)) - 2 * rank(Y))), big(Z - np.kron(P3, A0) - sum(np.kron(t, a) for a, t in zip(B1, t3)))))
W = np.fromfile(D + 'ws.bin').reshape(256, 256)
S8 = spins(8)
tot8 = [sum(S8[k][a] for k in range(8)) for a in range(3)]
turn = lambda X, g: X[np.ix_(config(g, 4), config(g, 4))]
vac = np.ones(1)
for _ in range(4):
    vac = np.kron(np.array([0, 1, -1, 0]) / 2**0.5, vac)
print('WS: asymmetry %.1e, [X, total spin] %.1e, zero on singlets %.1e, even under R %.1e, odd under M %.1e, |X|^2 %.10e' % (big(W - W.T), max(big(W @ t - t @ W) for t in tot8), big(W @ vac), big(turn(W, R) - W), big(turn(W, M) + W), (W**2).sum()))

print('--- products of the cluster matrices with a random vector: C++ against the definition in new_operators.py')
MAT = {'WVT': X, 'WS': W}


def apply(op, F, v, n):
    k = config(F, n)
    order = np.argsort(k, kind='stable')
    idx = order.reshape(4 ** len(F), -1)
    out = np.empty_like(v)
    out[idx] = MAT[op] @ v[idx]
    return out


def cluster(name, v, n):
    return sum(float(w) * apply(op, F, v, n) for w, _, op, F in new_terms(name))


pc = lambda n: np.array([bin(s).count('1') for s in range(1 << n)])
x, y = np.fromfile(D + 'L2V.x'), np.fromfile(D + 'L2V.y')
s = np.flatnonzero(pc(16) == 8)
v = np.zeros(1 << 16)
v[s] = x
print('L2V %d: %.1e (largest %.2f)' % (len(x), big(cluster('L2_V', v, 8)[s] - y), big(y)))
one = {None: np.array([0, 1, -1, 0]) / 2**0.5, -1: np.eye(4)[0], 0: np.array([0, 1, 1, 0]) / 2**0.5, 1: np.eye(4)[3]}
p18 = pc(18)
for name, Se, n in (('L1:S0', 0, 0), ('L1:S1', 1, 1), ('L1:S2', 2, 2), ('L1:S0n2', 0, 2), ('L1:S1n2', 1, 2)):
    x, y = np.fromfile(D + name + '.x'), np.fromfile(D + name + '.y')
    env = {m: (np.kron(one[None], one[None]) if n == 0 else np.kron(one[None], one[m]) if n == 1 else sum(C.cg(1, a, 1, m - a, Se, m) * np.kron(one[m - a], one[a]) for a in (-1, 0, 1) if abs(m - a) < 2)) for m in range(-Se, Se + 1)}
    v, o, part = np.zeros((16, 1 << 18)), 0, {}
    for m in range(-Se, Se + 1):
        s = np.flatnonzero(p18 == 9 - m)
        part[m] = (s, o)
        v[:, s] += np.outer(env[m], x[o : o + len(s)])
        o += len(s)
    assert o == len(x)
    w = cluster('L1', v.ravel(), 11).reshape(16, -1)
    z = np.concatenate([env[m] @ w[:, part[m][0]] for m in range(-Se, Se + 1)])
    print('%s %d: %.1e (largest %.2f), part of the image outside the sector %.1e' % (name, len(x), big(z - y), big(y), abs((w**2).sum() - (z**2).sum())))

print('--- random complex product state on the periodic (6, 6, 4) box, random operators in every other class')
L = (6, 6, 4)
sites = list(product(*map(range, L)))
phi = {}
for p in sites:
    a = rng.normal(size=4) + 1j * rng.normal(size=4)
    phi[p] = a / np.linalg.norm(a)
g, h = 0.63, 0.09
value = {'1': 1.0, 'g': g, 'h': h, 'a': 0.37, 'cv0': 0.21, 'ct1': -0.13, 'ct2': 0.29}
s2 = spins(2)
s4 = spins(4)
MAT['PT'] = sum((s2[0][a] @ s2[1][a]).real for a in range(3)) + 0.75 * np.eye(4)
MAT['ST'] = sum((s4[0][a] @ (s4[2][a] + s4[3][a])).real for a in range(3))
MAT['TT'] = sum(((s4[0][a] + s4[1][a]) @ (s4[2][a] + s4[3][a])).real for a in range(3))
RAW, seen = {}, {}
wrap = lambda F: tuple((tuple(c % l for c, l in zip(p, L)), f) for p, f in F)


def raw(op, F):
    F = wrap(F)
    if (op, F) not in seen:
        v = np.ones(1)
        for p, f in F:
            v = np.kron(phi[p][[0, 2, 1, 3]] if f else phi[p], v)
        if op in MAT:
            seen[op, F] = (v.conj() @ (MAT[op] @ v)).real
        else:
            U = RAW.setdefault(op, rng.normal(size=(2, len(v))) * 2.0 ** -len(F))
            seen[op, F] = (np.abs(U @ v) ** 2) @ (1, -0.7)
    return seen[op, F]


def mean(op, F):
    orb = C.orbit(op, F)
    return sum(raw(op, x) for x in orb) / len(orb)


def expectation(op, F):
    if op in MAT:
        return raw(op, F)
    if op in C.ALTERNATING:
        turns = [raw(op, C.rot(F, r)) for r in range(4)]
        return turns[0] - sum(turns) / 4
    return mean(op, F)


def energy(terms):
    out = defaultdict(lambda: [0.0, 0.0])
    for name in C.CLUSTERS['3D']:
        T = terms(name)
        for p in sites:
            for s in range(C.ORIENTATIONS[name]):
                loc = C.placement(name, p, s)
                for w, scalar, op, F in T:
                    e = float(C.WEIGHT[name] * w) * value[scalar] * expectation(op, C.put(F, loc))
                    out[op][0] += e
                    out[op][1] += abs(e)
    return out


H = sum(raw('PT', ((p, 0),)) for p in sites)
for p in sites:
    for axis, e in enumerate(((1, 0, 0), (0, 1, 0))):
        q = C.add(p, e)
        H += g * raw('ST', ((p, 1), (q, 0)) if C.parity(p) == axis else ((q, 0), (p, 0)))
    H += h * raw('TT', ((p, 0), (C.add(p, (0, 0, 1)), 0)))
E = energy(lambda name: C.cluster_terms(name, '3D'))
print('sum of the clusters %.12f, <H> = %.12f, difference %.1e' % (sum(v[0] for v in E.values()), H, sum(v[0] for v in E.values()) - H))
for op in ('WV', 'WVT', 'WS'):
    print('%s: sum %.1e, sum of the absolute values %.2e' % (op, *E[op]))
bad = lambda name: [(-w if i == 2 else w, s, op, F) for i, (w, s, op, F) in enumerate(new_terms(name))] if name == 'L2_V' else new_terms(name)
E = energy(bad)
print('one wrong sign in L2_V: WVT sum %.1e' % E['WVT'][0])
E = energy(lambda name: [(-w if op == 'WS' and i == len(new_terms(name)) - 1 else w, s, op, F) for i, (w, s, op, F) in enumerate(new_terms(name))])
print('one wrong sign of a wall: WS sum %.1e' % E['WS'][0])
