# Lattice sum of the single-layer certificate, tested on actual matrices with random product vectors.
# Geometry from coordinates of the spins only; no import of check.py.
import numpy as np, json, itertools
from fractions import Fraction as Fr
Z = np.load('ops2d.npz'); terms = json.load(open('terms2d.json'))
g = float(Fr(json.load(open('single_layer/certificate.json'))['g']))
# dimer basis (s, t-, t0, t+) from the spin basis |b0 b1>, 1 = up
r = 2**-.5
W = np.zeros((4, 4)); W[0, 2], W[0, 1] = r, -r; W[1, 0] = 1; W[2, 2] = W[2, 1] = r; W[3, 3] = 1
sz = np.diag([-.5, .5]); sp = np.array([[0, 0], [1, 0.]]); one = np.eye(2)
def spin(k):
    f = (lambda a: np.kron(a, one)) if k == 0 else (lambda a: np.kron(one, a))
    return [W @ f(a) @ W.T for a in (sz, sp)]
def dot(A, B): return np.kron(A[0], B[0]) + .5 * (np.kron(A[1], B[1].T) + np.kron(A[1].T, B[1]))
S0, S1 = spin(0), spin(1); T = [a + b for a, b in zip(S0, S1)]
PT = S0[0] @ S1[0] + .5 * (S0[1] @ S1[1].T + S0[1].T @ S1[1]) + .75 * np.eye(4)
ST = {0: dot(S0, T), 1: dot(S1, T)}
print('PT, ST agree with the package:', abs(PT - Z['PT']).max(), abs(ST[0] - Z['ST']).max())
FL = np.diag([-1., 1, 1, 1])  # exchange of the two spins
print('flip of ST:', abs(np.kron(FL, np.eye(4)) @ ST[0] @ np.kron(FL, np.eye(4)) - ST[1]).max())
V, PP, QQ = Z['V'], Z['MH2D_PP'], Z['MH2D_QQ']
PQ = [Z[f'MH2D_PQ{c}'] for c in range(3)]; QP = [Z[f'MH2D_QP{c}'] for c in range(3)]
# projectors on total spin of four dimers, from the Casimir operator
def total(ops, n):
    d = 4; out = 0
    for i in range(n): out = out + np.kron(np.kron(np.eye(d**i), ops), np.eye(d**(n - 1 - i)))
    return out
Tz4, Tp4 = total(T[0], 4), total(T[1], 4)
cas = Tz4 @ Tz4 + Tz4 + Tp4.T @ Tp4
w, E = np.linalg.eigh(cas); J = np.round((np.sqrt(1 + 4 * w) - 1) / 2).astype(int)
Pi = [E[:, sel] @ E[:, sel].T for sel in (J == 0, J == 1, J >= 2)]
cls = np.array([0] * 6 + [1] * 12 + [2] * 5)
Q = [Pi[k] - V.T @ np.diag((cls == k) * 1.) @ V for k in range(3)]
if __name__ == '__main__':
    print('V V^T = 1:', abs(V @ V.T - np.eye(23)).max(), ' Q_k projectors:', max(abs(q @ q - q).max() for q in Q), ' traces', [round(np.trace(q), 9) for q in Q])
def form(op, bra, ket):
    n = len(bra)
    if op in ('MH2D',):
        def k(v):
            x = v[0]
            for y in v[1:]: x = np.multiply.outer(x, y).ravel()
            return x
        a1, a2, b1, b2 = k(bra[:4]), k(bra[4:]), k(ket[:4]), k(ket[4:])
        x = np.kron(V @ a1, V @ a2) @ PP @ np.kron(V @ b1, V @ b2)
        q1 = [a1 @ q @ b1 for q in Q]; q2 = [a2 @ q @ b2 for q in Q]
        for c in range(3):
            x += (V @ a1) @ PQ[c] @ (V @ b1) * q2[c] + q1[c] * ((V @ a2) @ QP[c] @ (V @ b2))
        return x + sum(QQ[i, j] * q1[i] * q2[j] for i in range(3) for j in range(3))
    M = {'PT': PT, 'ST': ST[0]}.get(op, None)
    M = Z[op] if M is None else M
    x = M.reshape((4,) * (2 * n))
    for v in reversed(ket): x = x @ v
    for v in reversed(bra): x = x @ v
    return float(x)
# ---- geometry: canonical coordinates of every dimer of the cluster (orientation given by parity), flips from spin positions
L1c = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (-1, 1), (1, -1)]
SQ = [(0, 0), (1, 0), (1, 1), (0, 1)]
L2c = SQ + [(x + 2, y) for x, y in SQ]
L3c = L2c + [(x, y - 2) for x, y in L2c]
def place(coords, center2, turns, shift):
    """Rotates the spins of the dimers by 90 degrees (turns times) about center2/2, shifts by an even vector; returns [(site, flip)]."""
    out = []
    for x, y in coords:
        d = (1, 0) if (x + y) % 2 == 0 else (0, 1)
        spins = [np.array([4 * x - d[0], 4 * y - d[1]]), np.array([4 * x + d[0], 4 * y + d[1]])]  # spin 0, spin 1 in quarter units
        c = 2 * np.array(center2)
        for _ in range(turns): spins = [np.array([-(s - c)[1], (s - c)[0]]) + c for s in spins]
        spins = [s + 4 * np.array(shift) for s in spins]
        site = (spins[0] + spins[1]) // 8
        dd = np.abs(spins[1] - spins[0]) // 2
        want = (1, 0) if site.sum() % 2 == 0 else (0, 1)
        assert tuple(dd) == want, 'dimer orientation'
        out.append((tuple(int(a) for a in site), int((spins[1] - spins[0]).sum() < 0)))
    return out
def clusters(Lx, Ly):
    for X in range(Lx):
        for Y in range(Ly):
            if (X + Y) % 2 == 0:
                yield 'L1', 1., place(L1c, (0, 0), 0, (X, Y))
                yield 'L2_H', .5, place(L2c, (1, 1), 0, (X, Y))
                yield 'L2_H', .5, place(L2c, (1, 1), 1, (X, Y))
                yield 'L3_2D', .5, place(L3c, (1, 1), 0, (X, Y))
            else:
                yield 'L1', 1., place(L1c, (0, 0), 1, (X, Y))  # turned about dimer 0, at an odd site
def place1(coords, X, Y):
    """L1 at an odd site: turn by 90 degrees about dimer 0, then move dimer 0 to (X, Y)."""
    out = []
    for x, y in coords:
        d = np.array((1, 0) if (x + y) % 2 == 0 else (0, 1))
        s = [4 * np.array((x, y)) - d, 4 * np.array((x, y)) + d]
        s = [np.array([-a[1], a[0]]) + 4 * np.array((X, Y)) for a in s]
        site = (s[0] + s[1]) // 8
        assert tuple(np.abs(s[1] - s[0]) // 2) == ((1, 0) if site.sum() % 2 == 0 else (0, 1))
        out.append((tuple(int(a) for a in site), int((s[1] - s[0]).sum() < 0)))
    return out
def test(Lx, Ly, rng, scale={}):
    sites = [(x, y) for x in range(Lx) for y in range(Ly)]
    bra = {s: rng.standard_normal(4) for s in sites}; ket = {s: bra[s] + .7 * rng.standard_normal(4) for s in sites}
    for s in sites: bra[s] /= abs(bra[s] @ ket[s]) ** .5 ; ket[s] /= bra[s] @ ket[s]   # overlap 1 on every dimer
    H = 0.
    for x, y in sites:
        H += bra[x, y] @ PT @ ket[x, y]
        for dx, dy in ((1, 0), (0, 1)):
            q = ((x + dx) % Lx, (y + dy) % Ly); p = (x, y)
            along = (dx == 1) == ((x + y) % 2 == 0)      # p points at q with its spin 1, otherwise q points at p with its spin 0
            a, b, k = (p, q, 1) if along else (q, p, 0)
            H += g * np.einsum('i,j,ijkl,k,l', bra[a], bra[b], ST[k].reshape(4, 4, 4, 4), ket[a], ket[b])
    tot, part, absval = 0., {}, 0.
    def cl():
        for X in range(Lx):
            for Y in range(Ly):
                if (X + Y) % 2 == 0:
                    yield 'L1', 1., place(L1c, (0, 0), 0, (X, Y))
                    for t in (0, 1): yield 'L2_H', .5, place(L2c, (1, 1), t, (X, Y))
                    yield 'L3_2D', .5, place(L3c, (1, 1), 0, (X, Y))
                else: yield 'L1', 1., place1(L1c, X, Y)
    for name, wc, loc in cl():
        loc = [((s[0] % Lx, s[1] % Ly), f) for s, f in loc]
        assert len({s for s, _ in loc}) == len(loc), 'overlap'
        for w, sc, op, F in terms[name]:
            fr = [(loc[d][0], loc[d][1] ^ f) for d, f in F]
            b = [FL @ bra[s] if f else bra[s] for s, f in fr]; k = [FL @ ket[s] if f else ket[s] for s, f in fr]
            v = wc * float(Fr(w)) * (g if sc == 'g' else 1.) * form(op, b, k) * scale.get((name, op), 1)
            tot += v; absval += abs(v); part[op] = part.get(op, 0) + v
    return H, tot, absval, part
if __name__ == '__main__':
    rng = np.random.default_rng(7)
    for L in ((4, 4), (4, 6), (8, 8)):
        for _ in range(2):
            H, t, a, part = test(*L, rng)
            print(L, f'H = {H:.12f}  sum = {t:.12f}  difference {t - H:.2e}  sum of |terms| {a:.1f}', {k: f'{v:.1e}' for k, v in part.items() if k not in ('PT', 'ST')})
    H, t, a, _ = test(4, 4, rng, {('L2_H', 'W6b'): 1.01}); print('W6b in L2_H scaled by 1.01: difference', t - H)
