# Weight of the one-plaquette density matrix of R_L2 (rho_plaquette.bin, written by smooth2d --mode describe) inside and outside the 23 kept states, per spin multiplet.
import numpy as np
a = np.fromfile('rho_plaquette.bin'); rho = a[:65536].reshape(256, 256); V = a[65536:].reshape(-1, 256)
sp = np.zeros((256, 256)); sz = np.array([bin(i).count('1') - 4 for i in range(256)])
for i in range(256):
    for b in range(8):
        if not i >> b & 1: sp[i | 1 << b, i] = 1
nt = np.zeros((256, 256)); loop = np.zeros((256, 256))
def dot(i, j):
    m = np.zeros((256, 256))
    for s in range(256):
        if (s >> i & 1) == (s >> j & 1): m[s, s] = .25
        else: m[s, s] = -.25; m[s ^ (1 << i) ^ (1 << j), s] = .5
    return m
for k in range(4): nt += dot(2 * k, 2 * k + 1) + .75 * np.eye(256)
for i, j in ((1, 3), (3, 4), (4, 6), (6, 1)): loop += dot(i, j)
P = V.T @ V; print('trace %.4f, orthonormal kept basis %.1e, weight in the 23 kept states %.4f' % (np.trace(rho), abs(V @ V.T - np.eye(len(V))).max(), np.trace(P @ rho)))
Q = np.eye(256) - P; tot = []
for S in range(5):
    top = np.where(sz == S)[0]; u, s, vt = np.linalg.svd(sp[:, top]); r = (s > 1e-9).sum(); H = np.zeros((256, len(top) - r)); H[top] = vt[r:].T   # highest weight states
    w, q = np.linalg.eigh(H.T @ Q @ H); H = H @ q[:, w > .5]; n = H.shape[1]; R = np.zeros((n, n)); X = H.copy()   # multiplets orthogonal to the kept ones
    for m in range(S, -S - 1, -1):
        R += X.T @ rho @ X; X = sp.T @ X; X /= np.maximum(np.linalg.norm(X, axis=0), 1e-300)
    w, q = np.linalg.eigh(R); kept = sum(np.trace(rho @ np.outer(v, v)) for v in V if abs(v @ (sp.T @ sp + np.diag(sz * (sz + 1.))) @ v - S * (S + 1)) < 1e-6)
    print('S=%d: weight kept %.4f, left out %.4f in %d multiplets; largest: %s' % (S, kept, w.sum(), n, ' '.join('%.4f' % z for z in w[::-1][:8])))
    for k in range(n): v = H @ q[:, k]; tot.append((w[k], S, v @ nt @ v, v @ loop @ v))
tot.sort(reverse=True); c = 0; print('left-out multiplets by weight (cumulative; spin, triplets, loop energy, states):'); d = 0
for w, S, a, b in tot[:14]: c += w; d += 2 * S + 1; print('  %.4f (%.4f) S=%d %.2f %.2f  total states added %d' % (w, c, S, a, b, d))
