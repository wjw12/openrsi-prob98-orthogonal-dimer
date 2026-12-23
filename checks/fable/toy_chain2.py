# Toy with the same algebra as the target: chain of dimers, H = sum_i P_T(i) + g sum_i S_{i,2}.T_{i+1}.
# Certificate: h(0,1) x 1 + G x 1 - 1 x G >= 0 on m dimers, G symmetric on m-1 dimers.
# Compares (a) smooth objective 0.5*||negative part||^2 with L-BFGS, (b) subgradient ascent on lambda_min with Polyak steps.
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import minimize
sx = np.array([[0, .5], [.5, 0]]); sy = np.array([[0, -.5j], [.5j, 0]]); sz = np.array([[.5, 0], [0, -.5]])
def op(o, k, n):
    return np.kron(np.kron(np.eye(2**k), o), np.eye(2**(n - k - 1)))
def sdot(i, j, n):
    return sum(op(o, i, n) @ op(o, j, n) for o in (sx, sy, sz)).real
def h2(g):  # dimers 0 (spins 0,1) and 1 (spins 2,3)
    return sdot(0, 1, 4) + .75 * np.eye(16) + g * (2 * sdot(1, 2, 4) + sdot(1, 3, 4) + sdot(0, 2, 4))
def cluster(g, m):
    D = 4**m; H0 = np.kron(h2(g), np.eye(4**(m - 2)))
    def H(G): return H0 + np.kron(G, np.eye(4)) - np.kron(np.eye(4), G)
    def adj(R):  # gradient of tr(R H(G)) wrt G
        R4 = R.reshape(D // 4, 4, D // 4, 4); A = np.einsum('iaja->ij', R4)
        R4 = R.reshape(4, D // 4, 4, D // 4); B = np.einsum('aiaj->ij', R4)
        return A - B
    return H, adj, D
def run_smooth(g, m, maxit=1500):
    H, adj, D = cluster(g, m); n = D // 4; cnt = [0]
    def f(x):
        cnt[0] += 1; w, V = np.linalg.eigh(H(x.reshape(n, n))); neg = w < 0
        R = (V[:, neg] * w[neg]) @ V[:, neg].T; G = adj(R)
        return .5 * np.sum(w[neg]**2), (.5 * (G + G.T)).ravel()
    r = minimize(f, np.zeros(n * n), jac=True, method='L-BFGS-B', options=dict(maxiter=maxit, maxcor=30, ftol=0, gtol=1e-14))
    w = np.linalg.eigvalsh(H(.5 * (r.x.reshape(n, n) + r.x.reshape(n, n).T)))
    return r.fun, w[0], cnt[0]
def run_polyak(g, m, maxit=1500, tol=-1e-9):
    H, adj, D = cluster(g, m); n = D // 4; G = np.zeros((n, n)); best = -1
    for it in range(maxit):
        w, V = np.linalg.eigh(H(G)); best = max(best, w[0])
        if w[0] > tol: return best, it
        k = w < w[0] + 1e-9; s = adj(V[:, k] @ V[:, k].T / k.sum()); s = .5 * (s + s.T)
        G += (0 - w[0]) / np.sum(s * s) * s
    return best, maxit
def true_gc(L=8):
    n = 2 * L; S = [sp.csr_matrix(o) for o in (sx, sy, sz)]
    def o1(o, k): return sp.kron(sp.kron(sp.identity(2**k), o), sp.identity(2**(n - k - 1)), format='csr')
    def dd(i, j): return sum((o1(o, i) @ o1(o, j)) for o in S).real
    A = sum(dd(2 * i, 2 * i + 1) for i in range(L)) + .75 * L * sp.identity(2**n)
    B = sum(2 * dd(2 * i + 1, (2 * i + 2) % n) + dd(2 * i + 1, (2 * i + 3) % n) + dd(2 * i, (2 * i + 2) % n) for i in range(L))
    lo, hi = .3, 1.5
    for _ in range(12):
        g = .5 * (lo + hi); e = sla.eigsh((A + g * B).tocsr(), k=2, which='SA', return_eigenvectors=False, tol=1e-7)
        if e.min() < -1e-6: hi = g
        else: lo = g
    return lo
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'gc': print('ring of 8 dimers: dimer state is the ground state up to g =', true_gc(int(sys.argv[2]) if len(sys.argv) > 2 else 8))
    if what == 'scan':
        m = int(sys.argv[2])
        for g in map(float, sys.argv[3:]):
            t = time.time(); f, lam, n1 = run_smooth(g, m); t1 = time.time() - t
            t = time.time(); b, n2 = run_polyak(g, m); t2 = time.time() - t
            print(f'm={m} g={g:.4f}  smooth: 0.5|neg|^2={f:.3e} lambda_min={lam:+.2e} evals={n1} ({t1:.1f}s)   Polyak: best lambda_min={b:+.2e} its={n2} ({t2:.1f}s)', flush=True)
