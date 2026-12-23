# L3_2D: reduction to 23 retained states per plaquette plus labels, tested against the full operator and then factorized with own code
import sys, time
from full2d import *
from scipy.linalg import eigh
from scipy.linalg.lapack import dpotrf
t0 = time.time(); say = lambda *a: print(*a, f'[{time.time() - t0:.0f} s]', flush=True)
one4 = lambda ops, k: np.kron(np.kron(np.eye(4**k), ops), np.eye(4**(3 - k)))
Sz4 = sum(one4(S0[0] + S1[0], k) for k in range(4)) if False else None
from lattice2d import T, S0, S1
Sz4 = sum(one4(T[0], k) for k in range(4)); Sp4 = sum(one4(T[1], k) for k in range(4))
ROT = [(1, 0), (2, 1), (3, 0), (0, 1)]
def frame_matrix(fr):
    """R with (R x)(d_0..d_3) = x seen from the frame: digit k of the operator is dimer fr[k][0], spins exchanged if fr[k][1]"""
    R = np.zeros((256, 256))
    for c in range(256):
        d = [(c >> (2 * (3 - i))) & 3 for i in range(4)]
        out, s = 0, 1.
        for src, f in fr:
            out = 4 * out + d[src]
            if f and d[src] == 0: s = -s
        R[out, c] = s
    return R
def turned(k):
    fr = [(i, 0) for i in range(4)]
    for _ in range(k): fr = [(fr[s][0], fr[s][1] ^ f) for s, f in ROT]
    return fr
R = [frame_matrix(turned(k)) for k in range(4)]
rr = [V @ x @ V.T for x in R]
say('retained space invariant under the turns:', max(np.abs(V @ R[k] - rr[k] @ V).max() for k in range(4)), ' and under spin:', np.abs(V @ Sp4 - (V @ Sp4 @ V.T) @ V).max())
say('turns commute with the projectors on spin classes:', max(np.abs(R[1] @ q - q @ R[1]).max() for q in Q))
# ---- full operator on two plaquettes, frames turned by k, applied to vectors x(a, b), against the reduced one
def full_apply(k, X):
    Y = R[k] @ X @ R[k].T                                    # to the operator's frame
    out = V.T @ (PP @ (V @ Y @ V.T).ravel()).reshape(23, 23) @ V
    for c in range(3):
        out = out + V.T @ PQ[c] @ V @ Y @ Q[c].T + Q[c] @ Y @ (V.T @ QP[c] @ V).T
    out = out + sum(QQ[i, j] * Q[i] @ Y @ Q[j].T for i in range(3) for j in range(3))
    return R[k].T @ out @ R[k]
PPk = [np.kron(r, r).T @ PP @ np.kron(r, r) for r in rr]
PQk = [[r.T @ x @ r for x in PQ] for r in rr]; QPk = [[r.T @ x @ r for x in QP] for r in rr]
rng = np.random.default_rng(5); worst = 0
for k in range(4):
    X = rng.standard_normal((256, 256)); lhs = full_apply(k, X)
    a = V @ X @ V.T
    rhs = V.T @ (PPk[k] @ a.ravel()).reshape(23, 23) @ V
    for c in range(3):
        rhs += V.T @ (PQk[k][c] @ (V @ X @ Q[c])) + ((Q[c] @ X @ V.T) @ QPk[k][c].T) @ V
        for d in range(3): rhs += QQ[c, d] * Q[c] @ X @ Q[d]
    worst = max(worst, np.abs(lhs - rhs).max())
say('full operator on two plaquettes = reduced operator with labels, frames 0..3: largest difference', worst, ' completeness', np.abs(V.T @ V + sum(Q) - np.eye(256)).max())
# exchange symmetry of MH2D under pair(2,2,True)
X = rng.standard_normal((256, 256)); say('exchange of the plaquettes with a half turn:', np.abs(full_apply(0, X) - R[2].T @ full_apply(0, R[2] @ X.T @ R[2].T).T @ R[2]).max(), np.abs(full_apply(0, X)).max())
com = lambda X: full_apply(0, Sp4 @ X + X @ Sp4.T) - (Sp4 @ full_apply(0, X) + full_apply(0, X) @ Sp4.T)
say('[S+, MH2D]:', np.abs(com(X)).max())
# package: transforms of the same operators
sys.path.insert(0, 'single_layer'); import check as C
P = C.Parameters('single_layer'); w = 0
for k in (0, 3):
    a = C.plaquette_turn(k); pp, pq, qp, qq = P.pairs['MH2D']
    w = max(w, np.abs(C.full_matrix(C.transform(pp, [(0, a), (1, a)])) - PPk[k]).max(), *(np.abs(C.full_matrix(C.transform(pq[c], [(0, a)])) - PQk[k][c]).max() for c in range(3)), *(np.abs(C.full_matrix(C.transform(qp[c], [(0, a)])) - QPk[k][c]).max() for c in range(3)))
say('package transforms agree with mine:', w)
if len(sys.argv) > 1 and sys.argv[1] == 'reduce': sys.exit()
# ---- the cluster of four plaquettes: edges (0,1), (2,3) unturned, (0,2), (1,3) turned three times
edges = [(0, 1, 0), (2, 3, 0), (0, 2, 3), (1, 3, 3)]
m1 = np.round(np.diag(V @ Sz4 @ V.T)).astype(int)
flipall = np.array([3 - 0, 0, 0, 0])
Th1 = np.zeros((4, 4)); sf = np.zeros((4, 4)); sf[3, 0] = sf[2, 1] = sf[1, 2] = sf[0, 3] = 1; Th1 = W @ sf @ W.T   # reversal of all spins, dimer basis
Th = V @ np.kron(np.kron(Th1, Th1), np.kron(Th1, Th1)) @ V.T
sp1 = np.argmax(np.abs(Th), 0); ss1 = Th[sp1, np.arange(23)]; assert np.abs(np.abs(ss1) - 1).max() < 1e-9
sp2 = np.argmax(np.abs(rr[2]), 0); ss2 = rr[2][sp2, np.arange(23)]; assert np.abs(np.abs(ss2) - 1).max() < 1e-9
ss1, ss2 = np.round(ss1), np.round(ss2)
def build(label, M=0):
    act = [q for q in range(4) if label[q] is None]; n = len(act)
    grid = np.indices((23,) * n).reshape(n, -1); keep = m1[grid].sum(0) == M if n else np.array([True]); D = grid[:, keep]; N = D.shape[1]
    stride = 23 ** np.arange(n)[::-1]; code = stride @ D if n else np.zeros(1, int); index = np.full(23**n, -1); index[code] = np.arange(N)
    parts, const = [], 0.
    def add(B, ids, w):
        k = len(ids); loc = sum(D[act.index(q)] * 23 ** (k - 1 - i) for i, q in enumerate(ids)); rest = code - sum(D[act.index(q)] * stride[act.index(q)] for q in ids)
        lm = m1 if k == 1 else np.add.outer(m1, m1).ravel()
        for M1 in np.unique(lm):
            st = np.flatnonzero(lm == M1); sel = np.flatnonzero(lm[loc] == M1)
            if not len(sel): continue
            pos = np.full(23**k, -1); pos[st] = np.arange(len(st)); _, e = np.unique(rest[sel], return_inverse=True)
            t = np.full((len(st), e.max() + 1), -1); t[pos[loc[sel]], e] = sel; assert t.min() >= 0
            parts.append((w * B[np.ix_(st, st)], t))
    for u, v, k in edges:
        a, b = label[u], label[v]
        if a is None and b is None: add(PPk[k], (u, v), .5)
        elif a is None: add(PQk[k][b], (u,), .5)
        elif b is None: add(QPk[k][a], (v,), .5)
        else: const += .5 * QQ[a, b]
    def apply(X):
        Y = const * X
        for B, t in parts:
            i = t.ravel(); Y[i] += (B @ X[i].reshape(len(t), -1)).reshape(len(i), -1)
        return Y
    return D, index, stride, apply, N
low = {}
from itertools import product
total = 0
for label in product((None, 0, 1, 2), repeat=4):
    n = sum(x is None for x in label)
    if n == 4: continue
    if n == 0: w = sum(.5 * QQ[label[u], label[v]] for u, v, _ in edges); N = 1
    else:
        D, index, stride, apply, N = build(label)
        A = apply(np.eye(N)); w = np.linalg.eigvalsh(A)[0]
    low[n] = min(low.get(n, (9, 0)), (w, str(label)))
    total += int(np.prod([(8, 72, 153)[x] for x in label if x is not None])) * 23**n
say('states with labels outside plus 23^4 = 4^16:', total + 23**4 == 4**16, ' lowest eigenvalues by number of retained plaquettes:', low)
D, index, stride, apply, N = build((None,) * 4)
vac = index[0]; e = np.zeros((N, 1)); e[vac] = 1; say('four retained plaquettes, S^z = 0: dimension', N, ' |H_c Phi| =', np.linalg.norm(apply(e)))
pT = index[stride @ sp1[D]]; sT = np.prod(ss1[D], 0)
order = [3, 2, 1, 0]; pR = index[stride @ sp2[D[order]]]; sR = np.prod(ss2[D], 0)
y = rng.standard_normal((N, 1)); Hy = apply(y)
def act(p, s, v): z = np.zeros_like(v); z[p] = s[:, None] * v; return z
say('commutes with spin reversal, half turn:', np.abs(apply(act(pT, sT, y)) - act(pT, sT, Hy)).max(), np.abs(apply(act(pR, sR, y)) - act(pR, sR, Hy)).max())
for c1, c2 in product((1, -1), repeat=2):
    a = np.arange(N); g4 = [(a, np.ones(N)), (pT, c1 * sT), (pR, c2 * sR)]; g4.append((pT[pR], c1 * c2 * sR * sT[pR]))
    rep = np.min([p for p, _ in g4], 0); r = np.unique(rep)
    B = sparse.coo_matrix((np.concatenate([s[r] for _, s in g4]), (np.concatenate([p[r] for p, _ in g4]), np.tile(np.arange(len(r)), 4))), (N, len(r))).tocsc()
    nr = np.sqrt(np.asarray(B.multiply(B).sum(0)).ravel()); B = (B[:, nr > 1e-9] @ sparse.diags(1 / nr[nr > 1e-9])).tocsc()
    m = B.shape[1]; A = np.empty((m, m), order='F')
    for c in range(0, m, 256): A[:, c:c + 256] = B.T @ apply(np.asarray(B[:, c:c + 256].todense()))
    v = np.asarray(B[vac].todense()).ravel(); A += np.outer(v, v)
    res = []
    for shift in (9.2999e-6, 9.31e-6, 9.5e-6, 1.2e-5, 3e-5):
        F = A.copy(order='F'); F[np.arange(m), np.arange(m)] -= shift; _, info = dpotrf(F, lower=1, overwrite_a=1, clean=0); res.append((shift, 'positive' if info == 0 else f'fails at {info}'))
        del F
        if info: break
    say('signs', c1, c2, 'dimension', m, 'Phi in block', float(v @ v), res); del A
