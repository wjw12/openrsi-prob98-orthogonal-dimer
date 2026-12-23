"""Pair subspaces P. make_P.py product  |  make_P.py adapted|dual <L3 vectors> <n0> <n1> <n2> <out>  (multiplets kept for S = 0, 1, 2)"""
import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
D = "./"; d = 23
V = np.fromfile(D + "rdm23_basis.bin").reshape(23, 256); pc = np.array([bin(s).count("1") for s in range(256)])
sz = np.array([pc[np.argmax(abs(v))] - 4 for v in V])
r90 = np.zeros(256, int)
for s in range(256):
    for k, (o, f) in enumerate(((1, 0), (2, 1), (3, 0), (0, 1))):
        b = [(s >> 2*o) & 1, (s >> 2*o + 1) & 1]
        if f: b = b[::-1]
        r90[s] |= b[0] << 2*k | b[1] << 2*k + 1
R = V[:, r90] @ V.T; R2 = R @ R; RR = np.kron(R, R); I = np.eye(d)
Sp = np.zeros((256, 256))
for s in range(256):
    for b in range(8):
        if not s >> b & 1: Sp[s | 1 << b, s] = 1
sm = V @ Sp.T @ V.T; Sm = np.kron(sm, I) + np.kron(I, sm); szp = (sz[:, None] + sz[None, :]).ravel()
C2 = np.einsum('il,jk->ijkl', R2, R2).reshape(d*d, d*d)   # exchange the two plaquettes and rotate each by 180 degrees
def highest(S):
    J = np.nonzero(szp == S)[0]; _, s, vt = np.linalg.svd(Sm.T[:, J]); r = (s > 1e-9).sum(); h = np.zeros((len(J) - r, d*d)); h[:, J] = vt[r:]; return h
def multiplet(h, S):
    out = [h]
    for M in range(S, -S, -1): out.append(out[-1] @ Sm.T / np.sqrt(S*(S+1) - M*(M-1)))
    return out[::-1]                                       # M = -S..S
def write(path, mults):
    rows, lab = [], []
    for i, (S, par, h) in enumerate(mults):
        for M, v in zip(range(-S, S + 1), multiplet(h, S)): rows.append(v); lab.append((S, M, par, i))
    B = np.array(rows); assert abs(B @ B.T - np.eye(len(B))).max() < 1e-10 and abs(B @ C2.T - np.array(lab)[:, 2][:, None]*B).max() < 1e-10
    e = np.zeros(d*d); e[0] = 1; assert np.allclose(B[0], e)
    with open(path, "wb") as f: np.int64(len(B)).tofile(f); np.array(lab, dtype=np.int64).tofile(f); B.tofile(f)
    return B
def kept(B, Ts):
    P = B.T @ B; o = []
    for T in Ts:
        A = T.reshape(d*d, d*d); o.append([np.trace(P @ A @ A.T), np.linalg.norm(P @ A @ P)**2])
    return np.array(o)
def load(path):
    S4 = np.add.outer(np.add.outer(np.add.outer(sz, sz), sz), sz); ix = np.nonzero(S4.ravel() == 0)[0]
    a = np.fromfile(path).reshape(-1, ix.size + 1); Ts = []
    for v in a[:, 1:]:
        T = np.zeros(d**4); T[ix] = v; Ts.append(T.reshape((d,)*4))
    return a[:, 0], Ts
def canonical(T):                                          # the two pairings of a four-plaquette state, both in the frame of a horizontal pair
    return T, (RR.T @ T.transpose(1, 3, 0, 2).reshape(d*d, d*d) @ RR).reshape((d,)*4)
def split(h, w=None):                                      # definite sign under C2
    out = []
    for par in (1, -1):
        c = h @ C2.T @ h.T; e, U = np.linalg.eigh(c); q = U[:, abs(e - par) < 1e-8].T @ h
        if len(q): out.append((par, q))
    return out
def product(sub=(0, 1, 2, 6, 7, 8)):
    P = np.zeros((d, d)); P[list(sub), list(sub)] = 1; P = np.kron(P, P); m = []
    for S in (0, 1, 2):
        for par, q in split(highest(S)):
            e, U = np.linalg.eigh(q @ P @ q.T); q = U[:, e > 1 - 1e-8].T @ q
            if S == 0 and par == 1: q = dimer_first(q)
            m += [(S, par, v) for v in q]
    return m
def dimer_first(q):
    e = np.zeros(d*d); e[0] = 1; q = q - np.outer(q @ e, e); u, s, vt = np.linalg.svd(q, full_matrices=False); return np.vstack([e, vt[s > 1e-8]])
def adapted(rho, n):
    m = []; e0 = np.zeros(d*d); e0[0] = 1; rho = (rho + C2 @ rho @ C2.T)/2
    for S in range(len(n)):
        c = []
        for par, q in split(highest(S)):
            if S == 0 and par == 1: q = dimer_first(q)[1:]; m.append((0, 1, e0))
            r = sum(multiplet(q, S)[k] @ rho @ multiplet(q, S)[k].T for k in range(2*S+1)); w, U = np.linalg.eigh(r); c += [(w[j], par, U[:, j] @ q) for j in range(len(w))]
        c.sort(key=lambda t: -t[0]); c = c[:n[S] - (S == 0)]
        print(f"S={S}: kept weights", np.round([t[0] for t in c], 5), "parities", [t[1] for t in c]); m += [(S, t[1], t[2]) for t in sorted(c, key=lambda t: -t[1])]
    return m
if __name__ == "__main__":
    if sys.argv[1] == "product": print(write("P_product.bin", product()).shape)
    else:
        ev, Ts = load(sys.argv[2]); n = list(map(int, sys.argv[3:-1])); out = sys.argv[-1]; k = len(Ts); print("L3 levels", ev)
        A = [c for T in Ts for c in canonical(T)]; wt = np.repeat(ev/ev.sum() if sys.argv[1] == "dual" else np.ones(k)/k, 2)/2   # dual: weights of the L3 density matrix at the optimum
        rho = sum(q*(T.reshape(d*d, d*d) @ T.reshape(d*d, d*d).T + T.reshape(d*d, d*d).T @ T.reshape(d*d, d*d)) for q, T in zip(wt, A))/2
        B = write(out, adapted(rho, n)); Bp = write("P_product.bin", product())
        for nm, b in (("chosen", B), ("product", Bp)):
            q = kept(b, A); print(f"{nm:8s} n={len(b)}  pair weight {np.trace(b @ rho @ b.T):.3f}  mean weight on P x P {wt @ q[:, 1]:.3f}  pairing 1:", np.round(q[::2, 1], 3), " pairing 2:", np.round(q[1::2, 1], 3))
