"""Blocks of L1 with own code: nine dimers times an explicit outer spin Se (no recoupling coefficients, no V^+ = [V^z, S^+]).
Highest-weight vectors = null space of S^+ from a QR decomposition for each number of triplets. Arguments: n,Se,J,chi1,chi2 ..."""
import sys
from sector import *
RECT = [(0, 1, 2, 3, 4, 7), (0, 1, 4, 5, 6, 8), (0, 1, 2, 3, 6, 8), (0, 3, 4, 5, 6, 7)]
SQ = [(0, 1, 2, 3), (0, 4, 5, 6), (0, 3, 4, 7), (0, 1, 6, 8)]
TERMS = CL['L1']['terms']
WVTM = local('WVT')
A_T = [np.einsum('iajb,ba->ij', WVTM.reshape(256, 4, 256, 4), t) / 2 for t in T]
assert abs(WVTM - heis(A_T, T)).max() < 1e-13
inner = {r: np.zeros((4096, 4096)) for r in RECT}      # terms on the nine dimers
perN = {r: np.zeros((4096, 4096)) for r in RECT[:2]}   # to be multiplied with the number of outer triplets
vec = {q: [np.zeros((256, 256)), np.zeros((256, 256))] for q in SQ}   # vector operator that multiplies S_e
mu = 0.0
for w, sc, op, F in TERMS:
    c, F = w * SC[sc], [tuple(x) for x in F]; out = [d for d, _ in F if d > 8]
    if not out:
        host = next(r for r in RECT if {d for d, _ in F} <= set(r)); inner[host] += c * in_frame(local(op), F, host)
    elif out[0] == 10: continue
    elif op == 'WV':
        host = next(r for r in RECT[:2] if {d for d, _ in F[:4]} <= set(r)); perN[host] += c * in_frame(decode('WV', DIM, 4), F[:4], host)
    elif op == 'PT': mu += c
    else:
        X = A_T if op == 'WVT' else T
        host = next(q for q in SQ if {d for d, _ in F[:-1]} <= set(q))
        for i in range(2): vec[host][i] += c * in_frame(X[i], F[:-1], host)
def reflect(s, g):
    to, sg = np.zeros(s.dim, int), np.ones(s.dim)
    for d in range(s.n):
        q, f = g[d] if d < 9 else (d, 0)
        to += s.dig[d] * s.str[q]
        if f: sg = sg * np.where(s.dig[d] == 0, -1, 1)
    return s.pos[to], sg
def null_space(k, Se, J):
    ms = [np.array([-1, 0, 1])] * k + ([np.arange(-Se, Se + 1)] if Se else [])
    if not ms: return np.zeros((1, 0), int), np.ones((1, 1 if J == 0 else 0))
    if k + Se < J: return np.zeros((0, len(ms)), int), np.zeros((0, 0))
    a, b = Sector(ms, J), Sector(ms, J + 1)
    cfg = np.stack(a.dig, 1)
    if not b.dim: return cfg, np.eye(a.dim)
    P = np.zeros((a.dim, b.dim))
    for i, m in enumerate(ms):
        j = m[-1]; ok = np.flatnonzero(a.dig[i] < len(m) - 1); mm = m[a.dig[i][ok]]
        P[ok, b.pos[a.st[ok] + a.str[i]]] += np.sqrt(j * (j + 1.0) - mm * (mm + 1))
    Q = np.linalg.qr(P, mode='complete')[0][:, b.dim:]
    assert np.abs(P.T @ Q).max(initial=0) < 1e-11
    return cfg, Q.copy()
def block(n, Se, J, chi, keep=None):
    t0 = time.time()
    s = Sector([MD] * 9 + ([np.arange(-Se, Se + 1)] if Se else []), J)
    for r in RECT:
        s.add(inner[r] + (n * perN[r] if r in perN else 0) + (n * mu * np.eye(4096) if r == RECT[0] else 0), r)
    if Se:
        Sz, Sp = np.diag(np.arange(-Se, Se + 1.0)), spin_up(Se)
        for q in SQ: s.add(heis(vec[q], (Sz, Sp)), q + (9,))
    gen = [reflect(s, [tuple(x) for x in g]) for g in CL['L1']['reflections']]
    v = np.random.default_rng(3).standard_normal((s.dim, 1)); Hv = s.apply(v); com = []
    for to, sg in gen:
        x, y = np.empty_like(v), np.empty_like(v); x[to] = sg[:, None] * v; y[to] = sg[:, None] * Hv; com.append(np.abs(s.apply(x) - y).max())
    G = [(np.arange(s.dim), np.ones(s.dim), 1)]
    for (to, sg), c in zip(gen, chi): G += [(to[p], q * sg[p], e * c) for p, q, e in G]
    blocks, first, seen, null = [], 0, set(), {}
    for t in product((0, 1), repeat=9):
        if t in seen: continue
        k = sum(t)
        if k not in null: null[k] = null_space(k, Se, J)
        cfg, N = null[k]
        # images of the type
        on = [i for i in range(9) if t[i]]
        lab = np.zeros(len(cfg), int)
        for c, i in enumerate(on): lab += (1 + cfg[:, c]) * s.str[i]
        if Se and len(cfg): lab += cfg[:, k] * s.str[9]
        r = s.pos[lab]
        types = []
        for g in range(4):
            im = [0] * 9
            for i in on:
                j = i
                for b in range(2):
                    if g >> b & 1: j = CL['L1']['reflections'][b][j][0]
                im[j] = 1
            types.append(tuple(im))
        seen.update(types)
        if not N.shape[1]: continue
        order = np.argsort(r); stab = [g for g in range(4) if types[g] == t]
        if len(stab) > 1:
            P = np.zeros((N.shape[1],) * 2)
            for g in stab:
                to, sg, e = G[g]; p = order[np.searchsorted(r, to[r], sorter=order)]
                gN = np.empty_like(N); gN[p] = sg[r][:, None] * N; P += e * (N.T @ gN) / len(stab)
            w, E = np.linalg.eigh((P + P.T) / 2); assert np.minimum(abs(w), abs(w - 1)).max() < 1e-9
            NC = N @ E[:, w > 0.5]
        else: NC = N
        if not NC.shape[1]: continue
        reps = [types.index(x) for x in dict.fromkeys(types)]
        rows = np.concatenate([G[g][0][r] for g in reps]); coef = np.concatenate([G[g][2] * G[g][1][r][:, None] * NC for g in reps]) / np.sqrt(len(reps))
        blocks.append((rows, coef, first)); first += coef.shape[1]
    m = first
    if not m: return
    print(f'n={n} Se={Se} J={J} chi={chi}: states {s.dim}, dimension {m}, commutators with the reflections {com[0]:.0e} {com[1]:.0e} (|Hv| {abs(Hv).max():.1f}), {time.time()-t0:.0f} s', flush=True)
    A = np.zeros((m, m), order='F'); step = 128; leak = 0.0; starts = np.array([b[2] for b in blocks])
    for c in range(0, m, step):
        e = min(m, c + step); X = np.zeros((s.dim, e - c))
        for rows, coef, f in blocks:
            lo, hi = max(c, f), min(e, f + coef.shape[1])
            if lo < hi: X[rows, lo - c:hi - c] = coef[:, lo - f:hi - f]
        Y = s.apply(X)
        for rows, coef, f in blocks: A[f:f + coef.shape[1], c:e] = coef.T @ Y[rows]
        if c == 0:
            Z = Y.copy()
            for rows, coef, f in blocks: Z[rows] -= coef @ A[f:f + coef.shape[1], c:e]
            leak = np.abs(Z).max()
    del blocks, null
    asym = max(np.abs(A[i:i + 512] - A[:, i:i + 512].T).max() for i in range(0, m, 512))
    t1 = time.time()
    ev = eigvalsh(A, lower=True, overwrite_a=True, check_finite=False)
    print(f'    lowest {ev[:4]} largest {ev[-1]:.5f}; asymmetry {asym:.0e}, leaves the space {leak:.0e}; {t1-t0:.0f} + {time.time()-t1:.0f} s', flush=True)
    os.makedirs('spec_L1', exist_ok=True); np.save(f'spec_L1/{n}_{Se}_{J}_{chi[0]}_{chi[1]}.npy', ev)
if __name__ == '__main__':
    for a in sys.argv[1:]:
        n, Se, J, c1, c2 = map(int, a.split(',')); block(n, Se, J, (c1, c2))
