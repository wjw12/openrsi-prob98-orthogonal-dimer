"""All blocks of L2_V (or L2_H): highest-weight basis from coupling the multiplets of two halves; H from own operators; full spectrum."""
import sys
from sector import *
name = sys.argv[1]
terms = CL[name]['terms']
U = multiplets(DIM, 4)
glob = pair_matrix([(w, op) for w, sc, op, F in terms if op in PAIRS])
for w, sc, op, F in terms:
    if op in PAIRS: assert [tuple(x) for x in F] == [(i, 0) for i in range(8)] and sc == '1'
spec = {}
tot = 0
for J in range(8, -1, -1):
    t = time.time()
    s = Sector([MD] * 8, J)
    for w, sc, op, F in terms:
        if op not in PAIRS:
            host = sorted(d for d, _ in F); s.add(w * SC[sc] * in_frame(matrix(op), F, host), host)
    cols = []
    for a in U:
        for b in U:
            if abs(a - b) <= J <= a + b:
                tab = cg_table(a, b)[J][2 * J]   # M = J
                X = sum(tab[m + a, J - m + b] * np.einsum('ix,jy->ijxy', U[a][:, m + a], U[b][:, J - m + b]).reshape(-1, 65536)[:, s.st] for m in range(-a, a + 1) if abs(J - m) <= b)
                X = X[:, :]
                cols.append(X)
    B = np.concatenate(cols).T; n = B.shape[1]
    assert np.abs(B.T @ B - np.eye(n)).max() < 1e-11
    Y = np.empty_like(B)
    for c in range(0, n, 256):
        x = B[:, c:c + 256]; y = s.apply(x)
        f = np.zeros((65536, x.shape[1])); f[s.st] = x
        y += glob(f.reshape(256, 256, -1)).reshape(65536, -1)[s.st]; Y[:, c:c + 256] = y
    A = B.T @ Y; leak = np.linalg.norm(Y - B @ A)
    asym = np.abs(A - A.T).max(); phi = ''
    e = eigvalsh((A + A.T) / 2); spec[f'S{J}'] = e
    tot += (2 * J + 1) * n
    print(f'{name} S={J} dim {n} lowest {e[:4]} largest {e[-1]:.6f} asymmetry {asym:.0e} leaves the space {leak:.0e}  {time.time()-t:.0f} s', flush=True)
print('sum of (2S+1) dim', tot, 4**8)
np.savez(f'spec_{name}.npz', **spec)
