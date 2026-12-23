"""All eleven dimers of L1 without any reduction: complete spectrum for S^z = M against the union of the blocks of t4_L1 with J >= M and their multiplicities."""
import sys
M = int(sys.argv[1]); sys.argv = sys.argv[:1]
from t4_L1 import *
s = Sector([MD] * 11, M); hosts = {}
for w, sc, op, F in TERMS:
    F = [tuple(x) for x in F]; D = {d for d, _ in F}
    cand = RECT if max(D) < 9 else [q + (e,) for q in SQ for e in (9, 10)]
    h = next(r for r in cand if D <= set(r)); hosts[h] = hosts.get(h, 0) + w * SC[sc] * in_frame(local(op), F, h)
for h, X in hosts.items(): s.add(X, h)
A = s.apply(np.eye(s.dim)); full = eigvalsh((A + A.T) / 2); print('states', s.dim, 'asymmetry', abs(A - A.T).max(), 'lowest', full[:3], flush=True); del A
parts = []
for (Se, n), copies in {(0, 0): 1, (1, 1): 2, (0, 2): 1, (1, 2): 1, (2, 2): 1}.items():
    for J in range(M, 12):
        for chi in product((1, -1), repeat=2):
            f = f'spec_L1/{n}_{Se}_{J}_{chi[0]}_{chi[1]}.npy'
            if os.path.exists(f): os.remove(f)
            if J <= 9 + Se: block(n, Se, J, chi)
            if os.path.exists(f): parts += [np.load(f)] * copies
u = np.sort(np.concatenate(parts)); print('union', len(u), 'states', s.dim, 'largest difference of the sorted spectra', abs(u - full).max() if len(u) == len(full) else 'DIFFERENT NUMBER')
