"""L3 clusters, own code: lowest eigenvalue in the S^z = 0 space (contains every spin) for every label retained / outside of class c. No use of reflections or spin."""
import sys
from sector import *
from scipy.sparse.linalg import eigsh, LinearOperator
name = sys.argv[1]
FR = lambda q: tuple((4 * q + i, 0) for i in range(4))
def as_plaquette(F):
    for q in range(4):
        for k in range(4):
            if turn_frame(FR(q), k) == F: return q, k
edges = []
for w, sc, op, F in CL[name]['terms']:
    F = tuple(tuple(x) for x in F); (u, k), (v, l) = as_plaquette(F[:4]), as_plaquette(F[4:])
    PP, PQ, QP, QQ = pair_parts(op); a, b = turn23(k), turn23(l); ab = np.kron(a, b)
    # rows of the turned states: |y>_turned = sum_x R[y, x] |x>
    edges.append((u, v, w, ab.T @ PP @ ab, [a.T @ x @ a for x in PQ], [b.T @ x @ b for x in QP], QQ))
low = {}
t0 = time.time()
m23 = np.concatenate([np.arange(-j, j + 1) for j in PSPINS])
total = 0; cnt = [6, 6 + 0, 0]
size = [14 - 6, 28 * 3 - 12, 256 - 14 - 84 - 5]
for lab in sorted(product((None, 0, 1, 2), repeat=4), key=lambda t: sum(x is not None for x in t)):
    act = [q for q in range(4) if lab[q] is None]; const = 0.0
    s = Sector([m23] * len(act), 0) if act else None
    for u, v, w, PP, PQ, QP, QQ in edges:
        if u in act and v in act: s.add(w * PP, (act.index(u), act.index(v)))
        elif u in act: s.add(w * PQ[lab[v]], (act.index(u),))
        elif v in act: s.add(w * QP[lab[u]], (act.index(v),))
        else: const += w * QQ[lab[u], lab[v]]
    total += 23 ** len(act) * int(np.prod([size[x] for x in lab if x is not None]))
    if not act: low[lab] = const; continue
    if s.dim <= 1200:
        e = eigvalsh(s.apply(np.eye(s.dim)))[:4] + const
    else:
        f = lambda x: s.apply(x.reshape(-1, 1)).ravel()
        if len(act) == 4:   # put the product of singlets at energy 1
            assert s.st[0] == 0 and np.abs(f(np.eye(1, s.dim)[0])).max() < 1e-15
            g = lambda x: f(x) + np.r_[x[0], np.zeros(s.dim - 1)]
        else: g = f
        e = np.sort(eigsh(LinearOperator((s.dim,) * 2, matvec=g, dtype=float), k=4, which='SA', ncv=60, tol=1e-9, maxiter=4000)[0]) + const
    low[lab] = e[0]
    if s.dim > 5000: print(name, lab, 'states', s.dim, 'lowest', e, f'{time.time()-t0:.0f} s', flush=True)
print(name, 'labels', len(low), 'states', total, 4**16, 'lowest of all', min(low.values()), min(low, key=low.get))
