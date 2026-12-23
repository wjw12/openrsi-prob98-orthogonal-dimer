# lowest true eigenvalues of the package's own block matrices (2D), to be compared with the separate spin-basis calculation
import sys, time, numpy as np
sys.path.insert(0, 'single_layer'); import check as C
np.seterr(all='ignore')
from scipy.linalg import eigh
P = C.Parameters('single_layer'); t0 = time.time()
class R(C.Report):
    def block(s, cluster, name, copies, A, build, operator, basis):
        n = len(A); s.total[cluster] += copies * n; s.count[cluster] += 1; s.low[cluster] = 0; s.largest[cluster] = max(s.largest[cluster], n)
        if n > LIMIT: return
        w = eigh(np.tril(A) + np.tril(A, -1).T, eigvals_only=True, subset_by_index=(0, min(3, n - 1))) if n > 1 else A[0]
        if cluster != 'L3_2D' or n > 1000: print(f'[{time.time() - t0:.0f} s] {cluster} {name} {n}', w, flush=True)
        s.true = min(getattr(s, 'true', 9), w[0])
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
name = sys.argv[1]; r = R(P); C.check_reflections(name, '2D')
{'L2_H': C.run_L2, 'L1': C.run_L1, 'L3_2D': C.run_L3}[name](name, P, r)
print(name, 'lowest eigenvalue of all blocks up to the limit', r.true, ' states', dict(r.total), 4**{'L2_H': 8, 'L1': 9, 'L3_2D': 16}[name])
