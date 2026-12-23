# reads the matrices of the single-layer certificate with the package's reader; everything else is computed elsewhere
import sys, os, json, numpy as np
sys.path.insert(0, 'single_layer')
import check as C
P = C.Parameters('single_layer')
out = {}
for k, X in P.op.items():
    out[k] = C.full_matrix(X)
for k, (pp, pq, qp, qq) in P.pairs.items():
    out[k + '_PP'] = C.full_matrix(pp)
    for c in range(3):
        out[f'{k}_PQ{c}'] = C.full_matrix(pq[c]); out[f'{k}_QP{c}'] = C.full_matrix(qp[c])
    out[k + '_QQ'] = qq
out['V'] = P.V
np.savez('ops2d.npz', **out)
print({k: v.shape for k, v in out.items()})
terms = {n: [[str(w), s, o, [list(x) for x in F]] for w, s, o, F in C.cluster_terms(n, '2D')] for n in ('L1', 'L2_H', 'L3_2D')}
json.dump(terms, open('terms2d.json', 'w'))
for n in terms:
    print(n)
    for t in terms[n]: print('  ', t)
