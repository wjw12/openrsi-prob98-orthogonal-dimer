# usage: spectrum.py L2_H M | spectrum.py L1 inv(+1/-1) tr(+1/-1)
import sys, time
from full2d import *
from scipy.linalg import eigh, cholesky, LinAlgError
t0 = time.time(); name = sys.argv[1]; n = 8 if name == 'L2_H' else 9
W4 = np.kron(np.kron(W, W), np.kron(W, W)); Vs = V @ W4; Qs = [to_spin(q, 4) for q in Q]
def group(sec, gens):
    act = [(np.arange(sec.dim), np.ones(sec.dim))]
    for p, s, chi in gens:
        assert (p[p] == np.arange(sec.dim)).all() and (s * s[p] == 1).all()
        act += [(p[q], chi * v * s[q]) for q, v in act]
    return act
def isometry(sec, gens):
    """orthonormal basis of the vectors with the given signs"""
    act = group(sec, gens); a = np.arange(sec.dim)
    rep = np.min([q for q, _ in act], 0); r, first = np.unique(rep, return_inverse=True)
    P = sum(sparse.csr_matrix((v, (q, first[a])), (sec.dim, len(r))) @ sparse.identity(len(r)) * 0 for q, v in act) if False else None
    cols, rows, vals = [], [], []
    for q, v in act:   # image of the representative r under every group element
        rows.append(q[r]); cols.append(np.arange(len(r))); vals.append(v[r])
    P = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (sec.dim, len(r))).tocsc()
    nrm = np.sqrt(np.asarray(P.multiply(P).sum(0)).ravel()); keep = nrm > 1e-9
    P = P[:, keep] @ sparse.diags(1 / nrm[keep])
    return P
class Cluster:
    def __init__(s, name, sec):
        s.sec, s.parts, s.pair = sec, [], []
        for w, sc, op, F in terms[name]:
            c = float(Fr(w)) * (g if sc == 'g' else 1.)
            if op == 'MH2D': assert F == [[i, 0] for i in range(8)]; s.pair.append(c); continue
            M = op_matrix(op); k = {4: 1, 16: 2, 256: 4, 4096: 6}[len(M)]
            for w_, B, t in add_local(None, sec, c, to_spin(M, k), F): s.parts.append((c * B, t))
    def apply(s, X):
        Y = np.zeros_like(X)
        for B, t in s.parts:
            i = t.ravel(); Y[i] += (B @ X[i].reshape(len(t), -1)).reshape(len(i), -1)
        for c in s.pair:
            m = X.shape[1]; full = np.zeros((65536, m)); full[s.sec.states] = X
            f = full.reshape(256, 256 * m)
            def left(M, f): return M @ f                                     # on plaquette 1
            def right(M, h): return np.einsum('ab,ibm->iam', M, h, optimize=True)  # on plaquette 2
            h = (Vs @ f).reshape(23, 256, m); hh = right(Vs, h).reshape(529, m)
            z = right(Vs.T, (PP @ hh).reshape(23, 23, m)).reshape(23, -1); out = Vs.T @ z
            q2 = [right(q, f.reshape(256, 256, m)) for q in Qs]
            for k in range(3):
                a = Vs.T @ (PQ[k] @ (Vs @ q2[k].reshape(256, -1)))
                b = Qs[k] @ right(Vs.T, right(QP[k] @ Vs, f.reshape(256, 256, m))).reshape(256, -1)
                e = sum(QQ[j, k] * Qs[j] for j in range(3)) @ q2[k].reshape(256, -1)
                out += a + b + e
            Y += c * out.reshape(65536, m)[s.sec.states]
        return Y
def singlets(sec):
    v = np.zeros(sec.dim); a = sec.states; s = np.ones(sec.dim)
    for d in range(sec.n):
        q = (a >> (2 * d)) & 3; s *= np.where(q == 2, 2**-.5, np.where(q == 1, -2**-.5, 0))
    return s
if __name__ == '__main__':
    M = int(sys.argv[2]) if name == 'L2_H' else 0
    sec = Sector(n, n + M); C = Cluster(name, sec)
    rng = np.random.default_rng(3); x, y = rng.standard_normal((2, sec.dim, 1))
    print(name, 'dim', sec.dim, 'symmetric:', float(abs(x.T @ C.apply(y) - y.T @ C.apply(x)).item()))
    phi = singlets(sec) if M == 0 else None
    if M == 0: print('norm of Phi', phi @ phi, '  |H_c Phi| =', np.linalg.norm(C.apply(phi[:, None])))
    gens = []
    full = 4**n - 1
    if M == 0:
        p = sec.index[full ^ sec.states]
        chi = int(sys.argv[3]) if n == 9 else int(sys.argv[3])
        gens.append((p, np.ones(sec.dim), chi))
    if n == 9:   # point inversion about dimer 0: reverses the plane, exchanges the spins of every dimer
        co = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (-1, 1), (1, -1)]
        new = 0
        for d in range(9):
            q = (sec.states >> (2 * (8 - d))) & 3; q = ((q & 1) << 1) | (q >> 1)
            new = new + (q << (2 * (8 - co.index((-co[d][0], -co[d][1])))))
        gens.append((sec.index[new], np.ones(sec.dim), int(sys.argv[2])))
    for p, s, chi in gens: print('commutes with the symmetry:', np.abs(C.apply(s[:, None] * y[p]) - s[:, None] * C.apply(y)[p]).max())
    Pm = isometry(sec, gens) if gens else sparse.identity(sec.dim, format='csc')
    m = Pm.shape[1]; A = np.empty((m, m), order='F')
    for c in range(0, m, 256): A[:, c:c + 256] = Pm.T @ C.apply(np.asarray(Pm[:, c:c + 256].todense()))
    print('block', m, 'asymmetry', abs(A - A.T).max() if m < 13000 else '-', f'{time.time() - t0:.0f} s', flush=True)
    v = Pm.T @ phi if M == 0 else np.zeros(m)
    print('weight of Phi in the block', v @ v)
    A += np.outer(v, v)
    w = eigh(A, eigvals_only=True, overwrite_a=True, check_finite=False, driver='evd')
    print('lowest eigenvalues of H_c + |Phi><Phi| :', w[:8], ' largest', w[-1], f'{time.time() - t0:.0f} s')
