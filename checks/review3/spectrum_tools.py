import numpy as np
def singlets(sec):
    s = np.ones(sec.dim)
    for d in range(sec.n):
        q = (sec.states >> (2 * d)) & 3; s *= np.where(q == 2, 2**-.5, np.where(q == 1, -2**-.5, 0))
    return s
def apply(sec, parts, pairs, Vs, Qs, X):
    Y = np.zeros_like(X)
    for B, t in parts:
        i = t.ravel(); Y[i] += (B @ X[i].reshape(len(t), -1)).reshape(len(i), -1)
    m = X.shape[1]; f = np.zeros((65536, m)); f[sec.states] = X; f3 = f.reshape(256, 256, m)
    right = lambda M, h: np.moveaxis(np.tensordot(M, h, (1, 1)), 0, 1)
    left = lambda M, h: np.tensordot(M, h, (1, 0))
    if pairs:
        a = left(Vs, f3); b = right(Vs, f3); c = right(Vs, a); qa = [left(q, f3) for q in Qs]; qb = [right(q, f3) for q in Qs]
    for w, (PP, PQ, QP, QQ) in pairs:
        out = left(Vs.T, right(Vs.T, (PP @ c.reshape(529, m)).reshape(23, 23, m)))
        for k in range(3):
            out = out + left(Vs.T @ PQ[k] @ Vs, qb[k]) + right(Vs.T @ QP[k] @ Vs, qa[k]) + sum(QQ[j, k] * left(Qs[j], qb[k]) for j in range(3))
        Y += w * out.reshape(65536, m)[sec.states]
    return Y
