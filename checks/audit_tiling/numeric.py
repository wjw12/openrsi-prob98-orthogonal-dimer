"""Numeric checks with explicit matrices.
run(): both sides of the identity in a random complex product state of dimers on the periodic (6,6,4) box.
cpp(): this file's cluster operators against matrix-vector products written by harness.cpp (the C++ code itself)."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import os
from collections import defaultdict
from itertools import product
import warnings
import numpy as np
import clusters as C
warnings.filterwarnings('ignore', message='.*encountered in matmul')   # spurious with Accelerate

D = '../' if os.path.exists('../rdm23_basis.bin') else './'
G, H_ = 0.63, 0.09
d, NQ = 23, 3
SUB = {6: [0,1,2,6,7,8], 5: [0,1,6,7,8]}
SPIN = np.array([0]*6 + [1]*12 + [2]*5)
V = np.fromfile(D + 'rdm23_basis.bin').reshape(d, 256)
BITS = lambda n: (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
SZ = np.array([int(BITS(8)[np.argmax(abs(v))].sum()) - 4 for v in V])

sx, sy, sz_ = np.array([[0,1],[1,0]])/2, np.array([[0,1j],[-1j,0]])/2, np.diag([-.5,.5])   # index 1 = up
def spin_ops(n):
    return [[np.kron(np.kron(np.eye(1 << (n-1-k)), s), np.eye(1 << k)) for s in (sx, sy, sz_)] for k in range(n)]
S8 = spin_ops(8)
S2 = sum((sum(S8[k][m] for k in range(8)) @ sum(S8[k][m] for k in range(8))) for m in range(3)).real
w, U = np.linalg.eigh(S2)
PFULL = [U[:, m] @ U[:, m].T for m in (abs(w) < .1, abs(w-2) < .1, w > 3)]
QC = [PFULL[q] - V[SPIN == q].T @ V[SPIN == q] for q in range(NQ)]

def perm_index(F, nd):
    """idx[s] = value of the spin configuration s of dimers 0..nd-1, read in the slots of frame F."""
    b = BITS(2*nd); out = np.zeros(1 << (2*nd), int)
    for k, (dim, f) in enumerate(F): out += b[:, 2*dim + f] << (2*k)
    for k, (dim, f) in enumerate(F): out += b[:, 2*dim + 1 - f] << (2*k + 1)
    return out
P90 = [perm_index(C.rot(((0,0),(1,0),(2,0),(3,0)), r), 4) for r in range(4)]
PMX = perm_index(((2,0),(1,1),(0,0),(5,1),(4,0),(3,1)), 6)
R = [V[:, P90[r]] @ V.T for r in range(4)]                             # <a|rotation by r|b>, X on r90^r(F) -> R^T X R
RQ = lambda r: np.kron(R[r], R[r])
SG = {k: np.diag(R[1])[SUB[k]].round() for k in SUB}

# ---------------- parameters ----------------
class Pair:                                                            # PP, PQ[q], QQ[q,q'] ; ds = 23, 6 or 5
    def __init__(s, PP, PQ, QQ): s.PP, s.PQ, s.QQ, s.ds = PP, PQ, QQ, len(PQ[0])

sym = lambda M: (M + M.T) / 2
def avg(M, reps): return sum(P @ M @ P.T for P in reps) / len(reps)

def own_random(seed=1):
    """Random operators with only the lattice symmetries assumed in verify_tiling_full.generators."""
    r = np.random.default_rng(seed); rs = lambda n: sym(r.normal(size=(n, n)))
    p = {}
    pl = lambda X, k: X[np.ix_(P90[k], P90[k])]
    X = rs(256); p['O4'] = X - sum(pl(X, k) for k in range(4))/4
    X = rs(256); p['O4R'] = X - sum(pl(X, k) for k in range(4))/4
    for n in ('WP', 'WC'): X = rs(256); p[n] = sum(pl(X, k) for k in range(4))/4
    X = rs(256); p['WB'] = (X + pl(X, 2))/2
    p['WV'] = rs(256)
    for n in ('O6', 'W6'): X = rs(4096); p[n] = (X + X[np.ix_(PMX, PMX)])/2
    SW = lambda n: np.eye(n*n).reshape(n, n, n*n).transpose(1, 0, 2).reshape(n*n, n*n)
    I = np.eye(d*d); S180 = SW(d) @ RQ(2)
    qq = lambda: sym(r.normal(size=(3, 3)))
    for n in ('MH2D', 'MH3D'): p[n] = Pair(avg(rs(d*d), [I, S180]), [rs(d) for _ in range(3)], qq())
    X = avg(rs(d*d), [I, SW(d)]); p['MV'] = Pair(avg(X, [np.kron(R[k], R[-k % 4]) for k in range(4)]), [avg(rs(d), R) for _ in range(3)], qq())
    for n, k in (('U2D', 6), ('UH3D', 5), ('UV3D', 5)):
        g, g2 = np.diag(SG[k]), np.diag(np.kron(SG[k], SG[k])); X = avg(rs(k*k), [np.eye(k*k), SW(k)])
        if n == 'UV3D': X = avg(X, [np.eye(k*k), g2])
        p[n] = Pair(X, [avg(rs(k), [np.eye(k), g]) if k == 5 else rs(k) for _ in range(3)], qq())
    for n, k in (('W42D', 6), ('W4H3D', 5), ('W4V3D', 5)):
        X = rs(k**4)
        s4 = np.einsum('a,b,c,d->abcd', *[SG[k]]*4).ravel(); idx = np.arange(k**4).reshape((k,)*4)
        def conj(X, pm, s):                                            # W[b,b'] -> s(b)s(b') W[b.pm, b'.pm]
            j = idx.transpose(np.argsort(pm)).ravel(); X = X[np.ix_(j, j)]
            return X * np.outer(s4, s4) if s else X
        if n == 'W4V3D': X = (X + conj(X, (1,0,3,2), 0))/2; X = (X + conj(X, (2,3,0,1), 1))/2
        else:
            Y = conj(X, (1,3,0,2), 1); Z = conj(Y, (1,3,0,2), 1); X = (X + Y + Z + conj(Z, (1,3,0,2), 1))/4
            X = (X + conj(X, (1,0,3,2), 0))/2
        p[n] = X
    p.update(cv0=.21, alpha=.37, ct1=-.13, ct2=.29)
    return p

NW = {6: 0, 5: 0}
def load_theta(path, w4path):
    """Parameters in the layout of lines 1797-1815; W4 blocks come from expand_sz of the C++ code."""
    x = np.fromfile(path)[4:]; p = {}; o = 0
    def take(n):
        nonlocal o; o += n; return x[o-n:o]
    for n in ('O4', 'O4od', 'WP', 'WB', 'O4R', 'WC'): p[n] = take(65536).reshape(256, 256)
    def pair(k, s=1.):
        PP = s*take(k**4).reshape(k*k, k*k); PQ = [s*take(k*k).reshape(k, k) for _ in range(3)]; q = s*take(6)
        return Pair(PP, PQ, np.array([[q[0],q[1],q[2]],[q[1],q[3],q[4]],[q[2],q[4],q[5]]]))
    for n in ('MH2D', 'MH3D', 'MV'): p[n] = pair(d)
    pc = BITS(12).sum(1)
    for n in ('O6', 'W6'):
        M = np.zeros((4096, 4096))
        for k in range(13): s = np.where(pc == k)[0]; M[np.ix_(s, s)] = take(len(s)**2).reshape(len(s), len(s))
        p[n] = M
    p['cv0'], p['alpha'] = .25*take(1)[0], .5*take(1)[0]
    p['WV'] = take(65536).reshape(256, 256); p['ct1'], p['ct2'] = .25*take(1)[0], .25*take(1)[0]
    y = np.fromfile(w4path); m = 0; blocks = {}
    for n, k in (('W42D', 6), ('W4H3D', 5), ('W4V3D', 5)):
        s = SZ[SUB[k]]; tot = np.add.outer(np.add.outer(np.add.outer(s, s), s), s).ravel(); M = np.zeros((k**4, k**4))
        for j in range(-4, 5):
            i = np.where(tot == j)[0]; M[np.ix_(i, i)] = y[m:m+len(i)**2].reshape(len(i), len(i)); m += len(i)**2
        blocks[n] = M
    assert m == len(y)
    n6 = len(x) - o - (1296+108+6) - 2*(625+75+6); n6 = [(a, b) for a, b in [w4_counts()] if a + 2*b == n6][0]
    take(n6[0]); p['U2D'] = pair(6, 2.); p['UH3D'] = pair(5, 2.); p['UV3D'] = pair(5, 2.); take(2*n6[1]); assert o == len(x)
    p.update(blocks); return p

def w4_counts():
    out = []
    for k in (6, 5):
        s = SZ[SUB[k]]; t = np.add.outer(np.add.outer(np.add.outer(s, s), s), s).ravel()
        n = [int((t == j).sum()) for j in range(6)]; out.append(sum((n[S]-n[S+1])**2 for S in range(5)))
    return tuple(out)

def symmetry_residuals(p):
    pl = lambda X, k: X[np.ix_(P90[k], P90[k])]; m = lambda X: float(abs(X).max())
    SW = np.eye(d*d).reshape(d, d, d*d).transpose(1, 0, 2).reshape(d*d, d*d); S180 = SW @ RQ(2); c = lambda X, P: P @ X @ P.T
    out = {'O4 traceless': m(sum(pl(p['O4'], k) for k in range(4))), 'O4R traceless': m(sum(pl(p['O4R'], k) for k in range(4))),
           'O4ev-O4od': m(p['O4'] - p['O4od'])}
    for n, k in (('WP', 1), ('WC', 1), ('WB', 2)): out[n] = m(pl(p[n], k) - p[n])
    for n in ('O6', 'W6'): out[n] = m(p[n][np.ix_(PMX, PMX)] - p[n])
    for n in ('MH2D', 'MH3D'): out[n] = m(c(p[n].PP, S180) - p[n].PP)
    out['MV'] = max(m(c(p['MV'].PP, SW) - p['MV'].PP), m(c(p['MV'].PP, np.kron(R[1], R[3])) - p['MV'].PP), *[m(c(q, R[1]) - q) for q in p['MV'].PQ])
    for n, k in (('U2D', 6), ('UH3D', 5), ('UV3D', 5)):
        T = p[n].PP.reshape((k,)*4); g = np.kron(SG[k], SG[k])
        out[n] = m(T - T.transpose(1, 0, 3, 2))
        if n == 'UV3D': out[n] = max(out[n], m(p[n].PP * np.outer(g, g) - p[n].PP))
        if k == 5: out[n + ' PQ'] = max(m(q * np.outer(SG[k], SG[k]) - q) for q in p[n].PQ)
    for n, k in (('W42D', 6), ('W4H3D', 5), ('W4V3D', 5)):
        s4 = np.einsum('a,b,c,d->abcd', *[SG[k]]*4).ravel(); idx = np.arange(k**4).reshape((k,)*4); r = 0
        for pm, s in (((1,0,3,2), 0), ((2,3,0,1), 1) if n == 'W4V3D' else ((1,3,0,2), 1)):
            j = idx.transpose(np.argsort(pm)).ravel(); r = max(r, m(p[n][np.ix_(j, j)] * (np.outer(s4, s4) if s else 1) - p[n]))
        out[n] = r
    def su2(X, gens): return max(m(X @ g - g @ X) for g in gens)
    lad = lambda n: [sum(np.kron(np.kron(np.eye(1 << (n-1-k)), s), np.eye(1 << k)) for k in range(n)) for s in ((sx - 1j*sy).real, sz_)]
    L8 = lad(8); L23 = [V @ g @ V.T for g in L8]; two = lambda g: np.kron(g, np.eye(len(g))) + np.kron(np.eye(len(g)), g)
    out['SU(2): one-plaquette'] = max(su2(p[n], L8) for n in ('O4','O4R','WP','WC','WB','WV'))
    out['SU(2): pair'] = max(su2(p[n].PP, [two(g[np.ix_(b, b)]) for g in L23]) for n, b in (('MH2D',range(d)),('MH3D',range(d)),('MV',range(d)),('U2D',SUB[6]),('UH3D',SUB[5]),('UV3D',SUB[5])))
    out['SU(2): W4'] = max(su2(p[n], [two(two(g[np.ix_(b, b)])) for g in L23]) for n, b in (('W42D',SUB[6]),('W4H3D',SUB[5]),('W4V3D',SUB[5])))
    out['asymmetry'] = max(m(p[n] - p[n].T) for n in ('O4','O4R','WP','WC','WB','WV','O6','W6','W42D','W4H3D','W4V3D'))
    out['R90 on 6-state subspace not diagonal'] = m(R[1][np.ix_(SUB[6], range(d))] - np.diag(np.diag(R[1]))[SUB[6]])
    return out

# ---------------- operators used by both checks ----------------
def pair_blocks(p, op, var):
    """(PP, PQ, QP, QQ) in the 23-state basis, or in the 6/5-state subspace for U operators inside L4."""
    X = p[op]
    if var == 'M' and X.ds < d:                                        # add_U_to_M, lines 1940-1972
        s = SUB[X.ds]; out = [k for k in range(d) if k not in s]; PP = np.zeros((d,)*4); T = X.PP.reshape((X.ds,)*4)
        PP[np.ix_(s, s, s, s)] = T
        for b in out:
            q = X.PQ[SPIN[b]]
            PP[np.ix_(s, [b], s, [b])] += q[:, None, :, None]; PP[np.ix_([b], s, [b], s)] += q[None, :, None, :]
            for a in out: PP[a, b, a, b] += X.QQ[SPIN[a], SPIN[b]]
        PQ = []
        for q in range(NQ):
            M = np.zeros((d, d)); M[np.ix_(s, s)] = X.PQ[q]
            for a in out: M[a, a] += X.QQ[SPIN[a], q]
            PQ.append(M)
        PP = PP.reshape(d*d, d*d); QQ = X.QQ
    else: PP, PQ, QQ = X.PP, X.PQ, X.QQ
    if len(PQ[0]) < d:
        if var == 'sgn':
            g = SG[X.ds]; g2 = np.kron(g, g); PP = PP * np.outer(g2, g2)
            if op == 'U2D': PQ = [q * np.outer(g, g) for q in PQ]       # line 3346; UH3D blocks are used unrotated (3720)
        return PP, PQ, PQ, QQ
    QP = PQ if op in ('MV', 'UV3D') else [R[2] @ q @ R[2].T for q in PQ]
    if var in ('RMRt', 'RtMR'):
        T = R[1] if var == 'RMRt' else R[1].T; T2 = np.kron(T, T)
        PP = T2 @ PP @ T2.T; PQ = [T @ q @ T.T for q in PQ]; QP = [T @ q @ T.T for q in QP]
    return PP, PQ, QP, QQ

def w4_matrix(p, op, var):
    k = 6 if op == 'W42D' else 5
    if var == 'id': return p[op]
    s = np.einsum('a,b,c,d->abcd', *[SG[k]]*4).ravel(); return p[op] * np.outer(s, s)

def symbol(p, s): return {'1': 1., 'g': G, 'h': H_, 'alpha*h': p['alpha']*H_, 'cv0': p['cv0'], 'ct1': p['ct1'], 'ct2': p['ct2']}[s]

# ---------------- product-state test ----------------
def tiling(p, L=(6,6,4), seed=5, terms=C.local_terms, l32d_down=True):
    r = np.random.default_rng(seed); phi = {}
    for s in product(*map(range, L)):
        v = r.normal(size=4) + 1j*r.normal(size=4); phi[s] = v / np.linalg.norm(v)
    so = spin_ops(2); T4 = [so[0][m] + so[1][m] for m in range(3)]; PT4 = sum(so[0][m] @ so[1][m] for m in range(3)).real + .75*np.eye(4)
    ev = lambda O, s: float((phi[s].conj() @ O @ phi[s]).real)
    sv = {(s, a): np.array([ev(so[a][m], s) for m in range(3)]) for s in phi for a in (0, 1)}
    pt = {s: ev(PT4, s) for s in phi}
    W = lambda P: tuple(c % l for c, l in zip(P, L)); fr = {}
    def psi(F, n=4):
        F = tuple((W(s), f) for s, f in F)
        if F not in fr:
            v = np.ones(1)
            for s, f in F: v = np.kron(phi[s][[0, 2, 1, 3]] if f else phi[s], v)
            fr[F] = v
        return fr[F]
    cache23 = {}
    def rdm(F):                                                        # 23 amplitudes and weights outside them
        x = psi(F); k = id(x)
        if k not in cache23: cache23[k] = (V @ x, np.array([(x.conj() @ Q @ x).real for Q in QC]))
        return cache23[k]
    jobs, E = defaultdict(list), defaultdict(lambda: [0., 0.])
    def put(name, v): E[name][0] += v; E[name][1] += abs(v)
    for cl in C.WEIGHT:
        tt = terms(cl)
        for a in phi:
            for s in range(C.ORIENT[cl]):
                loc = C.placement(cl, a, s, l32d_down)
                for co, sy, op, var, supp in tt:
                    P = C.place(supp, op, loc); c = float(C.WEIGHT[cl]*co) * symbol(p, sy)
                    if op == 'PT': put('PT*'+sy, c*pt[W(P)])
                    elif op == 'TT': i, j = map(W, P); put('TT*'+sy, c*float((sv[i,0]+sv[i,1]) @ (sv[j,0]+sv[j,1])))
                    elif op == 'HTRI':
                        b = lambda k: sv[W(P[k//2][0]), (k & 1) ^ P[k//2][1]]
                        put('HTRI', c*.125*sum(float(b(i) @ b(j)) for i, j in C.HTRI))
                    else: jobs[op, var].append((c, P))
    for (op, var), js in jobs.items():
        c = np.array([j[0] for j in js]); Ps = [j[1] for j in js]
        if op in ('O4','O4R','WP','WB','WC','WV'):
            X = p[op][np.ix_(P90[var], P90[var])]; F = [P[0] for P in Ps] if op == 'WV' else Ps
            Y = np.array([psi(f) for f in F]); v = np.einsum('ni,ni->n', Y.conj(), Y @ X).real
            if op == 'WV': v = v * np.array([pt[W(P[1])] for P in Ps])
        elif op in ('O6', 'W6'):
            Y = np.array([psi(P) for P in Ps]); v = np.einsum('ni,ni->n', Y.conj(), Y @ p[op]).real
        elif op[0] in 'MU':
            PP, PQ, QP, QQ = pair_blocks(p, op, var); k = len(PQ[0]); v = np.zeros(len(js))
            rd = [[rdm(F) for F in P] for P in Ps]
            if k < d:                                                  # subspace amplitudes, complement weights by spin class
                s, o = SUB[k], [i for i in range(d) if i not in SUB[k]]
                cut = lambda t: (t[0][s], t[1] + np.array([(abs(t[0][[i for i in o if SPIN[i] == q]])**2).sum() for q in range(NQ)]))
                rd = [[cut(t) for t in P] for P in rd]
            A, B = (np.array([P[j][0] for P in rd]) for j in (0, 1)); qa, qb = (np.array([P[j][1] for P in rd]) for j in (0, 1))
            Y = np.einsum('na,nb->nab', A, B).reshape(len(js), -1); v = np.einsum('ni,ni->n', Y.conj(), Y @ PP).real
            for q in range(NQ):
                v += np.einsum('na,ab,nb->n', A.conj(), PQ[q], A).real*qb[:, q] + qa[:, q]*np.einsum('na,ab,nb->n', B.conj(), QP[q], B).real
            v += np.einsum('na,ab,nb->n', qa, QQ, qb)
        else:
            X = w4_matrix(p, op, var); s = SUB[6 if op == 'W42D' else 5]
            Y = np.array([np.einsum('a,b,c,d->abcd', *[rdm(F)[0][s] for F in P]).ravel() for P in Ps])
            v = np.einsum('ni,ni->n', Y.conj(), Y @ X).real
        E[op][0] += float(c @ v); E[op][1] += float(abs(c*v).sum())
    EH = [0., 0., 0.]
    for i in phi:
        EH[0] += pt[i]
        for e, o in (((1,0,0), 0), ((0,1,0), 1)):
            j = W(C.add(i, e)); t, a, u = (i, 1, j) if C.parity(i) == o else (j, 0, i)
            EH[1] += G*float(sv[t, a] @ (sv[u, 0] + sv[u, 1]))
        k = W(C.add(i, (0,0,1))); EH[2] += H_*float((sv[i,0]+sv[i,1]) @ (sv[k,0]+sv[k,1]))
    return E, EH

def report(p, tag, **kw):
    E, EH = tiling(p, **kw)
    print(f'-- {tag}: <cluster sum> = {sum(v[0] for v in E.values()):.12f}, <H> = {sum(EH):.12f}, difference = {sum(v[0] for v in E.values()) - sum(EH):.2e}')
    tgt = {'PT*1': EH[0], 'HTRI': EH[1], 'TT*h': EH[2]}
    for n in sorted(E): print(f'   {n:11s} residual {E[n][0]-tgt.get(n, 0.):9.1e}   (sum of |terms| {E[n][1]:.2e})')
    assert all(abs(E[n][0]-tgt.get(n, 0.)) < 1e-12*max(1e-300, E[n][1])*10 for n in E)

def basis_errors():
    """Floating-point defects of rdm23_basis.bin in the properties that the identity needs."""
    m = lambda X: float(abs(X).max()); r = np.round(np.diag(R[1])[SUB[6]])
    return {'V V^T - 1': m(V @ V.T - np.eye(d)), 'rotation leaves span(V)': m(V[:, P90[1]] - R[1] @ V),
            'R90 = diag(1,1,-1,-1,-1,-1) on the 6 states': m(V[SUB[6]][:, P90[1]] - r[:, None]*V[SUB[6]]), 'signs': r.astype(int).tolist(),
            'S^2 on V': m(V @ S2 - np.array([0,2,6])[SPIN][:, None]*V), 'state 0 = dimer singlets': 1 - abs(V[0] @ singlets())}

def singlets():
    v = np.ones(1)
    for _ in range(4): v = np.kron(np.array([0,1,-1,0])/2**.5, v)
    return v

def controls(p):
    """The product-state test must see each wrong rotation (relative residual of order 1)."""
    for cl, op, a, b in (('L33D','MH3D','RtMR','RMRt'), ('L32D','MH2D','RMRt','RtMR'), ('L43D','UH3D','sgn','id'), ('L42D','U2D','sgn','id'), ('L43D','W4H3D','sgn','id'), ('L43D','W4V3D','sgn','id')):
        f = lambda c: [(w, y, o, b if c == cl and o == op and v == a else v, s) for w, y, o, v, s in C.local_terms(c) if o == op]
        E = tiling(p, terms=f)[0][op]; print(f'   {cl} {op} {a}->{b}: relative residual {abs(E[0])/E[1]:.1e}')

def run(theta=None):
    print('basis:', basis_errors())
    print('== Random complex product state on the periodic (6,6,4) box, dense operators ==')
    p = own_random(); report(p, 'random parameters with only the assumed lattice symmetries')
    print('-- deliberately wrong rotations:'); controls(p)
    if theta:
        p = load_theta(theta, os.path.join(os.path.dirname(theta) or '.', 'w4.bin'))
        print('symmetry residuals of the parameter file:', ', '.join(f'{k} {v:.0e}' for k, v in symmetry_residuals(p).items()))
        report(p, theta)


# ---------------- comparison with the compiled C++ operators ----------------
def apply_plaq(X, F, x, nd):
    """X on the slots of F, identity elsewhere; x has the spin configuration on axis 0."""
    k = len(F); bits = [2*dm + (f ^ b) for dm, f in F for b in (0, 1)]; rest = [b for b in range(2*nd) if b not in bits]
    pos = lambda bs: (BITS(len(bs)) << np.array(bs)).sum(1) if bs else np.zeros(1, int)
    idx = pos(bits)[:, None] + pos(rest)[None, :]
    y = np.zeros_like(x); t = x[idx].reshape(len(idx), -1); y[idx] = (X @ t).reshape(idx.shape + x.shape[1:]); return y

SO2 = spin_ops(2); T4 = [SO2[0][m] + SO2[1][m] for m in range(3)]
SSd = sum(SO2[0][m] @ SO2[1][m] for m in range(3)).real; PT4 = SSd + .75*np.eye(4)
TTd = sum(np.kron(T4[m], T4[m]) for m in range(3)).real
HTRI256 = .125*sum(sum(S8[a][m] @ S8[b][m] for m in range(3)) for a, b in C.HTRI).real

def pair_apply(p, op, var, Y):
    """Pair operator on Y[a, b] of two complete plaquettes (256 x 256)."""
    PP, PQ, QP, QQ = pair_blocks(p, op, var); VY, YV = V @ Y, Y @ V.T
    out = V.T @ (PP @ (VY @ V.T).ravel()).reshape(d, d) @ V
    for q in range(NQ):
        out += V.T @ PQ[q] @ VY @ QC[q] + QC[q] @ YV @ QP[q].T @ V
        for r in range(NQ): out += QQ[q, r] * QC[q] @ Y @ QC[r]
    return out

def dimer_cluster(p, cl, x, Se=None, nud=None):
    """x: (4^dimers,) or (4^9, 2 Se + 1) for L1, whose last axis is the multiplet of T_above + T_below."""
    nd = 8 if cl != 'L1' else 9; y = np.zeros_like(x)
    if cl == 'L1':
        m = np.arange(-Se, Se + 1); Sp = np.diag(np.sqrt(Se*(Se+1) - m[:-1]*(m[:-1]+1.)), -1)
        Env = [(Sp + Sp.T)/2, (Sp - Sp.T)/2j, np.diag(m*1.)]
    for co, sy, op, var, supp in C.local_terms(cl):
        c = float(co)*symbol(p, sy)
        if op == 'PT': y += c/2*nud*x if supp in (9, 10) else c*apply_plaq(PT4, ((supp, 0),), x, nd)
        elif op == 'TT':
            if cl == 'L1':
                if supp[1] == 9: y += c*sum(apply_plaq(T4[k], ((supp[0], 0),), x.astype(complex), nd) @ Env[k].T for k in range(3)).real
            else: y += c*apply_plaq(TTd, ((supp[0], 0), (supp[1], 0)), x, nd)
        elif op == 'HTRI': y += c*apply_plaq(HTRI256, supp, x, nd)
        elif op == 'WV':
            X = p[op][np.ix_(P90[var], P90[var])]
            y += c/2*nud*apply_plaq(X, supp[0], x, nd) if cl == 'L1' else c*apply_plaq(X, supp[0], apply_plaq(PT4, ((supp[1], 0),), x, nd), nd)
        elif op in ('O4','O4R','WP','WB','WC'): y += c*apply_plaq(p[op][np.ix_(P90[var], P90[var])], supp, x, nd)
        elif op in ('O6', 'W6'): y += c*apply_plaq(p[op], supp, x, nd)
        else: y += c*pair_apply(p, op, 'M', x.reshape(256, 256).T).T.ravel()
    return y

def plaq_cluster(p, cl, x, out):
    """x: tensor over the plaquettes not in `out`; out[site] = spin class of the state outside the subspace."""
    n = C.SIZE[cl]; act = [s for s in range(n) if s not in out]; ax = {s: i for i, s in enumerate(act)}; k = x.shape[0] if act else 1
    y = np.zeros_like(x)
    def one(M, s): return np.moveaxis(np.tensordot(M, x, (1, ax[s])), 0, ax[s])
    for co, sy, op, var, supp in C.local_terms(cl):
        c = float(co)
        if len(supp) == 2:
            PP, PQ, QP, QQ = pair_blocks(p, op, var); u, v = supp
            if u in out and v in out: y += c*QQ[out[u], out[v]]*x
            elif v in out: y += c*one(PQ[out[v]], u)
            elif u in out: y += c*one(QP[out[u]], v)
            else: y += c*np.moveaxis(np.tensordot(PP.reshape((k,)*4), x, ((2, 3), (ax[u], ax[v]))), (0, 1), (ax[u], ax[v]))
        elif not any(s in out for s in supp):
            X = w4_matrix(p, op, var); a = [ax[s] for s in supp]; ds = 6 if op == 'W42D' else 5
            full = SUB[ds] if k == d else list(range(ds))
            ix = np.ix_(*[full if i in a else range(x.shape[i]) for i in range(x.ndim)])
            y[ix] += c*np.moveaxis(np.tensordot(X.reshape((ds,)*8), x[ix], ((4,5,6,7), a)), (0,1,2,3), a)
    return y

DS = dict(L32D=23, L33D=23, L42D=6, L43D=5)
def sz0(cl, n):
    s = SZ if DS[cl] == 23 else SZ[SUB[DS[cl]]]; t = np.zeros(1, int)
    for _ in range(n): t = np.add.outer(t, s).ravel()
    return np.where(t == 0)[0]

def sector_matrix(p, cl, out, full=False):
    n = C.SIZE[cl] - len(out); k = DS[cl]
    if n == 0: return plaq_cluster(p, cl, np.ones(()), out).reshape(1, 1)
    j = np.arange(k**n) if full else sz0(cl, n)
    X = np.zeros((k**n, len(j))); X[j, np.arange(len(j))] = 1
    return plaq_cluster(p, cl, X.reshape((k,)*n + (len(j),)), out).reshape(k**n, len(j))[j]

def cpp(folder):
    p = load_theta(folder + '/theta.bin', folder + '/w4.bin'); buf = open(folder + '/matvec.bin', 'rb').read(); o = 0
    print(f"{'C++ operator':14s} {'dimension':>9s} {'max |C++ - this file|':>22s} {'max |H v|':>10s} {'v.H.v - g.theta - const (gradient)':>36s}")
    while o < len(buf):
        name = buf[o:o+32].split(b'\0')[0].decode(); n = int(np.frombuffer(buf, np.uint64, 1, o+32)[0]); e = np.frombuffer(buf, float, 2, o+40)
        x, y = np.frombuffer(buf, float, 2*n, o+56).reshape(2, n); o += 56 + 16*n; t = name.split('_'); const = 0.
        if t[0] == 'L1':
            Se, nud = int(t[1]), int(t[2]); X = np.zeros((1 << 18, 2*Se+1)); pc = BITS(18).sum(1); z = 0; pos = []
            for im in range(2*Se+1): s = np.where(pc == 9 - (im - Se))[0]; X[s, im] = x[z:z+len(s)]; pos.append(s); z += len(s)
            f = lambda q: np.concatenate([Y[s, im] for Y in [dimer_cluster(q, 'L1', X, Se, nud)] for im, s in enumerate(pos)])
            m = f(p); zero = {k: 0*v if not isinstance(v, Pair) else v for k, v in p.items()}; const = float(x @ f(zero))
        elif t[0] in ('L2V', 'L2H'):
            s = np.where(BITS(16).sum(1) == 8)[0]; X = np.zeros(65536); X[s] = x; m = dimer_cluster(p, t[0], X)[s]
        else:
            k = DS[t[0]]
            if t[1] == 'k0': out = {}
            elif t[0] == 'L42D': out = {int(t[2]): int(t[3])}
            elif t[0] == 'L43D': out = {K1MASK(folder): int(t[2])}
            else: out = {3: int(t[2])}
            N = C.SIZE[t[0]] - len(out); X = np.zeros(k**N); j = sz0(t[0], N); X[j] = x; m = plaq_cluster(p, t[0], X.reshape((k,)*N), out).ravel()[j]
        print(f'{name:14s} {n:9d} {abs(m-y).max():22.2e} {abs(y).max():10.2e} {e[0]-e[1]-const:36.2e}', flush=True)

def K1MASK(folder):
    m = {int(l.split()[1]) for l in open(folder + '/sectors.txt') if l.startswith('O1')}; assert len(m) == 1
    return m.pop().bit_length() - 1

def lowest(M): return float(np.linalg.eigvalsh(sym(M))[0])

def sectors(folder):
    """Every sector with two or more plaquettes outside the subspace: C++ numbers against this file, in the C++ loop order."""
    p = load_theta(folder + '/theta.bin', folder + '/w4.bin'); L = [l.split() for l in open(folder + '/sectors.txt')]
    S, tag = defaultdict(list), None
    for l in L:
        if l[0] == 'B': tag = l[1]
        if l[0] == 'S': S[tag].append(float(l[1]))
    R3 = range(3); low = {}
    def e(cl, out):
        k = cl, tuple(sorted(out.items()))
        if k not in low:
            if cl[:2] == 'L3' and len(out) == 2 and set(out) in ({1,2}, {0,3}):
                M = sector_matrix(p, cl, out, full=True)
            else: M = sector_matrix(p, cl, out)
            low[k] = lowest(M)
        return low[k]
    l3 = lambda cl: ([e(cl, {2:a, 3:b}) for a in R3 for b in R3 if b >= a] if cl == 'L32D' else
                     [e(cl, {2:a, 3:b}) for a in R3 for b in R3 if b >= a] + [e(cl, {1:a, 3:b}) for a in R3 for b in R3])
    diag = lambda cl: [e(cl, {1:a, 2:b}) for a in R3 for b in R3 if cl == 'L33D' or b >= a]
    rest = lambda cl: [e(cl, {1:a, 2:b, 3:c}) for a in R3 for b in R3 for c in R3] + [e(cl, dict(enumerate(q))) for q in product(R3, repeat=4)]
    mine = {cl: l3(cl) + diag(cl) + rest(cl) for cl in ('L32D', 'L33D')}
    perms = [(0,1,2,3,4,5), (2,1,0,5,4,3), (3,4,5,0,1,2), (5,4,3,2,1,0)]
    canon = lambda m: min(sum(1 << P[s] for s in range(6) if m >> s & 1) for P in perms)
    masks = list(dict.fromkeys(canon(m) for m in range(64) if bin(m).count('1') >= 2)); m6 = []
    for m in masks:
        o = [s for s in range(6) if m >> s & 1]
        for qc in range(3**len(o)):
            q = {s: qc // 3**i % 3 for i, s in enumerate(o)}
            if len(o) == 6 and not (q[0] <= q[1] <= q[2] and q[3] <= q[4] <= q[5]): continue
            m6.append(e('L42D', q))
    for tag, ref in (('2D', mine['L32D'] + m6), ('3D', mine['L33D'])):
        print(f'{tag}: {len(S[tag])} C++ sector minima, {len(ref)} here, max difference {np.abs(np.array(S[tag]) - ref).max():.1e}')
    err = [0., 0.]; cnt = [0, 0]
    for l in L:
        if l[0] in 'DQ' and len(l) > 3:
            out = {s: int(l[3+s]) for s in range(8) if l[3+s] != '-1'}; n = 8 - len(out)
            if l[0] == 'D':
                if n == 4 or cnt[0] % 7 == 0 or n == 0: err[0] = max(err[0], abs(lowest(sector_matrix(p, 'L43D', out)) - float(l[11]))); cnt[1] += 1
                cnt[0] += 1
            else:
                j = sz0('L43D', n); X = np.zeros(5**n); X[j] = np.sin(1. + .7*np.arange(len(j)))
                y = plaq_cluster(p, 'L43D', X.reshape((5,)*n), out).ravel()
                err[1] = max(err[1], abs(X @ y - float(l[11])), abs(y @ y - float(l[12])))
    print(f'L4_3D k>=4: {cnt[1]} of {cnt[0]} sectors compared, max difference {err[0]:.1e};  k=2,3: x.H.x and |H x|^2, max difference {err[1]:.1e}')
    print('gradient of the sector cuts: max |eval - g.theta| =', f"{max(abs(float(l[2]) - float(l[3])) for l in L if l[0] == 'G'):.1e}")
    print('Sectors not enumerated in the C++ code (skipped by symmetry): distance to the nearest enumerated minimum')
    for cl, ref in (('L32D', mine['L32D']), ('L33D', mine['L33D']), ('L42D', m6)):
        n = C.SIZE[cl]; r = np.array(ref); worst = 0.; c = 0
        for m in range(1 << n):
            o = [s for s in range(n) if m >> s & 1]
            if len(o) < 2: continue
            for q in product(R3, repeat=len(o)): worst = max(worst, abs(r - e(cl, dict(zip(o, q)))).min()); c += 1
        print(f'   {cl}: {c} sectors in total, worst distance {worst:.1e}')
