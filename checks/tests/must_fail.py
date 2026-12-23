"""Inputs that ../certificate/check.py must reject, with controls that must pass. Usage: must_fail.py folder [new]
With the argument new, only the tests of WVT, WS, the couplings and the shifts, which certify/tests/must_fail.py does not contain."""

import sys, os, numpy as np
from fractions import Fraction as Fr
from scipy.linalg import eigh
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'certificate'))
import check as K

np.seterr(all='ignore')

bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


def outcome(f):
    try:
        f()
        return 'accepted'
    except SystemExit as e:
        return str(e)


def cluster(name, P, shift=None):
    if shift is not None:
        P.shift = dict(P.shift, **{name: shift})
    return outcome(lambda: K.verify(name, P, K.Report(P)))


load = lambda: K.Parameters(sys.argv[1])
npload = K.np.load


def with_raw(change):
    """Outcome for L2_V if the arrays of parameters.npz are changed, and the distance of WVT and WS to their classes."""
    K.np.load = lambda path: change({k: v.copy() for k, v in npload(path).items()})
    err = []

    def run():
        P = load()
        err.extend(P.op[k].err for k in ('WVT', 'WS'))
        K.verify('L2_V', P, K.Report(P))

    try:
        r = outcome(run)
    except (KeyError, ValueError) as e:
        r = f'{type(e).__name__}: {e}'
    K.np.load = npload
    return r, 'distances ' + ', '.join(f'{x:.1e}' for x in err)


def coefficient(name, i, x):
    def change(raw):
        raw[name][i] += round(x * 2**48)
        return raw

    return change


def drop(name):
    def change(raw):
        del raw[name]
        return raw

    return change


def put(name, f):
    def change(raw):
        raw[name] = f(raw[name])
        return raw

    return change


def with_value(x):
    def f(a):
        a = a.astype(float)
        a[len(a) // 2] = x
        return a

    return f


def class_part(name, keep):
    """Adds 1e-4 times a random real symmetric spin-invariant matrix from which keep(X) selects a part outside the class."""

    def f(a):
        sites = (K.DIMER,) * (5 if name == 'WVT' else 4)
        B = K.coupled_basis(sites)
        X = K.zero_op(sites)
        for (J, M), u in B.items():
            r = np.random.default_rng(J).standard_normal((len(u),) * 2)
            X.mats[M] += u.T @ ((r + r.T) / 2 @ u)
        X.mats[0][0] = X.mats[0][:, 0] = 0
        X = keep(X)
        out = []
        for J in range(len(sites) + 1):
            p = B[J, J] @ X.mats[J] @ B[J, J].T
            out.append(p[np.tril_indices(len(p))])
        return a + np.round(1e-4 * np.concatenate(out) * 2**48).astype(np.int64)

    return put(name, f)


def even_under_reflection(X):
    Y = K.transform(X, K.slot_maps(X.sites, K.ODD['WS']))
    return K.Op(X.sites, {M: (m + Y.mats[M]) / 2 for M, m in X.mats.items()})


def scalar_on_e(X):
    """A x P_T with A = tr_e(X P_T) / 3."""
    a = np.einsum('iaja->ij', K.full_matrix(X).reshape(256, 4, 256, 4)[:, 1:, :, 1:]) / 3
    return K.restrict(X.sites, np.kron(a, np.diag([0.0, 1, 1, 1])))


def tightest(P, shifts, name='Se=2 n=2 J=2 (-1, -1)'):
    """Outcome for this one block of L1, for several shifts, without the rest of the cluster."""
    out, block, product = [], K.Report.block, K.product

    def one(s, c, n, copies, A, *errors):
        if n == name:
            for x in shifts:
                s.P.shift = dict(s.P.shift, L1=x)
                out.append(outcome(lambda: block(s, c, n, copies, A.copy(order='F'), *errors)))
            raise SystemExit

    K.Report.block = one
    K.product = lambda *a, repeat=1: [(-1, -1)] if a == ((1, -1),) else product(*a, repeat=repeat)
    r = outcome(lambda: K.run_L1('L1', P, K.Report(P)))
    K.Report.block, K.product = block, product
    return out if out else [r] * len(shifts)


print('--- the parameters of WVT and WS')
r, d = with_raw(lambda raw: raw)
expect('L2_V unchanged passes', r == 'accepted', f'{r}; {d}')
for name in ('WVT', 'WS'):
    for i in (3, 200):
        r, d = with_raw(coefficient(name, i, 1e-5))
        expect(f'{name}: coefficient {i} changed by 1e-5', r != 'accepted', f'{r}; {d}')
    r, d = with_raw(coefficient(name, 200, 1e-9))
    expect(f'{name}: coefficient 200 changed by 1e-9 passes, and the change appears in the distance', r == 'accepted', f'{r}; {d}')
    for x in (np.nan, np.inf):
        r, d = with_raw(put(name, with_value(x)))
        expect(f'{name}: one coefficient is {x}', r != 'accepted', f'{r}; {d}')
    r, d = with_raw(drop(name))
    expect(f'{name} missing', r != 'accepted', r)
    r, d = with_raw(put(name, lambda a: a[:-1]))
    expect(f'{name}: one coefficient missing', r != 'accepted', r)
    r, d = with_raw(put(name, lambda a: np.append(a, 0)))
    expect(f'{name}: one coefficient too many', r != 'accepted', r)
r, d = with_raw(class_part('WS', even_under_reflection))
expect('WS with a part that is even under the reflection of the wall', r != 'accepted', f'{r}; {d}')
r, d = with_raw(class_part('WVT', scalar_on_e))
expect('WVT with a part that is scalar on the outer dimer', r != 'accepted', f'{r}; {d}')
r, d = with_raw(put('WS', lambda a: a + (np.arange(len(a)) == 1) * 2**32))
expect('WS that does not annihilate the product of singlets', r != 'accepted', f'{r}; {d}')
for name in ('WVT', 'WS'):
    r, d = with_raw(put(name, lambda a: -a))
    expect(f'{name} with the opposite sign in L2_V, without error in the class', r != 'accepted', f'{r}; {d}')
r, d = with_raw(put('WS', lambda a: 0 * a))
expect('WS set to zero in L2_V', r != 'accepted', f'{r}; {d}')

print('--- shifts and couplings')
P = load()
r = cluster('L2_V', P, 3.43e-6)
expect('L2_V with a shift above the lowest eigenvalue 3.4228e-6', r != 'accepted', r)
P = load()
r = tightest(P, [P.shift['L1'], 1.05e-6])
expect('tightest block of L1 passes', r[0] == 'accepted', r[0])
expect('tightest block of L1 with a shift above the lowest eigenvalue 1.0407e-6', r[1] != 'accepted', r[1])
for g, h in ((P.exact['g'] + Fr(1, 10**5), P.exact['h']), (Fr(63, 100), Fr(9, 100))):
    P = load()
    P.exact.update(g=g, h=h)
    r = tightest(P, [P.shift['L1'], 1e-12])
    expect(f'g = {g}, h = {h}', r[0] != 'accepted', f'{r[0]}; with shift 1e-12: {r[1]}')
for what, x in (('with the opposite sign', -1), ('set to zero', 0)):
    P = load()
    P.op['WVTz'].mats = {M: x * m for M, m in P.op['WVTz'].mats.items()}
    r = tightest(P, [1e-12])[0]
    expect(f'WVT {what} in L1', r != 'accepted', r)
if sys.argv[2:] == ['new']:
    print('all tests as expected' if not bad else f'{bad} WRONG')
    sys.exit(bad)

print('--- the tests of certify/tests/must_fail.py')
rng = np.random.default_rng(3)
for n in (300, 2500):
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    w = np.concatenate([[0.0], np.geomspace(1e-6, 5, n - 1)])
    for low in (-1e-7, -1e-9, 0.0):
        w[0] = low
        A = np.asfortranarray((q * w) @ q.T)
        r = [K.lower_bound(A.copy(order='F'), s)[0] for s in (0.0, 1e-13, 1e-10)]
        expect(f'matrix of dimension {n} with lowest eigenvalue {low:g}', max(r) <= 0, f'bounds {r}')
    w[0] = 1e-9
    A = np.asfortranarray((q * w) @ q.T)
    r = K.lower_bound(A, 0.9e-9)[0]
    expect(f'matrix of dimension {n} with lowest eigenvalue 1e-9 passes', 0 < r < 1e-9, f'bound {r:.3e}')

P = load()
original = K.lower_bound
ct1 = P.exact['ct1']


def eigenvalue(x):
    """Lowest eigenvalue of the blocks S = 0 and S = 1 of L2_V with the coupling ct1 changed by x."""
    found = []

    def record(A, shift):
        found.append(eigh(np.tril(A) + np.tril(A, -1).T, eigvals_only=True, subset_by_index=[0, 0])[0])
        if len(found) == 2:
            raise SystemExit
        return 1.0, 0.0, 0.0

    P.exact['ct1'] = ct1 + Fr(x)
    K.lower_bound = record
    outcome(lambda: K.run_L2('L2_V', P, K.Report(P)))
    K.lower_bound = original
    return min(found)


edge = 1e-3
while eigenvalue(edge) > -1e-7:
    edge *= 2
for target in (-1e-7, -1e-9, 1e-8):
    x = brentq(lambda x: eigenvalue(x) - target, 0, edge, xtol=1e-13, rtol=1e-12)
    low = eigenvalue(x)
    r = cluster('L2_V', P, max(0.9 * target, 1e-13))
    expect(f'L2_V with coupling ct1 moved until its lowest eigenvalue is {low:.3e}', (r == 'accepted') == (target > 0) and abs(low - target) < 0.05 * abs(target), r)

P = load()
for op, name in (('WB', 'L2_H'), ('MH2D', 'L3_2D')):
    P = load()
    if op in P.op:
        X = P.op[op]
        X.mats = {M: -m for M, m in X.mats.items()}
    else:
        pp, pq, qp, qq = P.pairs[op]
        [x.mats.update({M: -m for M, m in x.mats.items()}) for x in [pp] + pq + qp]
        qq *= -1
    r = cluster(name, P)
    expect(f'sign of {op} reversed in the matrices of {name}', r != 'accepted', r)

P = load()
block = K.Report.block


def without(skip):
    def f(s, c, name, *a):
        if name != skip:
            block(s, c, name, *a)

    return f


K.Report.block = without('S=6')
r = cluster('L2_H', P)
K.Report.block = block
expect('block S=6 of L2_H left out', 'add up' in r, r)
r = cluster('L2_H', P)
expect('L2_H unchanged passes', r == 'accepted', r)

basis = K.Basis


def altered(change):
    def make(sp, blocks):
        return basis(sp, change(list(blocks)) if sp.M == 6 else blocks)

    return make


def moved(b):
    r, c, k = b[3]
    c = c.copy()
    c[0, 0] += 1e-5
    return b[:3] + [(r, c, k)] + b[4:]


def twice(b):
    return b[:3] + [b[4]] + b[4:]


for what, change in (
    ('one vector left out', lambda b: b[1:]),
    ('one coefficient changed by 1e-5', moved),
    ('one vector used twice', twice),
):
    K.Basis = altered(change)
    r = cluster('L2_H', P)
    K.Basis = basis
    expect('basis: ' + what, r != 'accepted', r)

raw = K.np.load


class Changed(dict):
    def __init__(s, path):
        super().__init__({k: v for k, v in raw(path).items()})
        s['V1'] = s['V1'].copy()
        s['V1'].flat[5] += 2**40


K.np.load = Changed
r = outcome(lambda: K.verify('L2_V', *(lambda p: (p, K.Report(p)))(load())))
K.np.load = raw
expect('one coefficient of the plaquette states changed by 4e-3', r != 'accepted', r)

g = K.reflections
K.reflections = lambda name, model: [tuple((d, f ^ (i == 1)) for i, (d, f) in enumerate(h)) for h in g(name, model)]
r = cluster('L1', P)
K.reflections = g
expect('wrong reflection of L1', 'symmetry' in r or 'order' in r or 'commute' in r, r)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
