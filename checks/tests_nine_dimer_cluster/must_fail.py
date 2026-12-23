"""Inputs that ../certificate/check.py must reject, with controls that must pass. Usage: must_fail.py folder [new]
With the argument new, only the tests of the operators of C9, the couplings and the shifts. The helper functions are those of
../../extended/tests/must_fail.py, whose tests of the older operators run here in L2_H and L3_2D."""

import sys, os, numpy as np
from fractions import Fraction as Fr

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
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
    except (KeyError, ValueError, IndexError) as e:
        return f'{type(e).__name__}: {e}'


load = lambda: K.Parameters(sys.argv[1])
npload, sector_bases, block, product = K.np.load, K.sector_bases, K.Report.block, K.product


def blocks(name, P, wanted, shift=None, dims=None):
    """Outcome for the blocks of a cluster with the given labels (all if None), without the count of the dimensions."""
    if shift is not None:
        P.shift = dict(P.shift, **{name: shift})
    rep, done = K.Report(P), []

    def some(s, c, label, copies, A, *errors):
        if wanted is None or label in wanted:
            block(s, c, label, copies, A, *errors)
            done.append(label)
            if wanted is not None and set(done) == set(wanted):
                raise StopIteration

    def bases(sites, S, gens, only=None):  # only the spins that occur in the wanted blocks
        return sector_bases(sites, S, gens, only) if dims is None or S in dims else {}

    K.Report.block, K.sector_bases = some, bases
    try:
        r = outcome(lambda: {'L1': K.run_L1, 'L2': K.run_L2, 'C9': K.run_L2, 'L3': K.run_L3}[name[:2]](name, P, rep))
    except StopIteration:
        r = 'accepted'
    K.Report.block, K.sector_bases = block, sector_bases
    assert r != 'accepted' or wanted is None or set(done) == set(wanted), done
    return r


C9_TEST = {'S=5 (1,)', 'S=6 (1,)', 'S=6 (-1,)', 'S=7 (1,)', 'S=7 (-1,)', 'S=8 (1,)', 'S=8 (-1,)', 'S=9 (1,)'}
# the blocks with the lowest eigenvalues of C9 and L1, and these eigenvalues
C9_LOW, L1_LOW = ('S=0 (-1,)', 1.12796e-5), ('Se=0 n=0 J=1 (1, -1)', 1.438186e-6)
c9 = lambda P, wanted=C9_TEST, **a: blocks('C9', P, wanted, dims={int(x[2]) for x in wanted}, **a)
NEW = ['PA', 'PB', 'G5.0', 'G5.4', 'G5.8', 'X.one', 'X.two', 'M9', 'M9.PQ1', 'M9.QP2', 'M9.QQ', 'WVT', 'WS'] + list(K.WALLS_9[:2])


def with_raw(change, run=c9, show=()):
    """Outcome if the arrays of parameters.npz are changed, and the largest distance of an operator to its class."""
    K.np.load = lambda path: change({k: v.copy() for k, v in npload(path).items()})
    err = []

    def f():
        P = load()
        err.append(max([x.err for x in P.op.values()] + [x.err for p in P.pairs.values() for x in [p[0]] + p[1] + p[2]]))
        r = run(P)
        if r != 'accepted':
            raise SystemExit(r)

    r = outcome(f)
    K.np.load = npload
    return r, 'distance ' + ', '.join(f'{x:.1e}' for x in err)


def put(name, f):
    def change(raw):
        raw[name] = f(raw[name])
        return raw

    return change


def drop(name):
    def change(raw):
        del raw[name]
        return raw

    return change


def with_value(x):
    def f(a):
        a = a.astype(float)
        a[len(a) // 2] = x
        return a

    return f


def coefficients(X):
    B = K.coupled_basis(X.sites)
    return np.concatenate([(B[J, J] @ X.mats[J] @ B[J, J].T)[np.tril_indices(len(B[J, J]))] for J in sorted(J for J, M in B if J == M)])


def random_part(name, sites, keep, size=1e-4):
    """Adds a random real symmetric spin-invariant matrix from which keep(X) selects a part."""

    def f(a):
        X = K.zero_op(sites)
        for (J, M), u in K.coupled_basis(sites).items():
            r = np.random.default_rng(J).standard_normal((len(u),) * 2)
            X.mats[M] += u.T @ ((r + r.T) / 2 @ u)
        return a + np.round(size * coefficients(keep(X)) * 2.0**48).astype(np.int64)

    return put(name, f)


D4 = (K.DIMER,) * 4
print('--- damaged, missing and non-finite parameters of the operators of C9')
r, d = with_raw(lambda raw: raw)
expect('small blocks of C9 unchanged pass', r == 'accepted', f'{r}; {d}')
for name in NEW:
    for x in (np.nan, np.inf):
        r, d = with_raw(put(name, with_value(x)))
        expect(f'{name}: one coefficient is {x}', r != 'accepted', f'{r}; {d}')
    r, d = with_raw(drop(name))
    expect(f'{name} missing', r != 'accepted', r)
    if name != 'M9.QQ':
        r, d = with_raw(put(name, lambda a: a[:-1]))
        expect(f'{name}: one coefficient missing', r != 'accepted', r)
        r, d = with_raw(put(name, lambda a: np.append(a, 0)))
        expect(f'{name}: one coefficient too many', r != 'accepted', r)
r, d = with_raw(put('M9.QQ', lambda a: a[:2]))
expect('M9.QQ: one coefficient missing', r != 'accepted', r)

print('--- parameters outside the class of their operator')
first = lambda a: a + (np.arange(len(a)) == 1) * 2**32
for name in ('PA', 'W.0', 'G5.2'):
    r, d = with_raw(put(name, first))
    expect(f'{name} that does not annihilate the product of singlets', r != 'accepted', f'{r}; {d}')


def combined_spin_changes_by_two(X):
    for M, m in X.mats.items():
        j = np.array(K.TWO_TRIPLETS.spins)[K.TWO_TRIPLETS.type[K.space(X.sites, M).digits[4]]]
        m *= np.abs(np.subtract.outer(j, j)) == 2
    return X


r, d = with_raw(random_part('X.two', D4 + (K.TWO_TRIPLETS,), combined_spin_changes_by_two))
expect('X.two with a part that connects the combined spins 0 and 2', r != 'accepted', f'{r}; {d}')
load_ = K.Parameters.load


def not_invariant(name):
    """Adds 1e-4 times a random symmetric matrix that conserves S^z but not the total spin."""

    def f(s, n, sites):
        X = load_(s, n, sites)
        if n == name:
            for M, m in X.mats.items():
                z = np.random.default_rng(M + 9).standard_normal(m.shape)
                X.mats[M] = m + 1e-4 * (z + z.T)
            if n in K.AS_STORED:
                X.mats[0][0] = X.mats[0][:, 0] = 0
                X = K.symmetrize(n, X, sites)
        return X

    return f


for name in ('PB', 'W.3', 'G5.5', 'G5.8', 'X.one', 'X.two', 'M9.PQ0'):
    K.Parameters.load = not_invariant(name)
    r, d = with_raw(lambda raw: raw)
    K.Parameters.load = load_
    expect(f'{name} with a part that is not invariant under total spin', r != 'accepted', f'{r}; {d}')

print('--- parts that cancel in the sum over the positions are removed and change nothing')


def symmetric(name, group):
    def keep(X):
        X.mats[0][0] = X.mats[0][:, 0] = 0
        Z = [K.transform(X, K.slot_maps(X.sites, g)) for g in group]
        return K.Op(X.sites, {M: sum(z.mats[M] for z in Z) / len(Z) for M in X.mats})

    return keep


def lowest(P):
    """Lowest eigenvalues of the small blocks of C9. M9 enters only for S < 4, because its two spins 2 cannot form an odd state of spin 4."""
    out = []
    K.Report.block = lambda s, c, n, copies, A, *e: out.append(np.linalg.eigvalsh(np.tril(A) + np.tril(A, -1).T)[0])
    K.sector_bases = lambda sites, S, gens: sector_bases(sites, S, gens, (-1,)) if S == 3 else sector_bases(sites, S, gens) if S > 5 else {}
    K.run_L2('C9', P, K.Report(P))
    K.Report.block, K.sector_bases = block, sector_bases
    return np.array(out)


reference = lowest(load())


def difference(change):
    out = []

    def run(P):
        out.append(np.abs(lowest(P) - reference).max())
        return 'accepted'

    with_raw(change, run)
    return out[0]


both = lambda f: lambda raw: f[1](f[0](raw))
PP = (K.PLAQUETTE,) * 2
for what, change in (
    ('the same symmetric operator added to PA and PB', both([random_part(n, D4, symmetric(n, K.TURNS)) for n in ('PA', 'PB')])),
    ('an operator with the symmetry of the cube added to M9', random_part('M9', PP, symmetric('M9', K.CUBE))),
):
    x = difference(change)
    expect(what, x < 1e-13, f'largest change of a lowest eigenvalue {x:.1e}')
for name, sites in (('PA', D4), ('M9', PP), ('G5.3', D4 + (K.DIMER,)), ('X.one', D4 + (K.TRIPLET,))):

    def keep(X, sites=sites):
        if sites[-1] is not K.TRIPLET:
            X.mats[0][0] = X.mats[0][:, 0] = 0
        return X

    x = difference(random_part(name, sites, keep))
    expect(f'control: a random operator added to {name} changes the eigenvalues', x > 1e-7, f'{x:.1e}')

print('--- shifts and couplings')


def tight(P, shifts, name, label, dims):
    """Outcomes for one block and several shifts."""
    out = []

    def one(s, c, n, copies, A, *errors):
        if n == label:
            for x in shifts:
                s.P.shift = dict(s.P.shift, **{name: x})
                out.append(outcome(lambda: block(s, c, n, copies, A.copy(order='F'), *errors)))
            raise SystemExit

    chi = eval(label[label.index('(') :])
    K.Report.block, K.sector_bases = one, lambda sites, S, *a: sector_bases(sites, S, *a) if S in dims else {}
    if name == 'L1':
        K.product = lambda *a, repeat=1: [chi] if a == ((1, -1),) else product(*a, repeat=repeat)
    r = outcome(lambda: (K.run_L1 if name == 'L1' else K.run_L2)(name, P, K.Report(P)))
    K.Report.block, K.sector_bases, K.product = block, sector_bases, product
    return out if out else [r] * len(shifts)


P = load()
name, low = C9_LOW
r = tight(P, [P.shift['C9'], 1.01 * low], 'C9', name, {int(name[2])})
expect('tightest block of C9 passes', r[0] == 'accepted', r[0])
expect(f'tightest block of C9 with a shift 1% above its lowest eigenvalue {low:.4e}', r[1] != 'accepted', r[1])
P = load()
name, low = L1_LOW
r = tight(P, [P.shift['L1'], 1.01 * low], 'L1', name, range(5))
expect('tightest block of L1 passes', r[0] == 'accepted', r[0])
expect(f'tightest block of L1 with a shift 1% above its lowest eigenvalue {low:.4e}', r[1] != 'accepted', r[1])
for g, h in ((P.exact['g'] + Fr(1, 10**5), P.exact['h']), (Fr(63, 100), Fr(9, 100))):
    P = load()
    P.exact.update(g=g, h=h)
    r = tight(P, [P.shift['L1'], 1e-12], 'L1', L1_LOW[0], range(5))
    expect(f'g = {g}, h = {h}', r[0] != 'accepted', f'{r[0]}; with shift 1e-12: {r[1]}')

print('--- wrong matrices of the new operators, without error in the class')
for what, x in (('with the opposite sign', -1), ('set to zero', 0)):
    for name in ('X.one', 'X.two', 'G5.8'):
        r, d = with_raw(put(name, lambda a: x * a), lambda P: c9(P, {'S=0 (1,)', 'S=2 (1,)'}))
        expect(f'{name} {what} in C9', r != 'accepted', f'{r}; {d}')
for name, x in (('Se=1 n=1 J=2 (1, 1)', 3), ('Se=2 n=2 J=2 (-1, 1)', -1)):
    P = load()
    r = tight(P, [P.shift['L1']], 'L1', name, range(5))[0]
    expect(f'L1 {name} passes', r == 'accepted', r)
    for t in P.tensors.values():
        for a in t:
            a.mats = {M: x * m for M, m in a.mats.items()}
    r = tight(P, [P.shift['L1']], 'L1', name, range(5))[0]
    expect(f'L1 {name} with X1 and X2 multiplied by {x}', r != 'accepted', r)
P = load()
r = blocks('C9', P, None, dims={8, 9})
expect('all blocks of C9 with S = 8 and 9 pass', r == 'accepted', r)


def skip(P):
    K.sector_bases = lambda sites, S, *a: sector_bases(sites, S, *a) if S > 7 else {}
    try:
        K.verify('C9', P, K.Report(P))
    finally:
        K.sector_bases = sector_bases


r = outcome(lambda: skip(P))
expect('blocks of C9 left out', 'add up' in r, r)
sites9 = K.reflections
K.reflections = lambda name, model: [K.flip(9, 7)] if name == 'C9' else sites9(name, model)
r = outcome(lambda: K.check_reflections('C9', P.model))
K.reflections = sites9
expect('exchange of the spins of dimer 7 instead of 8 as symmetry of C9', 'not a symmetry' in r, r)

if sys.argv[2:] != ['new']:
    print('--- the tests of ../../extended/tests/must_fail.py for the older operators')
    text = open(os.path.join(here, '..', '..', 'extended', 'tests', 'must_fail.py')).read()
    text = text[text.index("print('--- the tests of certify/tests/must_fail.py')") :]
    # the coupling ct1 enters L2_V there; here the same construction acts on C9 without the new operators, so it is left out
    a, b = text.index("P = load()\noriginal = K.lower_bound"), text.index("P = load()\nfor op, name in (('WB'")
    text = text[:a] + text[b:]
    text = text[: text.index("print('all tests as expected'")].replace("K.verify('L2_V'", "K.verify('L2_H'")

    def cluster(name, P, shift=None):
        if shift is not None:
            P.shift = dict(P.shift, **{name: shift})
        return outcome(lambda: K.verify(name, P, K.Report(P)))

    exec(text)
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
