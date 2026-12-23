"""Tests of the lattice sum in ../certificate/check.py. Usage: check_identity.py folder   (folder with parameters.npz, certificate.json)
1. Changing the sign of any single term, exchanging the spins of one dimer in it, permuting its dimers, turning its plaquette or replacing
   one of its dimers must be noticed. C9 stands in eight positions, so a change that maps a frame to an equivalent position, or that
   changes an operator which cancels by itself (Y, WS), gives another valid identity; for every such case the sum over all positions is
   evaluated with the matrices in a random product state.
2. The sum of the cluster energies equals the energy of H in random product states on the periodic (6, 6, 4) and (4, 4, 4) boxes. H is
   built here from the positions of the spins, and all operators enter as matrices.
3. C9 with the terms of L2_V alone is L2_V in the lattice sum, and C9 has eight positions per cube."""

import sys, os, random, numpy as np
from collections import Counter, defaultdict
from fractions import Fraction as Fr
from itertools import permutations

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'certificate'))
import check as K

np.seterr(all='ignore')
bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


def rejected(model):
    try:
        K.check_lattice_sum(model)
        return False
    except SystemExit:
        return True


NINE = ('X1', 'X2', 'Y', 'PA', 'PB', 'M9') + K.WALLS_9 + tuple(f'A.{i}' for i in range(8)) + tuple(f'T.{i}' for i in range(9))
P = K.Parameters(sys.argv[1])
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
cls = np.minimum(np.array(K.PLAQUETTE.spins), 2)[K.PLAQUETTE.type]


class State:
    """A random product state on a periodic box."""

    def __init__(s, box):
        s.box, s.sites, s.seen = box, list(np.ndindex(*box)), {}
        psi = {p: rng.standard_normal(4) + 1j * rng.standard_normal(4) for p in s.sites}  # singlet, t-, t0, t+
        s.psi = {p: v / np.linalg.norm(v) for p, v in psi.items()}

    def mod(s, p):
        return tuple(int(a) % b for a, b in zip(p, s.box))

    def vector(s, F):
        v = np.ones(1)
        for p, f in F:
            v = np.kron(v, s.psi[p] * K.dimer_flip(f)[1])
        return v

    def value(s, op, F):
        F = tuple((s.mod(p), f) for p, f in F)
        if (op, F) not in s.seen:
            s.seen[op, F] = s.compute(op, F)
        return s.seen[op, F]

    def compute(s, op, F):
        assert len({p for p, _ in F}) == len(F)
        if op not in P.pairs:
            x = s.vector(F)
            return sum(np.vdot(x[i], m @ x[i]).real for M, m in P.op[op].mats.items() for i in [K.space(P.op[op].sites, M).states])
        pp, pq, qp, qq = P.pairs[op]
        a, b = s.vector(F[:4]), s.vector(F[4:])
        va, vb = P.V @ a, P.V @ b
        x = np.kron(va, vb)
        out = [
            np.array([np.vdot(u, K.full_matrix(Pi) @ u).real - np.sum(abs(v[cls == k]) ** 2) for k, Pi in enumerate(P.spin_projector)])
            for u, v in ((a, va), (b, vb))
        ]
        return (
            np.vdot(x, K.full_matrix(pp) @ x).real
            + sum(
                np.vdot(va, K.full_matrix(pq[k]) @ va).real * out[1][k] + np.vdot(vb, K.full_matrix(qp[k]) @ vb).real * out[0][k]
                for k in range(3)
            )
            + out[0] @ qq @ out[1]
        )

    def term(s, name, t):
        """Sum of one cluster term over all positions, and the sum of the absolute values."""
        w, scalar, op, F = t
        x = [
            P.value(scalar, K.WEIGHT[name] * w) * s.value(op, K.put(F, K.placement(name, p, o)))
            for p in s.sites
            for o in range(K.ORIENTATIONS[name])
        ]
        return sum(x), sum(map(abs, x))


original = K.cluster_terms


def changes(op, F, dimers):
    """(kind, altered frame); None stands for the unaltered frame with the opposite sign."""
    yield 'sign', None
    for i in range(len(F)):
        yield 'spins of one dimer exchanged', F[:i] + ((F[i][0], F[i][1] ^ 1),) + F[i + 1 :]
    if op in NINE + ('WVT', 'WS'):
        for p in permutations(range(4)):
            yield 'order of the dimers', tuple(F[i] for i in p) + F[4:]
        for i in range(4, len(F)):
            for j in range(i):
                G = list(F)
                G[i], G[j] = G[j], G[i]
                yield 'two dimers exchanged', tuple(G)
        yield 'plaquette turned by 90 degrees', K.rot(F[:4], 1) + F[4:]
        for i in range(len(F)):
            for d in range(dimers):
                if d not in [x for x, _ in F]:
                    yield 'another dimer', F[:i] + ((d, F[i][1]),) + F[i + 1 :]


def contribution(name, model, t):
    led = K.Ledger(K.even_translate)
    start = K.anchors(name, model)
    for p in start:
        for s in range(K.ORIENTATIONS[name]):
            led.add(K.WEIGHT[name] * Fr(2, len(start)) * t[0], t[1], t[2], K.put(t[3], K.placement(name, p, s)))
    return led.value()


random.seed(3)
small = State((4, 4, 4))
for model in K.CLUSTERS:
    expect(f'{model}: the unaltered terms are accepted', not rejected(model))
    count, silent, same, direct = Counter(), [], 0, []
    for c in K.CLUSTERS[model]:
        T = original(c, model)
        for i, (w, scalar, op, F) in enumerate(T):
            before = contribution(c, model, T[i])
            for kind, G in changes(op, F, {'L1': 11, 'C9': 9}.get(c, 8)):
                if G is not None and (G == F or op not in K.ALTERNATING and K.orbit(op, F).get(G) == 1):
                    same += 1
                    continue
                new = (-w, scalar, op, F) if G is None else (w, scalar, op, G)
                count['new' if op in NINE else 'old', kind] += 1
                try:
                    noticed = contribution(c, model, new) != before
                except SystemExit:
                    noticed = True
                if not noticed:
                    silent.append((c, i, new, kind))
                if not noticed or random.random() < 0.01:
                    direct.append((c, i, new, noticed))
    expect(f'{model}: altered terms are noticed, except for equivalent positions in C9', {s[0] for s in silent} <= {'C9'}, f'{dict(count)}; {same} more leave the operator unchanged')
    for c, i, new, noticed in direct:
        T = original(c, model)
        K.cluster_terms = lambda name, m: T[:i] + [new] + T[i + 1 :] if name == c else original(name, m)
        if rejected(model) != noticed:
            expect(f'check_lattice_sum agrees for {c} {new}', False)
        K.cluster_terms = original
    expect(f'{model}: check_lattice_sum agrees on {len(direct)} altered terms', True, f'{sum(d[3] for d in direct)} rejected')
    if silent:
        kinds = Counter((s[2][2].split('.')[0], s[3]) for s in silent)
        worst = 0.0
        for c, i, new, kind in silent:
            (a, size), (b, _) = small.term(c, original(c, model)[i]), small.term(c, new)
            worst = max(worst, abs(a - b) / size)
        expect(f'{model}: the {len(silent)} altered terms that are accepted give the same operator', worst < 1e-12, f'{dict(kinds)}, largest relative difference in a product state {worst:.1e}')
        c, i, new, kind = next(s for s in direct if s[3] and s[0] == 'C9' and s[2][2] in NINE)[:3] + ('',)
        (a, size), (b, _) = small.term(c, original(c, model)[i]), small.term(c, new)
        expect('control: a rejected change gives another operator', abs(a - b) > 1e-6 * size, f'{new}, relative difference {abs(a - b) / size:.1e}')
odd = K.ODD
for op, sign in (('Y', {'WS': odd['WS']}), ('WS', {'Y': odd['Y']})):
    K.ODD = sign
    expect(f'{op} even instead of odd is rejected', rejected('3D+C9'))
K.ODD = dict(odd, X2=K.EXCHANGE)
expect('X2 odd under the exchange of the outer dimers is rejected', rejected('3D+C9'))
K.ODD = odd
for name, value in (('WEIGHT', Fr(1, 4)), ('ORIENTATIONS', 4)):
    table = getattr(K, name)
    setattr(K, name, dict(table, C9=value))
    expect(f'C9 with {name} = {value} is rejected', rejected('3D+C9'))
    setattr(K, name, table)
cube = K.CUBE
K.CUBE = cube[:7] + (K.pair(1, 1, True),)
expect('a wrong symmetry of the cube is rejected', rejected('3D+C9'))
K.CUBE = cube
expect('3D+C9: the unaltered terms are accepted again', not rejected('3D+C9'))

# ---------------------------------------------------------------- C9 and L2_V
old = {t[2] for t in original('L2_V', '3D')}


def total(name, model):
    out = defaultdict(Fr)
    for t in original(name, model):
        if t[2] in old:
            for k, v in contribution(name, model, t).items():
                out[k] += v
    return {k: v for k, v in out.items() if v}


expect('C9 with the terms of L2_V alone equals L2_V in the lattice sum', total('C9', '3D+C9') == total('L2_V', '3D'), f'{len(total("L2_V", "3D"))} coefficients')
for p in ((0, 0, 0), (1, 0, 0)):
    loc = [K.placement('C9', p, s) for s in range(8)]
    cubes = {frozenset(d for d, _ in F[:8]) for F in loc}
    expect(f'C9 at {p}: eight positions on one cube', len(cubes) == 1 and len({F[8] for F in loc}) == 8 and all(p in [d for d, _ in F] for F in loc), f'dimers outside the cube: {sorted(F[8][0] for F in loc)}')
    expect('the ninth dimer is above or below its cube', all(F[8][0][:2] == F[0][0][:2] and {F[0][0][2] - F[8][0][2], F[4][0][2] - F[0][0][2]} in ({1}, {-1}) for F in loc))

# ---------------------------------------------------------------- energies
up, dn = np.eye(2)
r = 0.5**0.5
basis = np.array([r * (np.kron(up, dn) - np.kron(dn, up)), np.kron(dn, dn), r * (np.kron(up, dn) + np.kron(dn, up)), np.kron(up, up)])
pauli = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.array([[1, 0], [0, -1]]) / 2]
spin = [[basis @ (np.kron(m, np.eye(2)) if a == 0 else np.kron(np.eye(2), m)) @ basis.T for m in pauli] for a in (0, 1)]
inside = sum(spin[0][k] @ spin[1][k] for k in range(3)) + 0.75 * np.eye(4)
axis = np.eye(3)
for box in ((6, 6, 4), (4, 4, 4)):
    state = State(box)
    part = defaultdict(lambda: [0.0, 0.0])
    for c in K.CLUSTERS['3D+C9']:
        for t in original(c, '3D+C9'):
            x, size = state.term(c, t)
            for key in (t[2].split('.')[0], c):
                part[key][0] += x
                part[key][1] += size
    total_ = sum(part[c][0] for c in K.CLUSTERS['3D+C9'])
    # spin 0 and 1 of a dimer sit at p - d/4 and p + d/4 with d along the dimer
    ev = {p: np.array([[np.vdot(v, m @ v).real for m in spin[a]] for a in (0, 1)]) for p, v in state.psi.items()}
    exact, bonds = sum(np.vdot(v, inside @ v).real for v in state.psi.values()), 0
    g, h = float(P.exact['g']), float(P.exact['h'])
    for p in state.sites:
        for e in axis[:2]:
            q = tuple(np.array(p) + e.astype(int))
            for i, j in ((p, q), (q, p)):
                d = axis[sum(i) % 2]
                if d @ e:  # dimer i lies along the bond; its spin next to j couples to both spins of j
                    a = min((0, 1), key=lambda a: np.linalg.norm(np.array(i) + (a - 0.5) * d / 2 - np.array(j)))
                    exact += g * (ev[state.mod(i)][a] @ ev[state.mod(j)].sum(0))
                    bonds += 1
        exact += h * ev[p].sum(0) @ ev[state.mod((p[0], p[1], p[2] + 1))].sum(0)
    n = len(state.sites)
    expect('one dimer of every neighbouring pair in a layer lies along the bond', bonds == 2 * n)
    expect(f'random product state on the box {box}', abs(total_ - exact) < 1e-11 * n, f'sum of the cluster energies {total_:.12f}, energy of H {exact:.12f}, difference {total_ - exact:.1e}')
    for op in ('WVT', 'WS', 'X1', 'X2', 'Y', 'A', 'T', 'PA', 'PB', 'W', 'M9'):
        expect(f'{op} contributes and cancels', abs(part[op][0]) < 1e-12 * part[op][1] and part[op][1] > 1e-6, 'sum %.1e, sum of the absolute values %.2e' % tuple(part[op]))
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
