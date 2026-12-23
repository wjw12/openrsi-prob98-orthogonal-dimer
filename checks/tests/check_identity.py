"""Tests of the lattice sum in ../certificate/check.py. Usage: check_identity.py folder   (folder with parameters.npz, certificate.json)
1. Changing the sign of any single term, or exchanging the spins of one dimer in it, must be noticed. For WVT and WS also every other
   order of the four dimers and every replacement of one dimer by another dimer of the cluster, and the wrong symmetry class of WS.
2. The sum of the cluster energies equals the energy of H in random product states on a periodic (6, 6, 4) box. H is built here from
   the positions of the spins, and all operators enter as matrices, so the frames mean the same in the exact sum and in the matrices."""

import sys, os, numpy as np
from fractions import Fraction as Fr
from itertools import permutations

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'certificate'))
import check as K

np.seterr(all='ignore')

bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, info, flush=True)


def rejected(model):
    try:
        K.check_lattice_sum(model)
        return False
    except SystemExit:
        return True


original = K.cluster_terms


def changes(op, F, dimers):
    """(kind, altered frame) for a frame; None stands for the unaltered frame with the opposite sign."""
    yield 'sign', None
    for i in range(len(F)):
        yield 'spins of one dimer exchanged', F[:i] + ((F[i][0], F[i][1] ^ 1),) + F[i + 1 :]
    if op in ('WVT', 'WS'):
        for p in permutations(range(4)):
            yield 'order of the dimers', tuple(F[i] for i in p) + F[4:]
        for i in range(len(F)):
            for d in range(dimers):
                if d not in [x for x, _ in F]:
                    yield 'another dimer', F[:i] + ((d, F[i][1]),) + F[i + 1 :]


for model in K.CLUSTERS:
    expect(f'{model}: the unaltered terms are accepted', not rejected(model))
    count, silent, same = {}, 0, 0
    for c in K.CLUSTERS[model]:
        T = original(c, model)
        for i, (w, scalar, op, F) in enumerate(T):
            for kind, G in changes(op, F, 11 if c == 'L1' else 8):
                if G is not None and (G == F or op not in K.ALTERNATING and K.orbit(op, F).get(G) == 1):
                    same += 1
                    continue
                new = (-w, scalar, op, F) if G is None else (w, scalar, op, G)
                K.cluster_terms = lambda name, m: T[:i] + [new] + T[i + 1 :] if name == c else original(name, m)
                key = ('new' if op in ('WVT', 'WS') else 'old', kind)
                count[key] = count.get(key, 0) + 1
                if not rejected(model):
                    silent += 1
                    print('not noticed:', model, c, i, op, F, kind, G)
    K.cluster_terms = original
    expect(f'{model}: altered terms are rejected', silent == 0, f'{count}, {silent} not noticed; {same} more leave the operator unchanged')
odd = K.ODD
K.ODD = {}
expect('WS even instead of odd under the reflection of the wall is rejected', rejected('3D'))
K.ODD = {'WS': K.SYMMETRY['WS'][0]}
expect('WS odd under the rotation and even under the reflection is rejected', rejected('3D'))
K.ODD = odd
expect('3D: the unaltered terms are accepted again', not rejected('3D'))

P = K.Parameters(sys.argv[1])
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
box = (6, 6, 4)
sites = list(np.ndindex(*box))
psi = {p: rng.standard_normal(4) + 1j * rng.standard_normal(4) for p in sites}  # singlet, t-, t0, t+
psi = {p: v / np.linalg.norm(v) for p, v in psi.items()}
mod = lambda p: tuple(int(a) % b for a, b in zip(p, box))
cls = np.minimum(np.array(K.PLAQUETTE.spins), 2)[K.PLAQUETTE.type]


def vector(F):
    v = np.ones(1)
    for p, f in F:
        v = np.kron(v, psi[mod(p)] * K.dimer_flip(f)[1])
    return v


def value(op, F):
    if op in P.pairs:
        pp, pq, qp, qq = P.pairs[op]
        a, b = (vector(F[:4]), vector(F[4:]))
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
    x = vector(F)
    return sum(np.vdot(x[i], m @ x[i]).real for M, m in P.op[op].mats.items() for i in [K.space(P.op[op].sites, M).states])


part = {}
for c in K.CLUSTERS['3D']:
    for p in sites:
        for s in range(K.ORIENTATIONS[c]):
            loc = K.placement(c, p, s)
            for w, scalar, op, F in K.cluster_terms(c, '3D'):
                x = P.value(scalar, K.WEIGHT[c] * w) * value(op, K.put(F, loc))
                a = part.setdefault(op, [0.0, 0.0])
                a[0] += x
                a[1] += abs(x)
total = sum(a[0] for a in part.values())

# H from the positions of the spins: spin 0 and 1 of a dimer sit at p - d/4 and p + d/4 with d along the dimer
up, dn = np.eye(2)
r = 0.5**0.5
basis = np.array([r * (np.kron(up, dn) - np.kron(dn, up)), np.kron(dn, dn), r * (np.kron(up, dn) + np.kron(dn, up)), np.kron(up, up)])
pauli = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.array([[1, 0], [0, -1]]) / 2]
spin = [[basis @ (np.kron(m, np.eye(2)) if a == 0 else np.kron(np.eye(2), m)) @ basis.T for m in pauli] for a in (0, 1)]
ev = {p: np.array([[np.vdot(psi[p], m @ psi[p]).real for m in spin[a]] for a in (0, 1)]) for p in sites}
inside = sum(spin[0][k] @ spin[1][k] for k in range(3)) + 0.75 * np.eye(4)
axis = np.eye(3)
exact, bonds = sum(np.vdot(psi[p], inside @ psi[p]).real for p in sites), 0
g, h = float(P.exact['g']), float(P.exact['h'])
for p in sites:
    for e in axis[:2]:
        q = tuple(np.array(p) + e.astype(int))
        for i, j in ((p, q), (q, p)):
            d = axis[sum(i) % 2]
            if d @ e:  # dimer i lies along the bond; its spin next to j couples to both spins of j
                a = min((0, 1), key=lambda a: np.linalg.norm(np.array(i) + (a - 0.5) * d / 2 - np.array(j)))
                exact += g * (ev[mod(i)][a] @ ev[mod(j)].sum(0))
                bonds += 1
    exact += h * ev[p].sum(0) @ ev[mod((p[0], p[1], p[2] + 1))].sum(0)
expect('one dimer of every neighbouring pair in a layer lies along the bond', bonds == 2 * len(sites))
expect(f'random product state on the box {box}', abs(total - exact) < 1e-11 * len(sites), f'sum of the cluster energies {total:.12f}, energy of H {exact:.12f}, difference {total - exact:.1e}')
for op in ('WVT', 'WS'):
    expect(f'{op} contributes and cancels', abs(part[op][0]) < 1e-13 * len(sites) and part[op][1] > 1e-3, 'sum %.1e, sum of the absolute values %.2e' % tuple(part[op]))
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
