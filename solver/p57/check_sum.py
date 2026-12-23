"""Exact lattice sum with C9, symmetries used for the blocks, and altered terms that must be detected."""
from collections import Counter
from itertools import permutations
from c9_operators import *

install()
print('positions of the five-dimer operators:', FIVE)
print('H = sum of the clusters on every even box of at least', C.check_lattice_sum('3D'))
for name in C.CLUSTERS['3D']:
    C.check_reflections(name, '3D')
print('the reflections used for the blocks (for C9 the exchange of the spins of dimer 8) are symmetries of every cluster')
loc = [C.placement('C9', (0, 0, 0), s) for s in range(8)]
print('C9 has %d different positions per cube; layers' % len({frozenset(d for d, _ in F) for F in loc}), sorted({c[2] for c, _ in loc[0]}))

every = {name: C.cluster_terms(name, '3D') for name in C.CLUSTERS['3D']}


def contribution(name, t):
    """Contribution of one term to the lattice sum."""
    led = N.Ledger(C.even_translate)
    for p in C.anchors(name, '3D'):
        for s in range(C.ORIENTATIONS[name]):
            led.add(C.WEIGHT[name] * t[0], t[1], t[2], C.put(t[3], C.placement(name, p, s)))
    return led.value()


def altered(name, w, op, F):
    yield 'sign', (-w, F)
    for i in range(len(F)):
        yield 'spins of one dimer exchanged', (w, F[:i] + ((F[i][0], 1 - F[i][1]),) + F[i + 1 :])
        for d in range(11 if name == 'L1' else 9):
            if d not in [x for x, _ in F]:
                yield 'another dimer', (w, F[:i] + ((d, F[i][1]),) + F[i + 1 :])
    yield 'plaquette turned by 90 degrees', (w, C.rot(F[:4], 1) + F[4:])
    for i in range(4):
        for j in range(i):
            G = list(F)
            G[i], G[j] = G[j], G[i]
            yield 'two dimers exchanged', (w, tuple(G))


new = set(X_OPS) | {'Y', 'PA', 'PB', 'M9'} | {'W.%d' % j for j in range(4)} | {'%s.%d' % (k, i) for k in 'AT' for i in range(9)}
count, same, silent = Counter(), Counter(), []
for name in ('L1', 'C9'):
    for t in every[name]:
        w, scalar, op, F = t
        if op not in new:
            continue
        before, orbit = contribution(name, t), N.signed_orbit(op, F)
        for kind, (v, G) in altered(name, w, op, F):
            if v == w and orbit.get(G) == 1:
                same[kind] += 1
                continue
            count[kind] += 1
            if contribution(name, (v, scalar, op, G)) == before:
                silent.append((name, op, kind, w, F, G))
print('altered terms:', dict(count), '; without effect because of a symmetry of the operator:', dict(same))
print('altered terms that still cancel, because the altered frame is another position of the same class:', len(silent), dict(Counter((x[0], x[1].split('.')[0], x[2]) for x in silent)))
allowed = {('Y', k) for k in ('sign', 'spins of one dimer exchanged', 'two dimers exchanged', 'plaquette turned by 90 degrees')} | {('T', 'another dimer'), ('PA', 'plaquette turned by 90 degrees'), ('PB', 'plaquette turned by 90 degrees')}
assert {(x[1].split('.')[0], x[2]) for x in silent} <= allowed
