"""Exact lattice sum with the new operators, symmetries of the clusters, and deliberate errors that must be detected."""
from new_operators import *

install()
print('walls of the cube:', walls())
print('H = sum of the clusters on every even box of at least', C.check_lattice_sum('3D'))
for name in C.CLUSTERS['3D']:
    C.check_reflections(name, '3D')
print('the reflections used for the blocks remain symmetries of every cluster')
cube = Ledger(lambda F: F), Ledger(lambda F: F), Ledger(lambda F: F)
for led, g in zip(cube, (C.unit(8), CUBE_TURN, C.pair(0, 0, True))):
    for w, s, op, F in C.cluster_terms('L2_V', '3D'):
        led.add(w, s, op, C.put(F, g))
assert cube[0].value() == cube[1].value() == cube[2].value()
print('L2_V keeps the eight symmetries of the cube')


def rejected(what, change):
    install(lambda name: change(name, new_terms(name)))
    try:
        C.check_lattice_sum('3D')
        print('NOT DETECTED:', what)
        sys.exit(1)
    except SystemExit as e:
        if e.code == 1:
            raise
        print('detected:', what, '->', e.code)


def edit(cluster, op, k, f):
    def change(name, T):
        n = -1
        for i, t in enumerate(T):
            n += t[2] == op
            if name == cluster and t[2] == op and n == k:
                T[i] = f(t)
        return T
    return change


rejected('sign of one WVT term in L2_V', edit('L2_V', 'WVT', 2, lambda t: (-t[0],) + t[1:]))
rejected('WVT in L1 with the plaquette turned by 90 degrees', edit('L1', 'WVT', 0, lambda t: t[:3] + (C.rot(t[3][:4], 1) + t[3][4:],)))
rejected('sign of one wall', edit('L2_V', 'WS', 1, lambda t: (-t[0],) + t[1:]))
rejected('one wall with a flipped dimer', edit('L2_V', 'WS', 3, lambda t: t[:3] + (((t[3][0][0], 1 - t[3][0][1]),) + t[3][1:],)))
SIGNED['WS'] = [(R, 1), (M, 1)]
rejected('WS even instead of odd under M', lambda name, T: T)
