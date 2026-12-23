#!/usr/bin/env python3
"""Rounds a solution to integers and writes parameters.npz and certificate.json for check.py.
Usage: make_certificate.py 3D export rdm23_basis.bin scale folder L1=... L2_V=... L2_H=... L3_3D=... L3_2D=...
       make_certificate.py 2D operators.bin rdm23_basis.bin scale folder L1=... L2_H=... L3_2D=...                    (operators.bin from export_2d)
The last arguments are the lower bounds to be proved, slightly below the smallest eigenvalues found beforehand.
The folder export holds theta.bin, wvt.bin and ws.bin, written from a solution x.bin by (in prob98/)
       p55/export_new x.bin export && p54/to49 export/old.bin export"""

import json, sys, os
from fractions import Fraction as Fr
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'certificate'))
import check as K

BITS = 48
r = 0.5**0.5
ONE = np.array([[0, r, -r, 0], [1, 0, 0, 0], [0, r, r, 0], [0, 0, 0, 1]])  # singlet, t-, t0, t+ by the spin states b0 + 2 b1 (1 = up)


def to_dimers(X, n, axis=0):
    """Turns one index of X from spin states (dimer k in bits 2k, 2k + 1) to dimer states (dimer 0 most significant)."""
    X = np.moveaxis(X, axis, 0)
    rest = X.shape[1:]
    Y = X.reshape((4,) * n + (-1,)).transpose(tuple(range(n))[::-1] + (n,))
    for k in range(n):
        Y = np.moveaxis(np.tensordot(ONE, Y, (1, k)), 0, k)
    return np.moveaxis(Y.reshape((4**n,) + rest), 0, axis)


def integers(x):
    return np.round(np.asarray(x) * 2.0**BITS).astype(np.int64)


def reduce(X, sites, annihilates):
    B = K.coupled_basis(sites)
    out = []
    for J in range(sum(max(s.spins) for s in sites) + 1):
        if (J, J) not in B:
            continue
        i = K.space(sites, J).states
        p = B[J, J] @ X[np.ix_(i, i)] @ B[J, J].T
        if J == 0 and annihilates:
            p[0, :] = p[:, 0] = 0
        out.append(((p + p.T) / 2)[np.tril_indices(len(p))])
    return integers(np.concatenate(out))


def plaquette_basis(basis, out):
    V = to_dimers(np.fromfile(basis).reshape(23, 256), 4, 1)
    V *= np.sign(V[0, 0])
    for J, first, n in ((0, 0, 6), (1, 6, 4), (2, 18, 1)):
        c = V[first + (2 * J + 1) * np.arange(n) + 2 * J][:, K.space(D4, J).states] @ K.coupled_basis(D4)[J, J].T
        if J == 0:
            c[0, :] = c[:, 0] = 0
            c[0, 0] = 1
        out['V%d' % J] = integers(c)


D4, D5, D6, P1 = (K.DIMER,) * 4, (K.DIMER,) * 5, (K.DIMER,) * 6, (K.PLAQUETTE,)


class Reader:
    def __init__(s, x):
        s.x, s.o = x, 0

    def take(s, n):
        s.o += n
        return s.x[s.o - n : s.o]

    def dense(s, n):
        return to_dimers(to_dimers(s.take(16**n).reshape(4**n, 4**n), n), n, 1)

    def six(s):
        up = np.array([bin(i).count('1') for i in range(4096)])
        X = np.zeros((4096, 4096))
        for k in range(13):
            i = np.flatnonzero(up == k)
            X[np.ix_(i, i)] = s.take(len(i) ** 2).reshape(len(i), len(i))
        return to_dimers(to_dimers(X, 6), 6, 1)

    def pair(s, name, out):
        out[name] = reduce(s.take(529**2).reshape(529, 529), P1 * 2, True)
        for c in range(3):
            out[f'{name}.PQ{c}'] = reduce(s.take(529).reshape(23, 23), P1, False)
        out[name + '.QQ'] = integers(s.take(6))


def convert_3d(export, basis):
    r, out = Reader(np.fromfile(export + '/theta.bin')[4:]), {}
    for name in ('O4', None, 'WP', 'WB', 'O4R', 'WC'):  # the second array repeats the first
        X = r.dense(4)
        if name:
            out[name] = reduce(X, D4, True)
    for name in ('MH2D', 'MH3D', 'MV'):
        r.pair(name, out)
    for name in ('O6', 'W6'):
        out[name] = reduce(r.six(), D6, True)
    cv0, alpha = 0.25 * r.take(1)[0], 0.5 * r.take(1)[0]
    out['WV'] = reduce(r.dense(4), D4, False)
    ct1, ct2 = 0.25 * r.take(1)[0], 0.25 * r.take(1)[0]
    for k, v in (('cv0', cv0), ('a', 0.09 * alpha), ('ct1', ct1), ('ct2', ct2)):
        out[k] = integers(v)
    assert not r.x[r.o :].any(), 'operators of the clusters L4 must vanish'
    out['WVT'] = reduce(Reader(np.fromfile(export + '/wvt.bin')).dense(5), D5, False)
    out['WS'] = reduce(Reader(np.fromfile(export + '/ws.bin')).dense(4), D4, True)
    plaquette_basis(basis, out)
    return out


def convert_2d(theta, basis):
    r, out = Reader(np.fromfile(theta)), {}
    for name in ('O4', 'O4b', 'WP', 'WB', 'O4R'):
        out[name] = reduce(r.dense(4), D4, True)
    r.pair('MH2D', out)
    for name in ('O6b', 'W6b'):
        out[name] = reduce(r.six(), D6, True)
    plaquette_basis(basis, out)
    return out


def main():
    model, theta, basis, scale, folder = sys.argv[1:6]
    t = Fr(scale)
    shift = {k: float(v) for k, v in (a.split('=') for a in sys.argv[6:])}
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, 'parameters.npz'), **(convert_3d if model == '3D' else convert_2d)(theta, basis))
    if model == '3D':
        assert float(t) == np.fromfile(theta + '/theta.bin', count=3)[2]
        couplings = dict(g=str(t * Fr(63, 100)), h=str(t * Fr(9, 100)))
    else:
        couplings = dict(g=str(t * Fr(6551, 10000)))
    json.dump(dict(model=model, **couplings, bits=BITS, shift=shift), open(os.path.join(folder, 'certificate.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
