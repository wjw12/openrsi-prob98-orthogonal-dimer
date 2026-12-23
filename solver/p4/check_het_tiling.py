#!/usr/bin/env python3
"""Exact lattice-sum cancellation of the operators that use 12 states on the central plaquettes of L4_2D.

Independent of phase50.cpp: positions, coefficients and rotations are written out here from the geometry.
An operator basis element is |rows><cols| on an ordered list of plaquettes. Its 90-degree rotation multiplies it by
the signs of R90 and maps the kept states 9..11 <-> 12..14 (the pair of triplets with eigenvalues +i, -i).
All arithmetic is in Fractions. The remaining operators do not change between --het and the default.
"""
import itertools, random, sys
from collections import defaultdict
from fractions import Fraction as F
import numpy as np

K6 = [0, 1, 2, 6, 7, 8]
K12 = K6 + [9, 10, 11, 12, 13, 14]

def rotation_table():
    """R90 on the 12 kept states as {column k: (row, sign)}, read from the basis file and checked to be a signed permutation."""
    V = np.fromfile('rdm23_basis.bin').reshape(23, 256)
    perm = np.zeros(256, int)
    for s in range(256):
        t = 0
        for d, (src, flip) in enumerate(zip((1, 2, 3, 0), (0, 1, 0, 1))):
            b = [(s >> (2 * src)) & 1, (s >> (2 * src + 1)) & 1]
            if flip: b.reverse()
            t |= b[0] << (2 * d) | b[1] << (2 * d + 1)
        perm[s] = t
    R = np.einsum('ax,bx->ab', V[:, perm], V)
    table = {}
    for k in K12:
        r = int(np.argmax(abs(R[:, k]))); sign = 1 if R[r, k] > 0 else -1
        e = np.zeros(23); e[r] = sign
        assert abs(R[:, k] - e).max() < 1e-10, k
        table[k] = (r, sign)
    for k in (0, 1): assert table[k] == (k, 1)
    for k in (2, 6, 7, 8): assert table[k] == (k, -1)
    return table

T = rotation_table()

def rotate(states, k):
    """R90^k applied to a list of kept states. Labels ('q', n) for discarded spin classes are invariant."""
    sign, out = 1, list(states)
    for _ in range(k % 4):
        for i, s in enumerate(out):
            if isinstance(s, int):
                out[i], sg = T[s]; sign *= sg
    return out, sign

def add(total, sites, rows, cols, coef, k):
    r, s1 = rotate(rows, k); c, s2 = rotate(cols, k)
    key = tuple(sorted(zip(sites, r, c), key=lambda t: t[0]))
    total[key] += coef * s1 * s2

def shift(b, dx, dy, k, L):
    """Lattice position of the plaquette at offset (dx, dy) plaquettes in a cluster rotated by k quarter turns."""
    for _ in range(k % 4): dx, dy = -dy, dx
    return ((b[0] + 2 * dx) % L[0], (b[1] + 2 * dy) % L[1])

RECT = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (0, 1), 4: (1, 1), 5: (2, 1)}   # L4_2D sites
BLOCK = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1)}                         # L3_2D sites
BLOCK_ROT = {0: (0, 1, 2, 3), 1: (1, 3, 0, 2), 2: (3, 2, 1, 0), 3: (2, 0, 3, 1)}  # image of slots 0..3 under k quarter turns
U7, Q = F(1, 7), F(1, 4)

def pair_terms_rect(name):
    if name == 'Uoc': return [((0, 1), 0), ((3, 4), 0), ((5, 4), 2), ((2, 1), 2)]
    if name == 'Uoo': return [((0, 3), 1), ((5, 2), 3)]
    return [((1, 4), 1)]

def pair_sum(name, rows, cols, L):
    """Sum over the lattice of one basis element of Uoc, Uoo or Ucc in L4_2D (+) and L2_H (-)."""
    total = defaultdict(F)
    # Ucc is symmetric under exchange of its plaquettes combined with a half turn: use the symmetrized element.
    if name == 'Ucc':
        r2, s1 = rotate(rows, 2); c2, s2 = rotate(cols, 2)
        elems = [(rows, cols, F(1, 2)), (r2[::-1], c2[::-1], F(s1 * s2, 2))]
    else: elems = [(rows, cols, F(1))]
    for b in itertools.product(range(L[0]), range(L[1])):
        odd = (b[0] + b[1]) & 1          # plaquettes at odd positions have a frame rotated by a quarter turn
        for o in (0, 1):                 # the two orientations of L4_2D and of L2_H
            g = o + odd                  # rotation of positions; states rotate by o relative to the local frame
            for r, c, w in elems:
                for (u, v), k in pair_terms_rect(name):
                    add(total, (shift(b, *RECT[u], g, L), shift(b, *RECT[v], g, L)), r, c, Q * U7 * w, k + o)
                P0, P1 = shift(b, 0, 0, g, L), shift(b, 1, 0, g, L)
                if name == 'Uoc':
                    add(total, (P0, P1), r, c, -2 * Q * U7 * w, o); add(total, (P1, P0), r, c, -2 * Q * U7 * w, o + 2)
                elif name == 'Uoo':
                    add(total, (P0, P1), r, c, -Q * U7 * w, o); add(total, (P1, P0), r, c, -Q * U7 * w, o + 2)
                else: add(total, (P0, P1), r, c, -Q * U7 * w, o)
    return total

def quad_sum(rows, cols, L, rotate_rect=True):
    total = defaultdict(F)
    for b in itertools.product(range(L[0]), range(L[1])):
        odd = (b[0] + b[1]) & 1
        for k in range(4):               # L3_2D, one per position, weight 1/4: -1/4 sum_k (rotated W4het)
            add(total, [shift(b, *BLOCK[s], odd, L) for s in BLOCK_ROT[k]], rows, cols, -Q * Q, k)
        for o in (0, 1):                 # L4_2D: +1/4 (W4het on the left block + half turn on the right block)
            add(total, [shift(b, *RECT[s], o + odd, L) for s in (0, 1, 3, 4)], rows, cols, Q * Q, o if rotate_rect else 0)
            add(total, [shift(b, *RECT[s], o + odd, L) for s in (5, 4, 2, 1)], rows, cols, Q * Q, o + 2 if rotate_rect else 0)
    return total

def main():
    rng = random.Random(1); q = [('q', n) for n in range(3)]
    for L in [(6, 6), (8, 6), (6, 8), (8, 8), (10, 6)]:
        for name, A, B in (('Uoc', K6, K12), ('Uoo', K6, K6), ('Ucc', K12, K12)):
            n = 0
            PP = [((a, b), (c, d)) for a in A for b in B for c in A for d in B]
            PQ = [((a, x), (c, x)) for a in A for c in A for x in q]; QP = [((x, b), (x, d)) for b in B for d in B for x in q]; QQ = [((x, y), (x, y)) for x in q for y in q]
            for r, c in rng.sample(PP, min(len(PP), 400)) + PQ + QP + QQ:
                tot = pair_sum(name, list(r), list(c), L); assert any(True for _ in tot); assert all(v == 0 for v in tot.values()), (name, r, c); n += 1
            print(f'box {L}: {name} {n} basis elements cancel exactly')
        for _ in range(400):
            r = [rng.choice(s) for s in (K6, K12, K6, K12)]; c = [rng.choice(s) for s in (K6, K12, K6, K12)]
            assert all(v == 0 for v in quad_sum(r, c, L).values()), (r, c)
        print(f'box {L}: W4het 400 random basis elements cancel exactly')
    # Negative control: leaving out the rotation of the states in L4_2D alone must break the cancellation.
    broken = 0
    for _ in range(50):
        r = [rng.choice(s) for s in (K6, K12, K6, K12)]; c = [rng.choice(s) for s in (K6, K12, K6, K12)]
        broken += any(v != 0 for v in quad_sum(r, c, (6, 6), rotate_rect=False).values())
    print(f'negative control: {broken} of 50 elements fail when L4_2D omits the state rotation')
    assert broken > 0

if __name__ == '__main__':
    main()
