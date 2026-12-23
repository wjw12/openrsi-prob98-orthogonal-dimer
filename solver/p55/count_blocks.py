"""Dimensions of the blocks (outer spin Se, triplets n, total spin J, two reflection signs) of L1 and of the spin blocks of L2_V."""
from new_operators import *
install()
C.check_reflections('L1', '3D')
sites, gens = (C.DIMER,) * 9, C.dimer_generators('L1', '3D', 9)
chis = list(C.product((1, -1), repeat=2))
dim = {S: C.exact_dimensions(sites, gens, S, chis) for S in range(10)}
blocks = {(Se, n, J, chi): sum(dim[S][chi] for S in range(abs(J - Se), min(J + Se, 9) + 1)) for Se, n in ((0, 0), (1, 1), (0, 2), (1, 2), (2, 2)) for J in range(10 + Se) for chi in chis}
copies = {(0, 0): 1, (1, 1): 2, (0, 2): 1, (1, 2): 1, (2, 2): 1}
print('L1 blocks', sum(v > 0 for v in blocks.values()), 'largest', max(blocks.values()), max(blocks, key=blocks.get), 'states', sum(copies[k[:2]] * (2 * k[2] + 1) * v for k, v in blocks.items()), '=', 4**11)
eight = {S: C.exact_dimensions((C.DIMER,) * 8, [], S, [()])[()] for S in range(9)}
print('L2_V blocks', eight, 'states', sum((2 * S + 1) * v for S, v in eight.items()), '=', 4**8)
