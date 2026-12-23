"""check.py's own L1 code for couplings above the claim, sector (1, 1) only: must be rejected."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, 'run')
import check as K, numpy as np
from fractions import Fraction as Fr
np.seterr(all='ignore')
P = K.Parameters('run')
P.exact['g'], P.exact['h'] = Fr(sys.argv[1]), Fr(sys.argv[2])
if len(sys.argv) > 3: P.shift = {c: float(sys.argv[3]) for c in P.shift}
print('g, h', P.exact['g'], P.exact['h'], 'lattice sum', K.check_lattice_sum('3D'), flush=True)
old = K.sector_bases
K.sector_bases = lambda sites, S, gens, only=None: old(sites, S, gens, only) if only == (1, 1) else {}
rep = K.Report(P); K.run_L1('L1', P, rep); print('sector (1, 1) positive', rep.low)
