"""Complete spectra of the blocks that check.py assembles, against the spectra from own code (spec_L1/, spec_L2_V.npz). Argument: L2_V or chi1,chi2."""
import sys, re, os
import numpy as np
from scipy.linalg import eigvalsh
sys.dont_write_bytecode = True
sys.path.insert(0, 'run')
import check as K
P = K.Parameters('run')
class R(K.Report):
    def block(s, cluster, name, copies, A, build, operator, basis):
        if cluster == 'L1':
            Se, n, J, a, b = map(int, re.match(r'Se=(\d+) n=(\d+) J=(\d+) \((-?\d+), (-?\d+)\)', name).groups()); f = f'spec_L1/{n}_{Se}_{J}_{a}_{b}.npy'
            if not os.path.exists(f): return
            mine = np.load(f)
        else: mine = np.load('spec_L2_V.npz')['S' + name[2:]].copy()
        e = eigvalsh(A, lower=True, overwrite_a=True, check_finite=False)
        if cluster == 'L2_V' and name == 'S=0' or cluster == 'L1' and n == Se == J == 0 and (a, b) == (-1, -1):   # check.py adds the projector on Phi
            i = np.argmin(abs(mine)); print('   own eigenvalue of Phi', mine[i]); mine[i] = 1.0; mine.sort()
        print(cluster, name, 'dim', len(e), len(mine), 'lowest', e[0], mine[0], 'largest difference in the spectrum', np.abs(e - mine).max() if len(e) == len(mine) else 'DIM', 'claimed error', f'{build + operator + basis:.1e}', flush=True)
rep = R(P)
if sys.argv[1] == 'L2_V': K.run_L2('L2_V', P, rep)
else:
    chi = tuple(map(int, sys.argv[1].split(','))); old = K.sector_bases
    K.sector_bases = lambda sites, S, gens, only=None: old(sites, S, gens, only) if only == chi else {}
    K.run_L1('L1', P, rep)
