"""All blocks of L1 and L2_V of ../certificate/check.py compared with p55/dense_blocks.py, which builds them with V^+ from the matrix A^+
and in ordinary floating point; and the dimensions compared with binomial coefficients. Usage: compare_blocks.py folder dense_blocks.log"""

import re, sys, os, numpy as np
from collections import defaultdict
from math import comb
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'certificate'))
import check as K

np.seterr(all='ignore')
bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


reference = {}
for line in open(sys.argv[2]):
    m = re.match(r'(L1|L2_V) (.*): dimension (\d+), lowest eigenvalue (\S+)', line)
    if m:
        reference[m[1], m[2]] = int(m[3]), float(m[4])


def lowest(A):
    if len(A) < 1500:
        return float(np.linalg.eigvalsh(A)[0])
    L, info = dpotrf(A, lower=1)
    if info:
        return -np.inf
    solve = lambda x: solve_triangular(L, solve_triangular(L, x, lower=True, check_finite=False), lower=True, trans=1, check_finite=False)
    return 1 / float(eigsh(LinearOperator(L.shape, solve, dtype=float), k=1, which='LA', return_eigenvectors=False, tol=1e-9)[0])


worst, compared, total, dims = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)


def block(s, c, name, copies, A, *errors):
    n = len(A)
    total[c] += copies * n
    dims[c, name.split(' (')[0]] += n
    low = lowest(A)
    d, ref = reference[c, name]
    worst[c] = max(worst[c], abs(low - ref) / max(ref, 1e-6))
    compared[c] += 1
    if d != n or abs(low - ref) > 1e-6 * ref or n > 11000 or ref < 3e-6:
        expect(f'{c} {name}: dimension {n}', d == n and abs(low - ref) <= 1e-6 * ref, f'lowest eigenvalue {low:.6e}, dense_blocks {ref:.6e}')


K.Report.block = block
P = K.Parameters(sys.argv[1])
K.run_L2('L2_V', P, K.Report(P))
K.run_L1('L1', P, K.Report(P))
for c in ('L2_V', 'L1'):
    expect(f'{c}: lowest eigenvalues of {compared[c]} blocks', compared[c] == sum(k[0] == c for k in reference), f'largest relative difference {worst[c]:.1e} (six decimals are printed in the log)')
multiplets = lambda dimers, S: comb(2 * dimers, dimers - S) - (comb(2 * dimers, dimers - S - 1) if S < dimers else 0)
ok = True
for (c, name), n in dims.items():
    q = dict((k, int(v)) for k, v in (x.split('=') for x in name.split()))
    want = multiplets(8, q['S']) if c == 'L2_V' else sum(multiplets(9, S) for S in range(10) if abs(S - q['Se']) <= q['J'] <= S + q['Se'])
    ok &= n == want
expect('dimensions summed over the reflection signs equal the binomial formula', ok, f'{len(dims)} spins')
expect('dimensions with multiplicity', total['L1'] == 4**11 and total['L2_V'] == 4**8, f'L1 {total["L1"]} = 4^11, L2_V {total["L2_V"]} = 4^8')
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
