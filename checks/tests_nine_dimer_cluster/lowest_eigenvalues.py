#!/usr/bin/env python3
"""Lowest eigenvalue of every block, in ordinary floating-point arithmetic, to choose the bounds for make_certificate.py.
Usage: lowest_eigenvalues.py folder cluster ...   (folder: a certificate with any bounds)"""

import os, sys
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'certificate'))
import check as K

np.seterr(all='ignore')
MOVE = 1e-5  # blocks with an eigenvalue below -MOVE are printed as -inf


def lowest(A):
    if len(A) < 1000:
        return float(np.linalg.eigvalsh(A)[0])
    A[np.diag_indices(len(A))] += MOVE
    L, info = dpotrf(A, lower=1, overwrite_a=1)
    if info:
        return -np.inf
    solve = lambda x: solve_triangular(L, solve_triangular(L, x, lower=True, check_finite=False), lower=True, trans=1, check_finite=False)
    return 1 / float(eigsh(LinearOperator(L.shape, solve, dtype=float), k=1, which='LA', return_eigenvectors=False, tol=1e-7)[0]) - MOVE


def block(s, c, name, copies, A, build, op, basis):
    s.total[c] += copies * len(A)
    found.append((lowest(A), name))
    print(f'{c} {name}: dimension {len(A)}, lowest eigenvalue {found[-1][0]:.6e}, errors {build + op + basis:.1e}', flush=True)


K.Report.block = block
P = K.Parameters(sys.argv[1])
for c in sys.argv[2:]:
    found, rep = [], K.Report(P)
    {'L1': K.run_L1, 'L2': K.run_L2, 'C9': K.run_L2, 'L3': K.run_L3}[c[:2]](c, P, rep)
    print(f'{c}: lowest eigenvalue {min(found)[0]:.6e} in {min(found)[1]}, {rep.total[c]} states')
