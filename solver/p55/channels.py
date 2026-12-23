"""Splits the matrix written by channels into parts that are scalar, vector and quadrupole on the dimer e; norms in the units of the gradient of WV and WVT."""
import sys
import numpy as np
X = np.fromfile(sys.argv[1]).reshape(768, 768)
Tp = np.diag([2**0.5] * 2, -1)
T = [np.kron(t, np.eye(256)) for t in ((Tp + Tp.T) / 2, (Tp - Tp.T) / 2j, np.diag([-1.0, 0, 1]))]
C = lambda X: sum(t @ (t @ X - X @ t) - (t @ X - X @ t) @ t for t in T).real
a, b = C(X), None
b = C(a)
part = {'scalar': X - (8 * a - b) / 12, 'vector': (6 * a - b) / 8, 'quadrupole': (b - 2 * a) / 24}
print('sum of the parts - X: %.1e' % abs(sum(part.values()) - X).max())
for k, v in part.items():
    print('%-10s |gradient| %.4e' % (k, 3**0.5 * np.linalg.norm(v)))
