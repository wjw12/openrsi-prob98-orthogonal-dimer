"""Straight line between two checkpoints, evaluated at scale t. Usage: interpolate.py <a> <b> <t> <out>"""
import sys
import numpy as np
def load(f):
    r = open(f, 'rb').read()
    n = int(np.frombuffer(r, np.uint64, 2)[1])
    p = np.zeros(555458)
    p[:n] = np.frombuffer(r, float, n, 24)
    return np.frombuffer(r, float, 1, 16)[0], p
(ta, a), (tb, b), t = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
s = (t - ta) / (tb - ta)
with open(sys.argv[4], 'wb') as o:
    o.write(np.array([0, len(a)], np.uint64).tobytes() + np.array([t]).tobytes() + ((1 - s) * a + s * b).tobytes())
print('t = %.5f and %.5f, weight of the second %.3f, |a| %.3f |b - a| %.3f' % (ta, tb, s, np.linalg.norm(a), np.linalg.norm(b - a)))
