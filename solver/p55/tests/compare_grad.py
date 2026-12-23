"""Compares phi and the gradient written by grad_p54 and grad_p55. Usage: compare_grad.py <folder>"""
import sys
import numpy as np
a, b = (np.fromfile(sys.argv[1] + f) for f in ('/g54.bin', '/g55.bin'))
n = len(a)
print('phi %.12e %.12e relative difference %.1e' % (a[0], b[0], abs(b[0] / a[0] - 1)))
print('gradient over the %d old parameters: |g| %.8e, |difference| %.1e, largest %.1e' % (n - 1, np.linalg.norm(a[1:]), np.linalg.norm(a[1:] - b[1:n]), abs(a[1:] - b[1:n]).max()))
print('gradient of the new parameters: WVT %.4e, WS %.4e' % (np.linalg.norm(b[n : n + 2529]), np.linalg.norm(b[n + 2529 :])), len(b) - n)
