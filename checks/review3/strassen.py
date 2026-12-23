import numpy as np
rng = np.random.default_rng(1); U = 2.0**-53; n = 1500
gam = lambda k: (1 + 1e-6) * k * U / (1 - k * U)
def st(A, B, lev):
    if lev == 0: return A @ B
    h = len(A) // 2; a, b, c, d = A[:h, :h], A[:h, h:], A[h:, :h], A[h:, h:]; e, f, g, i = B[:h, :h], B[:h, h:], B[h:, :h], B[h:, h:]
    s = lambda x, y: st(x, y, lev - 1)
    p1, p2, p3, p4, p5, p6, p7 = s(a + d, e + i), s(c + d, e), s(a, f - i), s(d, g - e), s(a + b, i), s(c - a, e + f), s(b - d, g + i)
    return np.block([[p1 + p4 - p5 + p7, p3 + p5], [p2 + p4, p1 - p2 + p3 + p6]])
A, X = rng.standard_normal((2, n, n)); d = 2.0 ** -rng.integers(0, 40, n)
bound = 2 * gam(n) * (d[:, None] * (np.abs(A) @ np.abs(X)) * d)
for lev in (0, 1, 2):
    C = st(A, X, lev); D = st(d[:, None] * A, X * d, lev)
    print('levels of Strassen', lev, 'test passes:', bool((np.abs(D - d[:, None] * C * d) <= bound).all()))
