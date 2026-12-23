import re, sys, numpy as np
from scipy.optimize import least_squares
def series(path, t):
    out, on = [], False
    for line in open(path):
        if line.startswith('couplings'): on = abs(float(line.split('t =')[1]) - t) < 1e-6; continue
        if line.startswith('end t='): on = abs(float(line.split()[1][2:]) - t) > 1e-6 and t > float(line.split()[1][2:]); continue
        m = re.match(r'(init|it)\s+(\d+) phi=(\S+)', line)
        if on and m: out.append(float(m.group(3)))
    return np.array(out)
def fit(phi, skip):
    y = phi[skip:]; k = np.arange(len(y))
    best = None
    for model in ('floor + geometric', 'geometric to zero', 'floor + power'):
        if model == 'floor + geometric': f = lambda p: p[0] + p[1] * np.exp(-p[2] * k); p0 = [y[-1] * .8, y[0] - y[-1], .05]
        elif model == 'geometric to zero': f = lambda p: p[0] * np.exp(-p[1] * k); p0 = [y[0], .01]
        else: f = lambda p: p[0] + p[1] * (k + 1.0) ** (-p[2]); p0 = [y[-1] * .5, y[0], .5]
        r = least_squares(lambda p: (f(p) - y) / y, p0)
        print(f'   {model:20s} rms relative misfit {np.sqrt(np.mean(r.fun**2)):.4f}  parameters {r.x}')
for path, t, skip in [(a, float(b), int(c)) for a, b, c in zip(sys.argv[1::3], sys.argv[2::3], sys.argv[3::3])]:
    phi = series(path, t)
    print(path, t, 'points', len(phi), 'last', phi[-1])
    fit(phi, skip)
