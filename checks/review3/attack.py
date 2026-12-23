# altered copies of the single-layer certificate; every one should be rejected
import json, os, shutil, subprocess, sys, numpy as np
src, base = 'single_layer', 'attack'; os.makedirs(base, exist_ok=True)
raw = dict(np.load(src + '/parameters.npz')); info = json.load(open(src + '/certificate.json')); code = open(src + '/check.py').read()
def f(k, i, v, fl=False):
    def g(r, j, c):
        a = r[k].astype(float) if fl else r[k].copy(); a[i] = v if fl else a[i] + v; r[k] = a; return c
    return g
def cert(**kw):
    def g(r, j, c): j.update({k: v for k, v in kw.items() if k != 'shift'}); j['shift'].update(kw.get('shift', {})); return c
    return g
def text(a, b):
    def g(r, j, c): assert c.count(a) == 1, (a, c.count(a)); return c.replace(a, b)
    return g
one = 2**48
cases = {
 'unchanged': (lambda r, j, c: c, ['L2_H']),
 'W6b_plus_1e-3': (f('W6b', 5000, int(1e-3 * one)), ['L2_H']),
 'WP_plus_1e-3': (f('WP', 60, int(1e-3 * one)), ['L2_H']),
 'MH2D_PQ1_minus_1e-4': (f('MH2D.PQ1', 0, int(1e-4 * one)), ['L2_H']),
 'MH2D_PQ1_plus_minus': (f('MH2D.PQ1', 0, -int(1e-4 * one)), ['L3_2D']),
 'QQ_minus_1e-3': (f('MH2D.QQ', 5, -int(1e-1 * one)), ['L3_2D']),
 'W6b_nan': (f('W6b', 5000, np.nan, True), ['L2_H']),
 'MH2D_nan': (f('MH2D', 100, np.nan, True), ['L3_2D']),
 'QQ_nan': (f('MH2D.QQ', 5, np.nan, True), ['L3_2D']),
 'PQ2_inf': (f('MH2D.PQ2', 3, np.inf, True), ['L3_2D']),
 'V1_nan': (f('V1', 3, np.nan, True), ['L2_H']),
 'V1_altered': (f('V1', 3, int(1e-3 * one)), ['L2_H']),
 'shift_too_large': (cert(shift={'L2_H': 3.9e-7}), ['L2_H']),
 'shift_negative': (cert(shift={'L2_H': -1e-7}), ['L2_H']),
 'shift_nan': (cert(shift={'L2_H': float('nan')}), ['L2_H']),
 'bits_47': (cert(bits=47), ['L2_H']),
 'weight_L2_H': (text("'L2_H': Fr(1, 4)", "'L2_H': Fr(1, 2)"), ['L2_H']),
 'weight_in_L3': (text("(Fr(1, 2), '1', 'MH2D', P(u, k) + P(v, k)) for u, v, k in ((0, 1, 0), (2, 3, 0), (0, 2, 3), (1, 3, 3))", "(Fr(1, 2), '1', 'MH2D', P(u, k) + P(v, k)) for u, v, k in ((0, 1, 0), (2, 3, 0), (0, 2, 3), (1, 3, 1))"), ['L3_2D']),
 'frame_flip_WB': (text("'WB', ((4, 1), (1, 0), (2, 1), (7, 0))", "'WB', ((4, 0), (1, 0), (2, 1), (7, 0))"), ['L2_H']),
 'O6b_sign': (text("Fr(1 if r < 2 else -1), '1', O6, F", "Fr(1), '1', O6, F"), ['L2_H']),
 'anchors_all_sites_only_even': (text("return ((0, 0, 0),) if model == '2D' and name != 'L1' else", "return ((0, 0, 0),) if model == '2D' else"), ['L2_H']),
 'nonsymmetric_operator': (text("X.mats = {M: (m + m.T) / 2 for M, m in X.mats.items()}", "X.mats = {M: m + 1e-3 * np.triu(m, 1) for M, m in X.mats.items()}"), ['L2_H']),
 'not_spin_invariant': (text("X.mats = {M: (m + m.T) / 2 for M, m in X.mats.items()}", "X.mats = {M: (m + m.T) / 2 * (1 + 1e-3 * (M == 1)) for M, m in X.mats.items()}"), ['L2_H']),
}
def make(name):
    r, j, c = dict(raw), json.loads(json.dumps(info)), code; c = cases[name][0](r, j, c)
    d = f'{base}/{name}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); np.savez(d + '/parameters.npz', **r); json.dump(j, open(d + '/certificate.json', 'w')); open(d + '/check.py', 'w').write(c); return d
for name in sys.argv[1:] or cases:
    p = subprocess.run([sys.executable, '-W', 'ignore', make(name) + '/check.py', *cases[name][1]], capture_output=True, text=True)
    last = [x for x in (p.stdout + p.stderr).splitlines() if x.strip()][-3:]
    print(f'{name}: exit {p.returncode}\n     ' + '\n     '.join(x[:260] for x in last), flush=True)
