"""Own lowest eigenvalues against the certified bounds and dimensions printed by check.py."""
import re, glob, numpy as np
log = {}
for l in open('../p56/cert990/check_linux.log'):
    m = re.search(r'L1 Se=(\d+) n=(\d+) J=(\d+) \((-?\d+), (-?\d+)\): dimension (\d+), lowest eigenvalue >= (\S+);', l)
    if m: log[tuple(int(m[i]) for i in (2, 1, 3, 4, 5))] = (int(m[6]), float(m[7]))
ok = 0
for f in sorted(glob.glob('spec_L1/*.npy')):
    k = tuple(map(int, f[8:-4].split('_'))); e = np.load(f)
    if k in log:
        assert len(e) == log[k][0] and (e[0] > log[k][1]); ok += 1
        print('n Se J chi', k, 'dimension', len(e), 'own lowest', f'{e[0]:.4e}', 'certified', log[k][1])
    elif e[0] < 0.1: print('n Se J chi', k, 'dimension', len(e), 'own lowest', f'{e[0]:.4e}', '(not printed by check.py)')
    assert np.sort(np.where(abs(e) < 1e-14, 1, e))[0] > 2e-7
print(ok, 'printed blocks compared, files in all', len(glob.glob('spec_L1/*.npy')))
s = np.load('spec_L2_V.npz'); print('L2_V lowest', {k: float(f'{np.sort(np.where(abs(s[k])<1e-15, 1, s[k]))[0]:.4e}') for k in s.files})
