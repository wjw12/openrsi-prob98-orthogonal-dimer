"""Without C9 the checker must agree with ../../extended/certificate/check.py. Usage: zero_operators.py folder
folder: a certificate with model 3D or 2D and the extended check.py.
1. Both checkers run on the same folder and their outputs are compared line by line, without the times.
For model 3D also
2. L1 with the model 3D+C9 and all operators of C9 equal to zero: the bounds of all printed blocks agree with those of the first run.
3. C9 with all its additional operators equal to zero is L2_V times the identity of dimer 8."""

import os, re, shutil, subprocess, sys, tempfile
import numpy as np

here, folder = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
sys.path.insert(0, os.path.join(here, '..', 'certificate'))
import check as K

np.seterr(all='ignore')
bad = 0


def expect(what, ok, info=''):
    global bad
    bad += not ok
    print('ok   ' if ok else 'WRONG', what, '|', info, flush=True)


def output(file, *names):
    r = subprocess.run([sys.executable, '-B', file, *names], capture_output=True, text=True)
    print(file, *names, 'exit code', r.returncode, '\n' + r.stdout, r.stderr, flush=True)
    return r.returncode, [re.sub(r'\[ *\d+ s\]', '', x).strip() for x in r.stdout.splitlines()]


def with_zeros(tmp):
    raw = dict(np.load(os.path.join(folder, 'parameters.npz')))
    size = lambda sites: sum(n * (n + 1) // 2 for (J, M), u in K.coupled_basis(sites).items() if J == M for n in [len(u)])
    D4, P1 = (K.DIMER,) * 4, (K.PLAQUETTE,)
    sites = {name: D4 for name in ('PA', 'PB') + K.WALLS_9}
    sites.update({f'G5.{i}': D4 + (K.DIMER,) for i in range(8)})
    sites.update({'G5.8': D4 + (K.TRIPLET,), 'X.one': D4 + (K.TRIPLET,), 'X.two': D4 + (K.TWO_TRIPLETS,), 'M9': P1 * 2})
    sites.update({f'M9.{kind}{c}': P1 for kind in ('PQ', 'QP') for c in range(3)})
    raw.update({name: np.zeros(size(s), np.int64) for name, s in sites.items()})
    np.savez_compressed(os.path.join(tmp, 'parameters.npz'), **raw, **{'M9.QQ': np.zeros(3, np.int64)})
    text = open(os.path.join(folder, 'certificate.json')).read()
    open(os.path.join(tmp, 'certificate.json'), 'w').write(text.replace('"3D"', '"3D+C9"').replace('"L2_V"', '"C9"'))
    shutil.copy(os.path.join(here, '..', 'certificate', 'check.py'), tmp)


with tempfile.TemporaryDirectory() as tmp:
    for name in ('parameters.npz', 'certificate.json'):
        shutil.copy(os.path.join(folder, name), tmp)
    shutil.copy(os.path.join(here, '..', 'certificate', 'check.py'), tmp)
    code, new = output(os.path.join(tmp, 'check.py'))
code0, old = output(os.path.join(folder, 'check.py'))
diff = [(a, b) for a, b in zip(new, old) if a != b]
for a, b in diff:
    print('nine:    ', a, '\nextended:', b)
expect('same output without C9', code == code0 == 0 and len(new) == len(old) and not diff and new[-1].startswith('PROVED'), f'{len(new)} and {len(old)} lines, {len(diff)} differ')

if new[0].startswith('3D'):
    with tempfile.TemporaryDirectory() as tmp:
        with_zeros(tmp)
        code, zero = output(os.path.join(tmp, 'check.py'), 'L1')
        bound = lambda lines: {m[1]: (int(m[2]), float(m[3])) for x in lines for m in [re.match(r'(L1 .*): dimension (\d+), lowest eigenvalue >= (\S+);', x)] if m}
        a, b = bound(zero), bound(old)
        worst = max(abs(a[k][1] - b[k][1]) for k in b)
        expect('L1 with X1 = X2 = 0', a.keys() == b.keys() and all(a[k][0] == b[k][0] for k in b) and worst < 1e-10, f'{len(b)} printed blocks, largest difference of the bounds {worst:.1e}')
        P, P0 = K.Parameters(tmp), K.Parameters(folder)
    low = {}
    K.Report.block = lambda s, c, name, copies, A, *e: low.update({(c, name): np.linalg.eigvalsh(np.tril(A) + np.tril(A, -1).T)[0]})
    bases = K.sector_bases
    K.sector_bases = lambda sites, S, gens, *a: bases(sites, S, gens, *a) if S > 3 else {}
    K.run_L2('L2_V', P0, K.Report(P0))
    K.run_L2('C9', P, K.Report(P))
    cube = {S: low['L2_V', f'S={S}'] for S in (4, 5, 6, 7, 8)}
    one = max(abs(low['C9', f'S={S} (-1,)'] - cube[S]) for S in cube)
    three = max(abs(low['C9', f'S={S} (1,)'] - min(cube[T] for T in (S - 1, S, S + 1) if T in cube)) for S in range(5, 10))
    expect('C9 with its additional operators equal to zero is L2_V times the identity', max(one, three) < 1e-12, f'largest difference of the lowest eigenvalues {one:.1e} (dimer 8 a singlet), {three:.1e} (triplet)')
print('all tests as expected' if not bad else f'{bad} WRONG')
sys.exit(bad)
