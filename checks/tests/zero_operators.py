"""With WVT = WS = 0 the extended checker must agree with the original one. Usage: zero_operators.py folder
folder: a certificate without WVT and WS, with the original check.py. Both checkers run on the same numbers, the extended one with
WVT = WS = 0, and their outputs are compared line by line, without the times."""

import os, re, shutil, subprocess, sys, tempfile
import numpy as np

here, folder = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]


def output(file):
    r = subprocess.run([sys.executable, '-I', '-B', file], capture_output=True, text=True)
    print(file, 'exit code', r.returncode, '\n' + r.stdout, r.stderr, flush=True)
    return r.returncode, [re.sub(r'\[ *\d+ s\]', '', x).strip() for x in r.stdout.splitlines()]


with tempfile.TemporaryDirectory() as tmp:
    raw = dict(np.load(os.path.join(folder, 'parameters.npz')))
    np.savez_compressed(os.path.join(tmp, 'parameters.npz'), **raw, WVT=np.zeros(8524, np.int64), WS=np.zeros(750, np.int64))
    shutil.copy(os.path.join(folder, 'certificate.json'), tmp)
    shutil.copy(os.path.join(here, '..', 'certificate', 'check.py'), tmp)
    code, new = output(os.path.join(tmp, 'check.py'))
code0, old = output(os.path.join(folder, 'check.py'))
diff = [(a, b) for a, b in zip(new, old) if a != b]
for a, b in diff:
    print('extended:', a, '\noriginal:', b)
ok = code == code0 == 0 and len(new) == len(old) and not diff and new[-1].startswith('PROVED')
print('ok   ' if ok else 'WRONG', f'{len(new)} and {len(old)} lines, {len(diff)} differ')
sys.exit(not ok)
