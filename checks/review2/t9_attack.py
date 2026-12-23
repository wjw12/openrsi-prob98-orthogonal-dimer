"""Damaged data against check.py in a fast mode: only the blocks of high spin (S >= 6 or 7), where the undamaged eigenvalues are large, so
that only the handling of errors can reject. NaN, infinity, wrong size, wrong symmetry class, for every array of parameters.npz."""
import sys, os, json, io, contextlib, shutil, tempfile
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, 'run')
import check as K
np.seterr(all='ignore')
raw = dict(np.load('run/parameters.npz')); info = json.load(open('run/certificate.json'))
base = tempfile.mkdtemp(dir='.', prefix='tmp_attack_')
labels = [(None,) * 4, (None, None, None, 1), (None, 0, None, 2), (0, 1, 2, 2), (1, 1, 0, 0), (2, 0, 1, 2)]
from itertools import product as prod_
K.product = lambda *a, repeat=1: iter(labels) if a == ((None, 0, 1, 2),) and repeat == 4 else prod_(*a, repeat=repeat)
old = K.sector_bases
def quick(P):
    rep = K.Report(P); real = range
    for c in ('L2_V', 'L2_H'):
        K.range = lambda *a: real(6, 9) if a == (9,) else real(*a)
        K.run_L2(c, P, rep)
    K.range = real
    K.plain_bases.cache_clear()
    K.sector_bases = lambda sites, S, gens, only=None: old(sites, S, gens, only) if S >= (6 if len(sites) == 4 else 0) else {}
    for c in ('L3_3D', 'L3_2D'): K.run_L3(c, P, rep)
    K.sector_bases = lambda sites, S, gens, only=None: old(sites, S, gens, only) if S >= 7 and only == (1, 1) else {}
    K.run_L1('L1', P, rep)
    K.sector_bases = old
    return {k: float(f'{v:.3g}') for k, v in rep.low.items()}
def attempt(label, arrays=None, inf=None):
    d = dict(raw); d.update(arrays or {}); d = {k: v for k, v in d.items() if v is not None}
    np.savez(base + '/parameters.npz', **d); json.dump({**info, **(inf or {})}, open(base + '/certificate.json', 'w'))
    K.sector_bases, K.range = old, range
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out): r = 'ACCEPTED ' + str(quick(K.Parameters(base)))
    except SystemExit as e: r = 'rejected: ' + str(e)
    except Exception as e: r = 'rejected: ' + type(e).__name__ + ' ' + str(e)[:80]
    print(f'{label}: {r}', flush=True)
attempt('undamaged')
def put(k, i, x):
    v = raw[k].astype(float).copy(); v.reshape(-1)[i] = x; return v
for k in raw:
    n = raw[k].size
    for i in sorted({0, n // 2, n - 1}): attempt(f'{k}[{i}] = nan', {k: put(k, i, np.nan)})
    attempt(f'{k}[last] = inf', {k: put(k, n - 1, np.inf)})
    attempt(f'{k} missing', {k: None})
for k in ('WVT', 'WS'):
    attempt(f'{k} all zero (allowed)', {k: raw[k] * 0}); attempt(f'{k} one entry changed by 0.01', {k: put(k, 5, 2.0**48 * 0.01)}); attempt(f'{k} too long', {k: np.append(raw[k], 1)})
for s in (float('nan'), float('inf'), -1e-7, 0.0, 1e-13, 1.0): attempt(f'all shifts {s}', None, {'shift': {c: s for c in info['shift']}})
shutil.rmtree(base)
