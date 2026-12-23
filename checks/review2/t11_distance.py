"""Bounds of check.py on the distance of WVT and WS to their class, against the true distance from own projections, for damaged coefficients."""
import sys
sys.dont_write_bytecode = True; sys.path.insert(0, 'run')
from mine import *
import mine, check as K
np.seterr(all='ignore'); rng = np.random.default_rng(7)
def put(X):
    return K.full_matrix(X)
P = K.Parameters('run'); four, five = (K.DIMER,) * 4, (K.DIMER,) * 5
for size in (0, 1e-12, 1e-6, 1e-3):
    for name, sites in (('WS', four), ('WVT', five)):
        r = np.round(raw[name] + size * 2.0**48 * rng.standard_normal(raw[name].shape))
        P.raw = {name: r}; X = P.load(name, sites); F = put(X); mine.raw = {name: r}; G = decode(name, DIM, len(sites))
        if name == 'WS':
            fr = [(1, ((0, 0), (1, 0), (2, 0), (3, 0))), (1, ((2, 1), (3, 0), (0, 1), (1, 0))), (-1, ((0, 0), (1, 1), (2, 0), (3, 1))), (-1, ((2, 1), (3, 1), (0, 1), (1, 1)))]
            E = sum(s * in_frame(F, f, (0, 1, 2, 3)) for s, f in fr) / 4; E[0] = 0; E[:, 0] = 0; err = X.err; extra = ''
        else:
            A = [np.einsum('iajb,ba->ij', F.reshape(256, 4, 256, 4), t) / 2 for t in T]; E = heis(A, T)
            err = 1.000001 * (X.err + np.linalg.norm(F - E)); extra = ''
        print(name, 'damage', size, 'own matrix - stored', f'{abs(F-G).max():.0e}', 'true distance (Frobenius)', f'{np.linalg.norm(F-E):.3e}', 'bound', f'{err:.3e}', flush=True)
mine.raw = raw
print('WVTz of check.py against own A^z', abs(put(P.op['WVTz']) - np.einsum('iajb,ba->ij', local('WVT').reshape(256, 4, 256, 4), T[0]) / 2).max(), 'err', P.op['WVTz'].err, 'WVT err', P.op['WVT'].err, 'WS err', P.op['WS'].err)
