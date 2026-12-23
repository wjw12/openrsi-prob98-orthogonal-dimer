import numpy as np
from numpy.linalg import eigh

I2 = np.eye(2)
sx = np.array([[0,1],[1,0]])/2
sy = np.array([[0,-1j],[1j,0]])/2
sz = np.array([[1,0],[0,-1]])/2
S1 = [np.kron(sx, I2), np.kron(sy, I2), np.kron(sz, I2)]
S2 = [np.kron(I2, sx), np.kron(I2, sy), np.kron(I2, sz)]
T = [S1[a] + S2[a] for a in range(3)]
PT = sum(S1[a] @ S2[a] for a in range(3)) + 0.75 * np.eye(4)

def op_on_dimer(M, d, N=4):
    res = np.array([[1.0]], dtype=complex)
    for i in range(N):
        res = np.kron(res, M if i == d else np.eye(4))
    return res

def dot_dimers(A_list, d1, B_list, d2, N=4):
    H = np.zeros((4**N, 4**N), dtype=complex)
    for a in range(3):
        res = np.array([[1.0]], dtype=complex)
        for i in range(N):
            if i == d1: res = np.kron(res, A_list[a])
            elif i == d2: res = np.kron(res, B_list[a])
            else: res = np.kron(res, np.eye(4))
        H += res
    return H

H_pt = sum(op_on_dimer(PT, i) for i in range(4))
H_tri_in = (dot_dimers(S2, 0, T, 1) + dot_dimers(S2, 1, T, 2) +
            dot_dimers(S1, 2, T, 3) + dot_dimers(S1, 3, T, 0))
Stot = [sum(op_on_dimer(T[a], i) for i in range(4)) for a in range(3)]
S2_tot = sum(Stot[a] @ Stot[a] for a in range(3))

for g in [0.63, 0.66, 0.70]:
    H = (H_pt + g * H_tri_in).real
    w, v = eigh(H)
    print(f"\n=== 4-dimer empty plaquette h_Q(g={g:.2f}) ===")
    for k in range(15):
        s2_val = np.real(v[:, k].conj() @ (S2_tot @ v[:, k]))
        S_val = int(round((-1 + np.sqrt(1 + 4 * max(s2_val, 0))) / 2))
        print(f"  state {k:2d}: E = {w[k]:+.6f}  (S={S_val})")
