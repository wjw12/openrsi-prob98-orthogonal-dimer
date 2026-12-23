import numpy as np
from numpy.linalg import eigh

# Test exact Schur-complement RG on a 2-dimer vertical pair in 3D Koga at (g, h) = (0.63, 0.09)!
# Vertical pair A = {d0=(x,y,0), d1=(x,y,1)} (4 spins = 16 states)
# Vertical pair B = {d2=(x+1,y,0), d3=(x+1,y,1)} (4 spins = 16 states)
# Combined (A, B) = 4 dimers = 8 spins = 256 states!
I2 = np.eye(2)
sx = np.array([[0,1],[1,0]])/2
sy = np.array([[0,-1j],[1j,0]])/2
sz = np.array([[1,0],[0,-1]])/2
S1 = [np.kron(sx, I2), np.kron(sy, I2), np.kron(sz, I2)]
S2 = [np.kron(I2, sx), np.kron(I2, sy), np.kron(I2, sz)]
T = [S1[a] + S2[a] for a in range(3)]
PT = sum(S1[a] @ S2[a] for a in range(3)) + 0.75 * np.eye(4)

def kron_list(mats):
    res = np.array([[1.0]], dtype=complex)
    for m in mats: res = np.kron(res, m)
    return res

def dot2(A, d1, B, d2, N):
    H = np.zeros((4**N, 4**N), dtype=complex)
    for a in range(3):
        mats = [np.eye(4)] * N
        mats[d1] = A[a]; mats[d2] = B[a]
        H += kron_list(mats)
    return H

# Single vertical pair (N=2, dim=16): h_A = PT(0) + PT(1) + h * T(0).T(1)
# Note: in a 3D lattice with even Lz, vertical pairs tile z in blocks of 2:
#   intra-pair vertical bond gets 1.0 * h, inter-pair vertical bond gets 1.0 * h.
# Wait: each pair A has 4 horizontal neighbors (in-plane) + 2 vertical neighbors (z+-2)!
h = 0.09
g = 0.63
h_A_intra = (kron_list([PT, np.eye(4)]) + kron_list([np.eye(4), PT]) + h * dot2(T, 0, T, 1, 2)).real
wA, vA = eigh(h_A_intra)
print("Single vertical pair spectrum (h=0.09):")
for k in range(16):
    print(f"  k={k:2d}: E = {wA[k]:.6f}")

# Test keeping d_eff = 7 (vacuum + 6 single-triplons) vs d_eff = 8 (+ vertical singlet)
# On pair (A, B) along x: 2 horizontal triangles: S2(d0).T(d2) + S2(d1).T(d3)
V_AB = g * (dot2(S2, 0, T, 2, 4) + dot2(S2, 1, T, 3, 4)).real

for d_eff in [7, 8, 11]:
    P_A = vA[:, :d_eff] @ vA[:, :d_eff].T
    Q_A = np.eye(16) - P_A
    # Split h_A_intra: Q_A h_A Q_A is shared among 4 horizontal neighbors (+ 2 vertical neighbors)
    # Give fraction frac_h (say 1/5) of Q_A h_A Q_A to each horizontal bond!
    frac_h = 0.20
    HQ_A = frac_h * (Q_A @ h_A_intra @ Q_A)
    H_Q_diag = np.kron(HQ_A, np.eye(16)) + np.kron(np.eye(16), HQ_A)
    P_AB = np.kron(P_A, P_A)
    Q_AB = np.eye(256) - P_AB
    # Restrict to Q_AB subspace!
    wQ, vQ = eigh(Q_AB)
    U_Q = vQ[:, wQ > 0.5] # 256 x (256 - d_eff^2)
    M_QQ = U_Q.T @ (H_Q_diag + V_AB) @ U_Q
    eQ = eigh(M_QQ)[0]
    print(f"\nd_eff={d_eff:2d} (frac_h={frac_h}): min eig of Q(H_Q + V_AB)Q = {eQ[0]:+.6f} (max={eQ[-1]:+.6f})")
