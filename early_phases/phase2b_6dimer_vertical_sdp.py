#!/usr/bin/env python3
"""
Problem 98 (frontier-ortho-dimer-3d) Phase-2B MacBook Pro Solver:
3-Cluster Coupled Non-Uniform Zero-Sum Decomposition + Exact Integer Frobenius-Weyl
Cholesky Certification:
  1. C_P: 5-dimer planar cross (10 spins, max SU(2) block 90)
  2. C_B: 4-dimer 3D bilayer (8 spins, max SU(2) block 28)
  3. C_V: 3-dimer vertical interlayer chain {a_down, a, a_up} (6 spins, max SU(2) block 9)
          -> immediately lowers bare interlayer Haldane cost from 2.0*h to 1.5*h AND
             transfers vertical P_{T,a} P_{T,a_up}, T_a.T_{a_up}, (T_a.T_{a_up})^2 gauges
             between C_B and C_V!

Exact Tiling Identity on any even periodic box (Lx, Ly, Lz) >= (4, 4, 4):
  - Sum C_P over all N_d dimers a (1 center, 2 b-neighbors, 2 c-neighbors):
      * Each planar triangle appears 2 times -> nominal weight 1/2
      * Each planar orthogonal pair {u, v} appears 2 times
  - Sum C_B over all 2*N_d undirected planar pairs {a, b} in every layer z (+ vertical partners):
      * Each planar pair appears 2 times (lower + upper)
      * Each vertical pair (a, a_up) appears 4 times -> nominal weight (1 - f_V)/4
      * Each dimer appears 8 times
  - Sum C_V over all N_d dimers a (3-dimer vertical chain {a_down, a, a_up}):
      * Each vertical pair (a, a_up) appears 2 times -> nominal weight f_V / 2
      * Each dimer appears 3 times (1 center, 2 ends)
  - Exact Zero-Sum Gauge Parameters (13 parameters):
      1-dimer P_T conservation: w_0(C_P) + 2*w_b + 2*w_c + 8*w_B + w_Vc + 2*w_Ve = 1
      Planar 2-dimer gauges (C_B <-> C_P): c_ptpt, c_tdot, c_tdot2, c_dt, delta_tri
      Vertical 2-dimer gauges (C_V <-> C_B): f_V (J'' split), v_ptpt, v_tdot2

Also verifies exact integer Frobenius-Weyl Cholesky certification with scale_m = 2^32
and B = 2^28 in pure Python arbitrary-precision integer arithmetic!

Dependencies: Python 3.10+, NumPy only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from phase2_coupled_sdp import (
    build_cluster_operators,
    build_su2_highest_weight_basis,
    solve_lmi_newton,
)


def build_3cluster_lmi(g_val: float, h_val: float, cp_data, cb_data, cv_data):
    sec_p, eyes_p, pt_p, tdt_p, sdt_p, ddt_p, add_p, mul_p = cp_data
    sec_b, eyes_b, pt_b, tdt_b, sdt_b, ddt_b, add_b, mul_b = cb_data
    sec_v, eyes_v, pt_v, tdt_v, sdt_v, ddt_v, add_v, mul_v = cv_data

    def sum_ops(ops, secs):
        return {s: sum(op[s] for op in ops) for s in secs}

    zeros_p = {s: np.zeros_like(eyes_p[s]) for s in sec_p}
    zeros_b = {s: np.zeros_like(eyes_b[s]) for s in sec_b}
    zeros_v = {s: np.zeros_like(eyes_v[s]) for s in sec_v}

    # Nominal base operators (at x = 0):
    # C_P: P_0 + (g/2) * tri_p
    tri_p = sum_ops([sdt_p(0, 1), sdt_p(1, 2), sdt_p(6, 0), sdt_p(8, 0)], sec_p)
    p_a0 = {s: pt_p[0][s] + 0.5 * g_val * tri_p[s] for s in sec_p}

    # C_B: (h/4) * (T_0.T_2 + T_1.T_3)   (each vertical pair appears 4 times in C_B)
    h_perp_b = add_b(tdt_b(0, 2), tdt_b(1, 3))
    tri_b = add_b(sdt_b(2, 0), sdt_b(4, 3))
    b_a0 = {s: 0.25 * h_val * h_perp_b[s] for s in sec_b}

    # C_V: 3-dimer vertical chain: dimer 0 = a_down, dimer 1 = center a, dimer 2 = a_up
    # Vertical pairs: (0,1) and (1,2). Each vertical pair appears 2 times in C_V.
    h_perp_v = add_v(tdt_v(0, 1), tdt_v(1, 2))
    v_a0 = zeros_v

    p_basis, b_basis, v_basis = [], [], []

    # 1. w_b (C_P: -2 P_0 + P_1 + P_2)
    p_basis.append({s: -2.0 * pt_p[0][s] + pt_p[1][s] + pt_p[2][s] for s in sec_p})
    b_basis.append(zeros_b)
    v_basis.append(zeros_v)

    # 2. w_c (C_P: -2 P_0 + P_3 + P_4)
    p_basis.append({s: -2.0 * pt_p[0][s] + pt_p[3][s] + pt_p[4][s] for s in sec_p})
    b_basis.append(zeros_b)
    v_basis.append(zeros_v)

    # 3. w_B (C_P: -8 P_0; C_B: +(P_0+P_1+P_2+P_3))
    p_basis.append({s: -8.0 * pt_p[0][s] for s in sec_p})
    b_basis.append(sum_ops([pt_b[0], pt_b[1], pt_b[2], pt_b[3]], sec_b))
    v_basis.append(zeros_v)

    # 4. w_Vc (C_P: -P_0; C_V: +P_1)
    p_basis.append({s: -pt_p[0][s] for s in sec_p})
    b_basis.append(zeros_b)
    v_basis.append(pt_v[1])

    # 5. w_Ve (C_P: -2 P_0; C_V: +(P_0 + P_2))
    p_basis.append({s: -2.0 * pt_p[0][s] for s in sec_p})
    b_basis.append(zeros_b)
    v_basis.append(add_v(pt_v[0], pt_v[2]))

    # 6. c_ptpt (planar 2-dimer P_u P_v: - on C_P, + on C_B)
    p_ptpt = sum_ops([mul_p(pt_p[0], pt_p[u]) for u in (1, 2, 3, 4)], sec_p)
    b_ptpt = add_b(mul_b(pt_b[0], pt_b[1]), mul_b(pt_b[2], pt_b[3]))
    p_basis.append({s: -p_ptpt[s] for s in sec_p})
    b_basis.append(b_ptpt)
    v_basis.append(zeros_v)

    # 7. c_tdot (planar 2-dimer T_u.T_v: - on C_P, + on C_B)
    p_tdot = sum_ops([tdt_p(0, u) for u in (1, 2, 3, 4)], sec_p)
    b_tdot = add_b(tdt_b(0, 1), tdt_b(2, 3))
    p_basis.append({s: -p_tdot[s] for s in sec_p})
    b_basis.append(b_tdot)
    v_basis.append(zeros_v)

    # 8. c_tdot2 (planar 2-dimer (T_u.T_v)^2: - on C_P, + on C_B)
    p_tdot2 = sum_ops([mul_p(tdt_p(0, u), tdt_p(0, u)) for u in (1, 2, 3, 4)], sec_p)
    b_tdot2 = add_b(mul_b(tdt_b(0, 1), tdt_b(0, 1)), mul_b(tdt_b(2, 3), tdt_b(2, 3)))
    p_basis.append({s: -p_tdot2[s] for s in sec_p})
    b_basis.append(b_tdot2)
    v_basis.append(zeros_v)

    # 9. c_dt (planar oriented D_apex.T_base: - on C_P, + on C_B)
    p_dt = sum_ops([ddt_p(0, 1), {s: -ddt_p(0, 2)[s] for s in sec_p}, ddt_p(3, 0), ddt_p(4, 0)], sec_p)
    b_dt = add_b(ddt_b(1, 0), ddt_b(2, 3))
    p_basis.append({s: -p_dt[s] for s in sec_p})
    b_basis.append(b_dt)
    v_basis.append(zeros_v)

    # 10. delta_tri (transfer planar J' triangle from C_P to C_B)
    p_basis.append({s: -g_val * tri_p[s] for s in sec_p})
    b_basis.append({s: +g_val * tri_b[s] for s in sec_b})
    v_basis.append(zeros_v)

    # 11. f_V (transfer vertical J'' bond from C_B to C_V: -1/4 on C_B, +1/2 on C_V -> 4*(-1/4)+2*(+1/2) = 0!)
    p_basis.append(zeros_p)
    b_basis.append({s: -0.25 * h_perp_b[s] for s in sec_b})
    v_basis.append({s: +0.50 * h_perp_v[s] for s in sec_v})

    # 12. v_ptpt (vertical 2-dimer P_a P_{a_up}: -1/4 on C_B, +1/2 on C_V)
    b_vpt = add_b(mul_b(pt_b[0], pt_b[2]), mul_b(pt_b[1], pt_b[3]))
    v_vpt = add_v(mul_v(pt_v[0], pt_v[1]), mul_v(pt_v[1], pt_v[2]))
    p_basis.append(zeros_p)
    b_basis.append({s: -0.25 * b_vpt[s] for s in sec_b})
    v_basis.append({s: +0.50 * v_vpt[s] for s in sec_v})

    # 13. v_tdot2 (vertical 2-dimer (T_a.T_{a_up})^2: -1/4 on C_B, +1/2 on C_V)
    b_vt2 = add_b(mul_b(tdt_b(0, 2), tdt_b(0, 2)), mul_b(tdt_b(1, 3), tdt_b(1, 3)))
    v_vt2 = add_v(mul_v(tdt_v(0, 1), tdt_v(0, 1)), mul_v(tdt_v(1, 2), tdt_v(1, 2)))
    p_basis.append(zeros_p)
    b_basis.append({s: -0.25 * b_vt2[s] for s in sec_b})
    v_basis.append({s: +0.50 * v_vt2[s] for s in sec_v})

    blocks = []
    for tag, secs, a0_dict, bas_list, pt_list in [
        ("C_P", sec_p, p_a0, p_basis, pt_p),
        ("C_B", sec_b, b_a0, b_basis, pt_b),
        ("C_V", sec_v, v_a0, v_basis, pt_v),
    ]:
        for s in secs:
            a0 = a0_dict[s]
            ajs = [b[s] for b in bas_list]
            if s == 0:
                pt_tot = sum(p[0] for p in pt_list)
                evals, evecs = np.linalg.eigh(pt_tot)
                assert evals[0] < 1e-12 and evals[1] > 0.5
                v_orth = evecs[:, 1:]
                v0 = evecs[:, 0]
                assert np.linalg.norm(a0 @ v0) < 1e-12
                for aj in ajs:
                    assert np.linalg.norm(aj @ v0) < 1e-12
                a0 = v_orth.T @ a0 @ v_orth
                ajs = [v_orth.T @ aj @ v_orth for aj in ajs]
            if a0.shape[0] > 0:
                blocks.append((f"{tag}_S{s}", 0.5 * (a0 + a0.T), [0.5 * (a + a.T) for a in ajs]))
    return blocks


def certify_weyl_frobenius_exact(blocks, x_float: np.ndarray, denom_x: int = 100000, m_bits: int = 32, b_bits: int = 28):
    """
    Exact arbitrary-precision integer Frobenius-Weyl Cholesky certificate:
      M_hat = round(2^{m_bits} * M(x_Q)) in Z^{n x n}
      sigma = floor(B^2 * 0.5 * lam_min * 2^{m_bits}) > 0
      E = B^2 * M_hat - sigma * I - Z Z^T in Z^{n x n}
      Verify exact integer inequality: sum_i E_{ii}^2 + 2 sum_{i>j} E_{ij}^2 < sigma^2.
    By Weyl's inequality, ||E||_2 <= ||E||_F < sigma => B^2 M_hat = Z Z^T + sigma I + E > 0!
    """
    x_q = np.array([round(float(v) * denom_x) / denom_x for v in x_float], dtype=np.float64)
    scale_m = 1 << m_bits
    B = 1 << b_bits
    b2 = B * B
    worst_ratio = 0.0
    all_ok = True
    for name, a0, ajs in blocks:
        mat = a0 + sum(x_q[j] * ajs[j] for j in range(len(x_q)))
        mat = 0.5 * (mat + mat.T)
        lam = float(np.linalg.eigvalsh(mat)[0])
        if lam <= 0.0:
            return False, x_q, float("inf")
        delta = 0.5 * lam
        L = np.linalg.cholesky(mat - delta * np.eye(mat.shape[0]))
        m_hat = np.rint(mat * scale_m).astype(np.int64)
        z_int = np.rint(L * math.sqrt(scale_m) * B).astype(np.int64)
        sigma = int(math.floor(b2 * delta * scale_m))
        if sigma <= 0:
            return False, x_q, float("inf")

        n = mat.shape[0]
        z_rows = [[int(z_int[i, j]) for j in range(n)] for i in range(n)]
        frob_sq = 0
        for i in range(n):
            zi = z_rows[i]
            for j in range(i + 1):
                zj = z_rows[j]
                dot = 0
                for k in range(j + 1):
                    dot += zi[k] * zj[k]
                e_ij = b2 * int(m_hat[i, j]) - dot - (sigma if i == j else 0)
                frob_sq += (e_ij * e_ij) if i == j else (2 * e_ij * e_ij)
        ratio = math.sqrt(frob_sq) / sigma
        worst_ratio = max(worst_ratio, ratio)
        if frob_sq >= sigma * sigma:
            all_ok = False
    return all_ok, x_q, worst_ratio


def main():
    t0 = time.time()
    q_p = build_su2_highest_weight_basis(10)
    q_b = build_su2_highest_weight_basis(8)
    q_v = build_su2_highest_weight_basis(6)
    cp_data = build_cluster_operators(5, q_p)
    cb_data = build_cluster_operators(4, q_b)
    cv_data = build_cluster_operators(3, q_v)
    print(f"3-cluster SU(2) operators built in {time.time() - t0:.2f}s (C_V dims: {{s: q.shape[1] for s,q in q_v.items()}})")

    summary = []
    for h_val in [0.09, 0.05, 0.00]:
        lo, hi = 0.45, 0.70
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            blocks = build_3cluster_lmi(mid, h_val, cp_data, cb_data, cv_data)
            ok, x_sol, _, _ = solve_lmi_newton(blocks)
            if ok:
                lo = mid
            else:
                hi = mid
        g_cert = math.floor((lo - 5e-4) * 10000) / 10000.0
        blocks_c = build_3cluster_lmi(g_cert, h_val, cp_data, cb_data, cv_data)
        ok_c, x_c, _, lam_c = solve_lmi_newton(blocks_c)
        cert_ok, x_q, frob_ratio = certify_weyl_frobenius_exact(blocks_c, x_c) if ok_c else (False, None, float("inf"))
        row = {
            "h": h_val,
            "g_max_float": lo,
            "g_certified_exact": g_cert if cert_ok else None,
            "lam_min_at_g_cert": lam_c,
            "weyl_frob_over_sigma": frob_ratio,
            "cert_passed": cert_ok,
        }
        summary.append(row)
        print(
            f"  h={h_val:.2f}: g_max={lo:.6f} | exact integer Frobenius-Weyl at g={g_cert:.4f}: "
            f"PASSED={cert_ok}, lam_min={lam_c:.3e}, ||E||_F/sigma={frob_ratio:.3e}"
        )
        if ok_c:
            names = ["w_b", "w_c", "w_B", "w_Vc", "w_Ve", "c_ptpt", "c_tdot", "c_tdot2", "c_dt", "d_tri", "f_V", "v_ptpt", "v_tdot2"]
            print("    gauge:", ", ".join(f"{nm}={val:+.4f}" for nm, val in zip(names, x_c)))

    out_path = Path(__file__).resolve().parent / "phase2b_3cluster_results.json"
    out_path.write_text(json.dumps({"elapsed_s": time.time() - t0, "summary": summary}, indent=2) + "\n")
    print(f"Saved {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
