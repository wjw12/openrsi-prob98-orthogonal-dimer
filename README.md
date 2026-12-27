# The dimer ground state of the three-dimensional orthogonal-dimer model: larger proved coupling ranges

OpenPhysics-Bench / Physics Commons Problem 98.

## Result

The model has one spin-1/2 dimer on every site p = (x, y, z) of a periodic box with even sides. The dimer points along x if x + y + z is even and along y if it is odd. With T = S_0 + S_1 the total spin of a dimer, P_T = S_0·S_1 + 3/4 the projector on its triplet, J = 1, g = J'/J and h = J''/J,

    H = sum_p P_T(p) + g sum_<p,q in a layer> S_{p,a}·T_q + h sum_<p,q in adjacent layers> T_p·T_q ,

where a is the spin of dimer p that points at dimer q. The constant is chosen so that the product Phi of all dimer singlets has energy zero (energy -3J/8 per spin in the usual convention).

**Theorem.** On every periodic box whose sides are even and at least 4 dimers, Phi is the unique ground state of H, with a spectral gap of at least 4.8e-6 J that does not depend on the box, for all couplings in the convex hull of

    (g, h) = (0, 0), (0, 0.09), (0.6235, 0.09), (0.63, 0.073), (0.65018675, 0).

This contains

| Range | Largest value proved before (Physics Commons) |
|---|---|
| 0 <= g <= 0.6235, 0 <= h <= 0.09 | g = 0.615790 at h = 0.09 (issue 505) |
| g = 0.63, 0 <= h <= 0.073 | h = 0.041755 (issue 265) |
| 0 <= g <= 0.65018675, h = 0 (single Shastry-Sutherland layer) | g = 0.637078 (issue 264) |

**Box sizes.** The sides in the theorem are measured along the dimer lattice, which is rotated by 45 degrees relative to the lattice of the spins. For boxes aligned with the spin lattice, the certificates apply when both in-plane sides are even and at least 8 spins and the height is even and at least 4 layers. With an in-plane side of 4 or 6 spins, some clusters overlap themselves and the proof does not apply; for those boxes the bounds of issues 264, 265 and 505 are the largest proved values.

The question at the target couplings (0.63, 0.09) of Problem 98 remains open.

## Proof

**Three corners by computer.** The folders `submission/g_at_h0.09`, `submission/h_at_g0.63` and `submission/single_layer` prove the corners (0.6235, 0.09), (0.63, 0.073) and (2600747/4000000, 0). Each uses the following argument.

1. H = sum_c w_c H_c is a sum over clusters c of dimers and their translated, rotated and reflected copies, with rational weights w_c > 0.

   | Cluster | Dimers | Used in |
   |---|---|---|
   | L1 | 3 x 3 dimers in a layer and, in three dimensions, the dimers above and below the central one | all |
   | L2_V | 2 x 2 x 2 | three dimensions |
   | L2_H | 4 x 2 in a layer | all |
   | L3_3D | 4 x 2 x 2 | three dimensions |
   | L3_2D | 4 x 4 in a layer | all |

   Besides the terms of H, the cluster operators contain auxiliary operators on one to eight dimers. Their coefficients (about 240,000 stored numbers in three dimensions, 218,000 for the single layer) are free and were chosen by numerical optimization. The auxiliary operators cancel in the lattice sum: either their rational coefficients add up to zero, or the operator is chosen so that its four rotated copies add up to zero. The checker verifies this identity in rational arithmetic on the infinite lattice modulo even translations. Every cluster fits into a box with sides of 4, so the identity holds on every box of the theorem.

2. Every cluster operator satisfies H_c Phi_c = 0 and H_c >= lambda_c (1 - |Phi_c><Phi_c|) with lambda_c > 0, where Phi_c is the product of singlets on the cluster. Hence H >= 0 and H Phi = 0. A state of energy zero is a singlet on every dimer, so Phi is the unique ground state. Since 1 - |Phi_c><Phi_c| >= P_T(p) for every dimer p of c, the gap is at least the sum over cluster types of w_c lambda_c times the number of such clusters per dimer.

3. The bound in step 2 is proved block by block. A block is the space of highest-weight vectors with a given total spin and given signs under the reflections of the cluster. The dimensions of the blocks, with their multiplicities, add up to 4^n for a cluster of n dimers, so nothing is left out. For L3_3D and L3_2D, each plaquette of four dimers is either in one of 23 chosen states or outside them. The operators do not mix the two cases and act on outside states only through their total spin being 0, 1 or at least 2. This follows the coarse-graining of Kull, Schuch, Dive and Navascués. In L1, the dimers above and below enter only through their number of triplets and their total spin. In the blocks that contain Phi_c a multiple of |Phi_c><Phi_c| is added first. The largest block has dimension 11,461. For each block A the checker computes a Cholesky factor L of A - shift and bounds the smallest eigenvalue from below by

       shift - |A - shift - L L^T| - (error of the matrix A) - (error of the operators) - (error of the basis).

   All four errors are bounded rigorously, including rounding. No step relies on an iterative eigenvalue solver.

The proof is written out in the docstring of `check.py`, together with the symmetry conditions on the auxiliary operators; `cluster_terms` in the same file is the exact definition of every cluster operator.

Lower bounds lambda_c found by the checker:

| Corner | L1 | L2_V | L2_H | L3_3D | L3_2D | Gap at least |
|---|---|---|---|---|---|---|
| (1247/2000, 9/100) | 1.98398e-6 | 1.99918e-6 | 1.99927e-6 | 4.99972e-7 | 4.99979e-7 | 5.352e-6 |
| (63/100, 73/1000) | 1.98823e-6 | 1.99943e-6 | 9.99353e-7 | 4.99973e-7 | 2.99981e-7 | 4.808e-6 |
| (2600747/4000000, 0) | 3.73991e-6 | | 3.69389e-7 | | 9.29989e-6 | 6.243e-6 |

At h = 0 the layers are decoupled, so the single-layer bound applies to every layer of the box.

**The corners with g = 0.** T_p·T_q vanishes unless both dimers are triplets, and is then at least -2. Hence T_p·T_q >= -2 P_T(p) P_T(q) >= -P_T(p) - P_T(q). Every dimer has two neighbours in adjacent layers, so H(0, h) >= (1 - 2h) sum_p P_T(p), and the gap is at least 1 - 2h.

**The convex hull.** H is affine in (g, h), and H(g_i, h_i) >= gap_i (1 - |Phi><Phi|) at every corner i. Every convex combination therefore satisfies the same inequality with the smallest gap_i.

## What the proof assumes

The positivity check uses double-precision arithmetic with rigorous error bounds, not rational arithmetic. It assumes IEEE-754 binary64 with rounding to nearest, and matrix products computed by the ordinary summation formula in any order, with or without fused multiply-add. The checker tests the second assumption on an example that Strassen-like products fail.

## Reproduction

Python 3 with NumPy and SciPy, 16 GB of memory:

    python3 submission/g_at_h0.09/check.py
    python3 submission/h_at_g0.63/check.py
    python3 submission/single_layer/check.py

Each run ends with a line starting with `PROVED`. A run takes 3 to 32 minutes on 3 to 5 cores. The three copies of `check.py` are identical; each reads `parameters.npz` and `certificate.json` from its own folder. Complete outputs from Linux (OpenBLAS) and macOS (Accelerate) are in `logs/`, and `SHA256SUMS` lists the files they belong to. `check_output.txt` is the six logs in one file.

## Contents

| Path | Contents |
|---|---|
| `submission/` | the three certificates of the theorem, each with the checker |
| `logs/`, `check_output.txt` | complete outputs of the checker |
| `other_certificates/` | further proved points: s (0.63, 0.09) with s = 0.985, 0.987, 0.988 and 0.99, and (0.623, 0.09), each with the version of the checker that proved it and its output |
| `solutions/`, `unsolved/` | results of the optimizer, and its last states at couplings it did not reach |
| `solver/` | source code of the optimizer and of the certificate generator |
| `checks/` | tests of the checker and the programs and outputs of three reviews by separate AI agents |
| `early_phases/` | exploratory programs that preceded the proof |
| `log.md` | work log |
| `trace/` | session records of the AI agents, with private data and other work removed |

## Authorship and tools

Jiewen Wang, with AI agents: the Gemini app (Gemini 4 Neon) for the exploratory phases 1 to 49, and Claude Code with Claude Opus 5.6 agents and a Claude Fable 5.2 advisor for the optimizer, the checker, the certificates and the reviews. No human expert has reviewed the proof.

The author’s original code, text, data and agent trajectories in this revision are licensed under a [custom license based on MITNC-1.1](LICENSE). It explicitly excludes **Anthropic, PBC**, Anthropic Ireland, Limited and their Controlled Group, including for training and evaluating Claude. Independent users retain the limited inference exception in Section 2(d). Third-party materials retain their own terms. Earlier grants and Physics Commons submission terms remain unchanged.

## Sources

- K. Ueda and S. Miyahara, A class of Heisenberg models with the orthogonal dimer ground states, https://arxiv.org/abs/cond-mat/9904014
- A. Koga, Ground-state phase diagram for the three-dimensional orthogonal-dimer system, https://arxiv.org/abs/cond-mat/0009266
- S. Miyahara and K. Ueda, Thermodynamic properties of three-dimensional orthogonal dimer model for SrCu2(BO3)2, https://arxiv.org/abs/cond-mat/0004260
- S. Chen and H. Büttner, Exact ground state of the generalized three-dimensional Shastry-Sutherland model, https://arxiv.org/abs/cond-mat/0201003
- P. C. G. Vlaar and P. Corboz, Tensor network study of the Shastry-Sutherland model with weak interlayer coupling, https://arxiv.org/abs/2302.07894
- I. Kull, N. Schuch, B. Dive and M. Navascués, Lower bounding ground-state energies of local Hamiltonians through the renormalization group, https://arxiv.org/abs/2212.03014
- S. M. Rump, Verification of positive definiteness, BIT 46, 433 (2006), https://www.tuhh.de/ti3/paper/rump/Ru06c.pdf
- U. Löw and E. Müller-Hartmann, Exact bounds on the critical frustration in the Shastry-Sutherland model (single layer, g = 0.5914), https://arxiv.org/abs/cond-mat/0104385
- Certify v0.22.0, Part R (single layer, g = 1217/2000), https://github.com/05oz/certify/releases/tag/v0.22.0
- D. Titov, Physics Commons issues 264, 265 and 505, https://github.com/OpenRSI-Foundation/physics-commons/issues/505
