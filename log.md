# Work log

Times are UTC-5.

| Time | Program | Work |
|---|---|---|
| 2026-12-20 18:03 to 2026-12-22 01:09 | Gemini app (Gemini 4 Neon) | phases 1 to 49: search for a decomposition into positive semidefinite cluster operators (`early_phases/`) |
| 2026-12-22 01:10 to 2026-12-23 00:40 | Claude Code with autonomous agents | optimizer, checker, certificates, reviews |

The single-layer certificate was first proved on 2026-12-22 at 14:01. The public list of earlier results for Problem 98 (Physics Commons issues) was first read on 2026-12-22 at 21:43. The couplings h = 0.09 and g = 0.63 of the two three-dimensional certificates were chosen after that.

An optimizer minimizes the sum of the squared negative eigenvalues of all cluster operators at fixed couplings. A coupling counts as solved when an evaluation of every block finds no negative eigenvalue, and as proved when `check.py` accepts the exported coefficients.

## Proofs along the line s (0.63, 0.09)

| s | Couplings | Outcome |
|---|---|---|
| 0.985 | (0.62055, 0.08865) | proved |
| 0.987 | (0.62181, 0.08883) | proved, after adding two operators: a spin-vector coupling of four dimers to a dimer in the next layer, and an operator on the side walls of the 2 x 2 x 2 cluster |
| 0.99 | (0.6237, 0.0891) | proved |
| 0.992 | (0.62496, 0.08928) | not reached; the sum of squared negative eigenvalues levels off at about 1e-5 |

One candidate at s = 0.99 was first counted as solved although a block of L1 had an eigenvalue of about -1e-2, because the optimizer had skipped that block. Since then every solution is evaluated on all blocks before it is exported.

A nine-dimer cluster (2 x 2 x 2 and one dimer below a corner) in place of L2_V also proves s = 0.99, with a larger gap, but did not reach s = 0.992. It is not used here.

## Single layer (h = 0)

| g | Outcome |
|---|---|
| 0.65018675 | proved, submitted; this is 0.9925 times the value 0.6551 that the optimizer was aimed at |

## h = 0.09

| g | Outcome |
|---|---|
| 0.623 | proved |
| 0.6235 | proved, submitted |
| 0.624 | not reached; stopped at 1.5e-7 (half the sum of squares) |

## g = 0.63

| h | Outcome |
|---|---|
| 0.055, 0.060, 0.065, 0.070 | solved, not proved with `check.py` |
| 0.073 | proved, submitted |
| 0.076 | not reached; stopped at 7.8e-7 (half the sum of squares), still falling slowly |

The couplings that were not reached are failures of the optimizer with these clusters and operators. They do not prove that the method cannot reach them, and they say nothing about the ground state there.

## Checks of the checker

- Two agents reviewed the checker with separately written code, on certificates along the line s (0.63, 0.09): the operator identity, the block matrices of the clusters and the eigenvalue bounds (`checks/review`, `checks/review2`).
- A third agent (`checks/review3`) did the same for the submitted single-layer certificate: the operator identity on boxes up to 8 x 8, and the lowest eigenvalue of all three clusters. For the two submitted three-dimensional certificates it recomputed the operator identity and the two eight-dimer clusters. The clusters L1 and L3_3D of these two were computed only by `check.py`.
- Certificates with altered coefficients, wrong weights or infinite and undefined error bounds are rejected.
- Each of the three certificates was run on Linux with OpenBLAS and on macOS with Accelerate.
