// Eigenvectors of all blocks at a checkpoint, for test_model. Usage: states <checkpoint> <t> <output>
#include "problem.hpp"
int main(int, char** a) { NT = 3; Setup S; S.build(false, false); Problem p(S, 0.63, 0.09); p.t = atof(a[2]); p.eo.shift = 1e-5; double c; Vd x = p.from_params(load_params(a[1], c, p.N)), g; printf("phi %.6e (%.0f s)\n", p.eval(x, g, true), p.secs); p.save_states(a[3]); }
