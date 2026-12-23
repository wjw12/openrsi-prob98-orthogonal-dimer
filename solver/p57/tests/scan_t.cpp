// Lowest eigenvalue and phi of the L1 sectors against t at fixed parameters. Usage: scan_t <checkpoint> <t> ... Run from prob98/.
#include "problem.hpp"
int main(int n, char** a) { setvbuf(stdout, nullptr, _IOLBF, 0); NT = 3; Setup S; S.build(false, false); { auto& v = S.E.sec; v.erase(std::remove_if(v.begin(), v.end(), [](const Sector& s) { return s.cl != 0; }), v.end()); } Problem p(S, 0.63, 0.09); double c; Vd x = p.from_params(load_params(a[1], c, p.N)), g; p.eo.shift = 1e-5;
    for (int i = 2; i < n; ++i) { p.t = atof(a[i]); double f = p.eval(x, g, true); printf("t %.5f phi %.4e", p.t, f); for (int j = 0; j < p.ns; ++j) printf(" | %s %+.3e neg %d", S.E.sec[j].name.c_str(), p.st[j].th[0], p.st[j].nneg); printf(" (%.0f s)\n", p.secs); } }
