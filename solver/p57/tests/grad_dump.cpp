// phi and gradient at a checkpoint, written to a file. Compiled against p55 and, with -DWITH_C9, against p57, where C9 is restricted to a singlet on dimer 8 and gets the weight of L2V. Only L1 and L2V or C9; the other sectors have the same code. Usage: grad_dump <checkpoint> <t> <out>. Run from prob98/.
#include "problem.hpp"
int main(int, char** a) { NT = 2; Setup S; S.build(false, false);
#ifdef WITH_C9
    CW[1] = 1;
#endif
    auto& v = S.E.sec; v.erase(std::remove_if(v.begin(), v.end(), [](const Sector& s) { return s.name == "C9:1" || s.cl > 1; }), v.end());
    Problem p(S, 0.63, 0.09); p.t = atof(a[2]); double c; Vd q = load_p4(a[1], c); q.resize(p.N, 0.0); Vd x = p.from_params(q), g; p.eo.rtol = 1e-5; p.eo.deg = 60; p.eo.maxpass = 30;
    double t0 = now(), f = p.eval(x, g, true); printf("phi %.12e |g| old %.10e  %d sectors, %zu parameters, %.0f s\n", f, std::sqrt(dot(555458, g.data(), g.data())), p.ns, p.N, now() - t0);
    std::ofstream o(a[3], std::ios::binary); o.write((char*)&f, 8); o.write((char*)g.data(), 8 * p.N); }
