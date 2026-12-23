// phi and gradient at a checkpoint, written to a file; compiled against p54 and p55. Usage: grad_dump <checkpoint> <t> <out>. Run from prob98/.
#include "problem.hpp"
int main(int, char** a) { NT = 4; Setup S; S.build(false, false); Problem p(S, 0.63, 0.09); p.t = atof(a[2]); double c; Vd q = load_p4(a[1], c); q.resize(p.N, 0.0); Vd x = p.from_params(q), g; p.eo.rtol = 1e-4; p.eo.deg = 60;
    double t0 = now(), f = p.eval(x, g, true); printf("phi %.12e |g| all %.10e |g| old %.10e  %d sectors, %zu parameters, %.0f s\n", f, std::sqrt(dot(p.N, g.data(), g.data())), std::sqrt(dot(551499, g.data(), g.data())), p.ns, p.N, now() - t0);
    std::ofstream o(a[3], std::ios::binary); o.write((char*)&f, 8); o.write((char*)g.data(), 8 * p.N); std::map<int, std::vector<int>> d; for (auto& s : S.E.sec) d[s.cl].push_back(s.n); for (auto& [k, v] : d) { printf("%s", CLN[k]); for (int n : v) printf(" %d", n); printf("\n"); } }
