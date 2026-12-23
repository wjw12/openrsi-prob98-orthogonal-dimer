// Random values of the new parameters only: matrices of the new operators and products with random vectors in L1 and C9. Usage: dump <folder>. Run from prob98/.
#include "problem.hpp"
int main(int, char** a) { NT = 1; Setup S; S.build(false, false); Engine& E = S.E; const ParamSet& P = E.P; std::mt19937_64 r(23); std::normal_distribution<double> nd; std::string dir = a[1];
    auto wr = [&](const std::string& f, const Vd& v) { std::ofstream o(dir + "/" + f, std::ios::binary); o.write((char*)v.data(), 8 * v.size()); };
    Vd p(P.N, 0.0); for (size_t i = 555458; i < P.N; ++i) p[i] = 0.1 * nd(r); P.project(p); E.set_params(p); auto ex = [&](const std::string& f, int fam, size_t dim) { wr(f, expand(P.F[fam], p, dim)); };
    for (int i = 0; i < 8; ++i) ex("G5." + std::to_string(i), S.G5[i], 1024); ex("G5.8", S.G58, 768); ex("PA", S.PA, 256); ex("PB", S.PB, 256); for (int i = 0; i < 4; ++i) ex("W." + std::to_string(i), S.W4[i], 256);
    ex("X1", S.X1, 768); ex("X20", S.X20, 256); ex("X21", S.X21, 768); ex("X22", S.X22, 1280); ex("Y", S.Y, 3072); ex("M9.PP", S.M9.PP, 529); for (int q = 0; q < 3; ++q) ex("M9.PQ" + std::to_string(q), S.M9.PQ[q], 23), ex("M9.QP" + std::to_string(q), S.M9.QP[q], 23);
    Vd qq; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) qq.push_back(p[P.C[S.M9.QQ[i][j]].off]); wr("M9.QQ", qq); wr("V", Vd(&S.pb.V[0], &S.pb.V[0] + 23 * 256));
    for (auto& s : E.sec) if (s.cl < 2) { Vd x(s.n), y(s.n); for (double& z : x) z = nd(r); E.apply(s, x.data(), y.data(), 1); wr(s.name + ".x", x); wr(s.name + ".y", y); printf("%s %d\n", s.name.c_str(), s.n); } }
