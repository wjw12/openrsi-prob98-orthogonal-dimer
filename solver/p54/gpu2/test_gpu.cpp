#include "../problem.hpp"
#include "gpu_sectors.hpp"
int main() {
    NT = 4; Setup S; S.build(false, false); Problem p(S, 0.63, 0.09); double c; Vd P = load_p4("p54/five/x_t0.9700.bin", c); S.E.set_params(P);
    for (size_t i = 0; i < S.E.sec.size(); ++i) { const Sector& s = S.E.sec[i]; if (s.n > 10000) { size_t nnz = 0; for (auto& t : s.st) nnz += t.A ? t.A->col.size() : s.n; std::string pr; for (auto& t : s.terms) pr += std::to_string(t.prep) + (t.sl->empty() ? "e " : " "); printf("%-10s n %d terms %zu scalar terms %zu stored %zu product basis %d prep %s\n", s.name.c_str(), s.n, s.terms.size(), s.st.size(), nnz, s.pb != nullptr, pr.substr(0, 40).c_str()); } }
    GpuEngine G; double t0 = now(); G.init(S.E, 10000); printf("setup %.1f s\n", now() - t0); t0 = now(); G.set_params(); printf("set_params %.3f s\n", now() - t0); fflush(stdout);
    std::mt19937_64 r(1); std::normal_distribution<float> nd;
    for (size_t i = 0; i < S.E.sec.size(); ++i) if (G.id[i] >= 0) { const Sector& s = S.E.sec[i]; for (int b : {16, 64}) { size_t z = (size_t)s.n * b; Vf X(z), Y(z), W(z); for (float& v : X) v = nd(r);
        Vd Xd(X.begin(), X.end()), Yd(z); S.E.apply(s, Xd.data(), Yd.data(), b); S.E.apply(s, X.data(), W.data(), b); G.g.run(G.id[i], X.data(), Y.data(), b, 0, 0, 1, 1); double e = 0, f = 0, m = 0; for (size_t q = 0; q < z; ++q) { e = std::max(e, std::abs(Y[q] - Yd[q])); f = std::max(f, std::abs(W[q] - Yd[q])); m = std::max(m, std::abs(Yd[q])); }
        double a = now(); S.E.apply(s, X.data(), W.data(), b); a = now() - a; double d = now(); G.g.run(G.id[i], X.data(), Y.data(), b, 24, 0.5, 0.5, -0.9); d = (now() - d) / 24; printf("%-10s b %2d: largest entry %.2e, error GPU %.1e CPU single %.1e | ms per vector CPU %.3f GPU %.3f\n", s.name.c_str(), b, m, e, f, 1e3 * a / b, 1e3 * d / b); fflush(stdout); } }
}
