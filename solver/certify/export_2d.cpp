// Writes the operators of a 2D solution of p52 as plain matrices for make_certificate.py. Usage (from prob98/p52): export_2d x.bin out.bin
#include "../p52/snap/solver.hpp"
int main(int, char** v) {
    static Solver s; s.init("snap/P_product.bin"); std::ifstream f(v[1], std::ios::binary); int64_t n; f.read((char*)&n, 8); vd y(n), x(s.N, 0.0); f.read((char*)y.data(), n * 8); assert(f.good());
    std::copy_n(y.begin(), std::min((size_t)n, s.oW), x.begin()); double rest = 0; for (size_t i = s.oW; i < (size_t)n; ++i) rest = std::max(rest, std::abs(y[i])); printf("%lld parameters, largest one of the unused families %g\n", (long long)n, rest);
    std::ofstream o(v[2], std::ios::binary); auto put = [&](const double* p, size_t m) { o.write((const char*)p, std::streamsize(m * 8)); };
    for (size_t k : {s.oEv, s.oOd, s.oWP, s.oWB, s.oOR}) { auto M = s.r8.from_x(&x[k]); for (auto& r : M) put(r.data(), 256); }
    auto q = s.build(x); put(q.M.PP.data(), d4); for (auto& m : q.M.PQ) put(m.data(), d2); put(q.M.QQ.data(), 6);
    for (size_t k : {s.oO6, s.oW6}) { auto R = s.r12.from_x(&x[k], s.pt12); for (int pc = 0; pc <= 12; ++pc) { auto& st = s.pt12.states_by_pc[pc]; assert(std::is_sorted(st.begin(), st.end())); put(R.blk[pc].data(), R.blk[pc].size()); } }
}
