// Transfers sectors and operators of an Engine to the GPU.
#pragma once
#include <set>
#include "../engine.hpp"
#include "gpu.hpp"
struct GpuEngine {
    struct Entry { int term; double v; }; struct Part { std::vector<Entry> e; Vi start; };  // scalar terms adding to every stored matrix element
    Gpu g; const Engine* E = nullptr; std::vector<int> id; std::vector<std::vector<Part>> part;
    void init(const Engine& e, int nmin) {
        E = &e; id.assign(e.sec.size(), -1); part.resize(e.sec.size()); int nb = (int)e.ops.size();
        for (size_t i = 0; i < e.sec.size(); ++i) { const Sector& s = e.sec[i]; if (s.n < nmin) continue;
            std::set<int> preps; for (const auto& t : s.terms) preps.insert(t.prep); for (const auto& t : s.st) preps.insert(t.prep); std::vector<GpuSource> src; std::vector<Vi> flip; std::vector<GpuTerm> basis;
            for (int pr : preps) { GpuSource u; u.prep = pr; Part P;
                for (const auto& t : s.terms) if (t.prep == pr) { GpuTerm h; const Space& sp = *e.ops[t.op].uv->sp; for (const auto& sl : *t.sl) { int na = sp.na(sl.M); if (!na || !sl.ne) continue; h.blocks.push_back({t.op, sl.M, na, sp.npair.empty() ? 0 : sp.npair[sl.M + sp.Smax], sl.ne, h.state.size()}); h.state.insert(h.state.end(), sl.tab.begin(), sl.tab.end()); } u.terms.push_back(h); }
                std::vector<std::vector<std::tuple<int, int, double>>> rows(s.n); // union of the sparsity patterns
                for (int j = 0; j < (int)s.st.size(); ++j) { const auto& t = s.st[j]; if (t.prep != pr) continue; for (int r = 0; r < s.n; ++r) if (!t.A) rows[r].push_back({r, j, 1.0}); else for (int q = t.A->ptr[r]; q < t.A->ptr[r + 1]; ++q) rows[r].push_back({t.A->col[q], j, t.A->val[q]}); }
                u.ptr = {0}; for (auto& r : rows) { std::sort(r.begin(), r.end()); for (auto [c, j, v] : r) { if ((int)u.col.size() == u.ptr.back() || u.col.back() != c) { u.col.push_back(c); P.start.push_back((int)P.e.size()); } P.e.push_back({j, v}); } u.ptr.push_back((int)u.col.size()); }
                P.start.push_back((int)P.e.size()); src.push_back(u); part[i].push_back(P);
            }
            if (s.pt && *preps.rbegin() > 1) flip = *s.pt;
            if (s.pb) { const ProdBasis& B = *s.pb; basis.resize(4); for (int k = 0; k < 4; ++k) for (int pc = 0; pc <= 8; ++pc) { const Vi &in = k < 2 ? B.in[pc] : B.out[pc], &out = k < 2 ? B.out[pc] : B.in[pc]; int nA = B.nA[pc], nB = B.nB[pc]; if (!nA || !nB) continue; GpuTerm& t = basis[k]; size_t at = t.state.size();
                    if (k % 2 == 0) { t.blocks.push_back({nb + k / 2, pc, nA, 0, nB, at}); t.state.insert(t.state.end(), in.begin(), in.end()); t.out = t.state; } else { t.blocks.push_back({nb + k / 2, 8 - pc, nB, 0, nA, at}); for (int b = 0; b < nB; ++b) for (int a = 0; a < nA; ++a) { t.state.push_back(in[(size_t)a * nB + b]); t.out.push_back(out[(size_t)a * nB + b]); } } }
                for (int pc = 0; pc <= 8; ++pc) if (B.nA[pc]) { int m = B.nA[pc]; const Vf& D = B.Bf[pc]; Vf T(D.size()); for (int a = 0; a < m; ++a) for (int b = 0; b < m; ++b) T[(size_t)a * m + b] = D[(size_t)b * m + a]; g.set_block(nb, pc, false, D.data(), m); g.set_block(nb + 1, pc, false, T.data(), m); }
                nb += 2; }
            id[i] = g.add_sector(s.n, src, flip, basis);
        }
    }
    void set_params() {
        for (size_t o = 0; o < E->ops.size(); ++o) { const EffOp& p = E->ops[o]; const Space& sp = *p.uv->sp; for (int M = -sp.Smax; M <= sp.Smax; ++M) { int j = M + sp.Smax, na = sp.na(M), np = sp.npair.empty() ? 0 : sp.npair[j]; if (!na) continue; g.set_block((int)o, M, false, p.Df[j].data(), na - np); if (np) g.set_block((int)o, M, true, p.Dmf[j].data(), np); } }
        for (size_t i = 0; i < id.size(); ++i) if (id[i] >= 0) { const Sector& s = E->sec[i]; Vd c(s.st.size(), 0.0); for (size_t j = 0; j < c.size(); ++j) for (auto [q, a] : s.st[j].pars) c[j] += a * E->par[E->P.C[q].off];
            for (size_t u = 0; u < part[i].size(); ++u) { const Part& P = part[i][u]; if (P.e.empty()) continue; std::vector<float> v(P.start.size() - 1); for (size_t q = 0; q < v.size(); ++q) { double z = 0; for (int r = P.start[q]; r < P.start[q + 1]; ++r) z += c[P.e[r].term] * P.e[r].v; v[q] = (float)z; } g.set_csr(id[i], (int)u, v); } }
    }
};
