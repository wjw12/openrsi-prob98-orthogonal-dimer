#include "problem.hpp"
int main() { NT = 2; Setup S; S.build(false, false); for (auto& s : S.E.sec) if (s.n > 5000) printf("%s %d\n", s.name.c_str(), (int)s.n); }
