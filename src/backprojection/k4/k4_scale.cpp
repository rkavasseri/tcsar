// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.1 accuracy vs problem size (sampled), host emulation; FP32 arithmetic error (~4e-7) is negligible.
//   c++ -std=c++17 -O3 -I tccore/include -I src/backprojection/include -I src/backprojection/k4 k4_scale.cpp && ./a.out 128 256 512 1024
#include "k4_check.h"
#include <random>
using namespace k4_test;
int main(int argc, char** argv) {
    for (int a = 1; a < argc; ++a) {
        const unsigned n = unsigned(atoi(argv[a]));
        const auto ts = default_targets(n);
        const problem P = make_problem(n, ts);
        const std::vector<cf> f = to_cf(P.f);
        std::mt19937 rng(n);
        std::vector<std::pair<unsigned, unsigned>> px;
        for (unsigned k = 0; k < 192; ++k) px.push_back({unsigned(rng() % n), unsigned(rng() % n)});
        for (const target& t : ts) px.push_back({unsigned(std::lround((t.X - P.x0) / P.dx)), unsigned(std::lround((t.Y - P.y0) / P.dy))});
        std::vector<cd> ref;
        for (auto& q : px) ref.push_back(direct_pixel(P, q.first, q.second));
        const unsigned Lmax = unsigned(std::log2(double(n)));
        const config cs[] = {{0, 4}, {0, 5}, {1, 6}};
        for (const config& c : cs) {
            for (bool exact : {true, false}) { const plan pl(to_geom(P), Lmax - c.dL, c.q, exact);
            const auto img = pl.run_host(f.data());
            long double num = 0, den = 0;
            for (std::size_t k = 0; k < px.size(); ++k) {
                const cf v = img[std::size_t(px[k].second) * n + px[k].first];
                num += std::norm(cd(v.re, v.im) - ref[k]); den += std::norm(ref[k]);
            }
            const double e = double(std::sqrt(num / den));
            std::printf("{\"phase\":\"%s\",\"n\":%u,\"ds\":%.3f,\"dL\":%u,\"q\":%u,\"rel_l2\":%.2e,\"db\":%.1f}\n", exact ? "fp64" : "offset", n, P.ds, c.dL, c.q, e, 20 * std::log10(e));
            std::fflush(stdout); }
        }
    }
}
