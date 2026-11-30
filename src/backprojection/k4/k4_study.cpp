// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.0 study: butterfly vs direct frequency-domain back-projection (FP64).
// Sweeps Chebyshev order q (rank r = q^2) and tree depth L; reports relative
// L2 error vs the direct sum (on all pixels, or a random subset for large
// problems), point-target focus, and operation counts vs direct.
//   c++ -std=c++17 -O3 -I src/backprojection k4_study.cpp && ./a.out [--big]
#include "k4_scene.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

using namespace tcsar::k4;

int main(int argc, char** argv) {
    const bool big = argc > 1 && std::strcmp(argv[1], "--big") == 0;
    std::vector<unsigned> sizes = big ? std::vector<unsigned>{64, 128, 256} : std::vector<unsigned>{64, 128};
    std::printf("{\"note\":\"rel_l2 vs direct FP64 sum; macs/phases are complex multiply-adds / phase evaluations\"}\n");
    for (unsigned n : sizes) {
        const std::vector<target> ts = default_targets(n);
        const problem P = make_problem(n, ts);
        // Reference: direct sum on all pixels (n <= 128) or 2048 random pixels.
        std::vector<std::pair<unsigned, unsigned>> px;
        std::mt19937 rng(n);
        if (n <= 128) {
            for (unsigned j = 0; j < n; ++j)
                for (unsigned i = 0; i < n; ++i) px.push_back({i, j});
        } else {
            for (unsigned k = 0; k < 2048; ++k) px.push_back({unsigned(rng() % n), unsigned(rng() % n)});
            for (const target& t : ts) px.push_back({unsigned(std::lround((t.X - P.x0) / P.dx)), unsigned(std::lround((t.Y - P.y0) / P.dy))});
        }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<cd> ref;
        for (auto& q : px) ref.push_back(direct_pixel(P, q.first, q.second));
        const double t_direct = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() *
                                (double(n) * n / px.size());
        const double direct_ops = double(n) * n * P.np * P.nk;
        const unsigned Lmax = unsigned(std::log2(double(n)));
        for (unsigned L = std::max(2u, Lmax - 2); L <= Lmax; ++L)
            for (unsigned q : (n > 128 ? std::vector<unsigned>{4u, 5u, 6u} : std::vector<unsigned>{4u, 5u, 6u, 7u, 8u, 10u})) {
                butterfly B(P, L, q);
                counts c;
                auto t1 = std::chrono::steady_clock::now();
                const std::vector<cd> u = B.run(&c);
                const double t_bf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                long double num = 0, den = 0;
                for (std::size_t k = 0; k < px.size(); ++k) {
                    const cd v = u[std::size_t(px[k].second) * n + px[k].first];
                    num += std::norm(v - ref[k]);
                    den += std::norm(ref[k]);
                }
                const double rel = double(std::sqrt(num / den));
                // Focus: peak near each target.
                int focused = 0;
                for (const target& t : ts) {
                    const int ci = int(std::lround((t.X - P.x0) / P.dx)), cj = int(std::lround((t.Y - P.y0) / P.dy));
                    double best = -1;
                    int bi = 0, bj = 0;
                    for (int j = std::max(0, cj - 4); j <= std::min(int(n) - 1, cj + 4); ++j)
                        for (int i = std::max(0, ci - 4); i <= std::min(int(n) - 1, ci + 4); ++i) {
                            const double m = std::norm(u[std::size_t(j) * n + i]);
                            if (m > best) { best = m; bi = i; bj = j; }
                        }
                    focused += std::abs(bi - ci) <= 1 && std::abs(bj - cj) <= 1;
                }
                std::printf("{\"n\":%u,\"L\":%u,\"q\":%u,\"r\":%u,\"rel_l2\":%.3e,\"db\":%.1f,\"focused\":\"%d/%zu\","
                            "\"macs\":%.3e,\"phases\":%.3e,\"direct_ops\":%.3e,\"ops_ratio\":%.3f,"
                            "\"t_butterfly_s\":%.3f,\"t_direct_s_est\":%.3f}\n",
                            n, L, q, q * q, rel, 20.0 * std::log10(rel), focused, ts.size(), c.macs, c.phases,
                            direct_ops, (c.macs + c.phases) / direct_ops, t_bf, t_direct);
                std::fflush(stdout);
            }
    }
    return 0;
}
