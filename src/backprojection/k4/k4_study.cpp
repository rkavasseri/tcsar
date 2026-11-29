// K4.0 study: butterfly vs direct frequency-domain back-projection (FP64).
// Sweeps Chebyshev order q (rank r = q^2) and tree depth L; reports relative
// L2 error vs the direct sum (on all pixels, or a random subset for large
// problems), point-target focus, and operation counts vs direct.
//   c++ -std=c++17 -O3 -I src/backprojection k4_study.cpp && ./a.out [--big]
#include "butterfly_ref.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

using namespace tcsar::k4;

struct target { double X, Y, amp; };

// Geometry matched to the K8 tests: platform at x = 0, h = 2000 m, flying
// along y; scene around X = 4600 m (slant ~5 km); L-band k0 = 4 pi / 0.24.
static problem make_problem(unsigned n, const std::vector<target>& ts) {
    problem P;
    P.nx = P.ny = n;
    P.dx = P.dy = 0.25;
    P.x0 = 4600.0 - 0.5 * n * P.dx;
    P.y0 = -0.5 * n * P.dy;
    P.xp = 0.0;
    P.h = 2000.0;
    // Sources: n pulses, n wavenumbers. Sampling chosen so the scene is
    // unaliased: along-track spacing <= lambda R / (2 D), k spacing <= 2 pi / D_range.
    P.np = n;
    P.nk = n;
    const double lambda = 0.24, R = 5000.0, D = n * P.dx * 1.5;
    P.ds = std::min(4.0, lambda * R / (2.0 * D));
    P.s0 = -0.5 * (n - 1) * P.ds;
    P.k0 = 4.0 * M_PI / lambda;
    const double band = 4.0 * M_PI * 300e6 / 3e8;  // 300 MHz
    P.dk = std::min(band / n, 2.0 * M_PI / D);
    P.k0 -= 0.5 * n * P.dk;
    P.f.assign(std::size_t(P.np) * P.nk, cd(0));
    for (unsigned p = 0; p < P.np; ++p)
        for (unsigned m = 0; m < P.nk; ++m) {
            const double s = P.s0 + p * P.ds, k = P.k0 + m * P.dk;
            for (const target& t : ts) P.f[std::size_t(p) * P.nk + m] += t.amp * cis(-phase(P, t.X, t.Y, s, k));
        }
    return P;
}

int main(int argc, char** argv) {
    const bool big = argc > 1 && std::strcmp(argv[1], "--big") == 0;
    std::vector<unsigned> sizes = big ? std::vector<unsigned>{64, 128, 256} : std::vector<unsigned>{64, 128};
    std::printf("{\"note\":\"rel_l2 vs direct FP64 sum; macs/phases are complex multiply-adds / phase evaluations\"}\n");
    for (unsigned n : sizes) {
        const double x0 = 4600.0 - 0.5 * n * 0.25, y0 = -0.5 * n * 0.25;
        const std::vector<target> ts = {{x0 + 0.3 * n * 0.25, y0 + 0.3 * n * 0.25, 1.0},
                                        {x0 + 0.6 * n * 0.25, y0 + 0.5 * n * 0.25, 0.3},
                                        {x0 + 0.5 * n * 0.25, y0 + 0.8 * n * 0.25, 0.1}};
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
