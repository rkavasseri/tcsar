// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.1 host test: the device pipeline (host emulation of the same stage
// functions, FP32) vs the direct FP64 sum and the K4.0 FP64 butterfly.
//   c++ -std=c++17 -O2 -I tccore/include -I src/backprojection/include k4_host_test.cpp
#include "k4_check.h"

#include <cstdlib>

using namespace k4_test;

int main() {
    tally T;
    for (unsigned n : {64u, 128u}) {
        const auto ts = default_targets(n);
        const problem P = make_problem(n, ts);
        const std::vector<cd> ref = direct_all(P);
        const std::vector<cf> f = to_cf(P.f);
        const unsigned Lmax = unsigned(std::log2(double(n)));
        for (const config& c : configs()) {
            const unsigned L = Lmax - c.dL;
            butterfly B(P, L, c.q);
            const std::vector<cd> u = B.run();
            const double ref_err = rel_l2_cd(u, ref);
            for (bool exact : {true, false}) {
                const plan pl(to_geom(P), L, c.q, exact);
                T.check(exact ? "host/fp64ph" : "host/offph", n, L, c.q, pl.run_host(f.data()), ref, ref_err, u, P, ts);
            }
        }
    }
    std::printf("%d / %d passed\n", T.total - T.failures, T.total);
    return T.failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
