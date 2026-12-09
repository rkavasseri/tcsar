// SPDX-License-Identifier: Apache-2.0
// Host-only reproducer of residual acceptance at a non-leading eigenpair.
// This documents a limitation; it is not an implementation of a solver fix.
#include <tceig/tceig.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using E = tceig::Block<tceig::Size<16>, tceig::Vectors<1>>;
    using z = std::complex<long double>;
    constexpr unsigned N = 16;
    std::ifstream input(argv[1]);
    std::vector<z> u(N);
    long double unorm = 0, modulus_error = 0;
    for (auto& x : u) {
        long double re, im;
        if (!(input >> re >> im)) return 2;
        x = z(re, im);
        unorm += std::norm(x);
        modulus_error = std::max(modulus_error, std::abs(std::abs(x) - 0.25L));
    }
    if (std::abs(unorm - 1) > 1e-12L || modulus_error > 1e-12L) return 2;
    long double start_projection = 0;
    for (unsigned b = 0; b < 4; ++b) {
        z overlap = 0;
        for (unsigned i = 0; i < N; ++i) {
            const auto q = tceig::detail::pseudo_random(i, b, 0);
            overlap += std::conj(z(q.re, q.im)) * u[i];
        }
        start_projection = std::max(start_projection, std::abs(overlap));
    }
    std::vector<tceig::cf> A(N * N), v(N);
    for (unsigned i = 0; i < N; ++i)
        for (unsigned j = 0; j < N; ++j) {
            const z x = z(i == j ? 0.96875L : 0.0L) + 0.5L * u[i] * std::conj(u[j]);
            A[i * N + j] = {float(x.real()), float(x.imag())};
        }
    std::vector<unsigned char> lds(E::lds_bytes);
    E::load_matrix(lds.data(), A.data(), N);
    E::solve(lds.data());
    E::store_vectors(lds.data(), v.data());
    const auto status = E::status(lds.data(), 0);
    const float lambda = E::eigenvalue(lds.data(), 0, 0);
    z overlap = 0;
    long double residual2 = 0, diagonal_error = 0;
    for (unsigned i = 0; i < N; ++i) {
        overlap += std::conj(u[i]) * z(v[i].re, v[i].im);
        z r = 0;
        for (unsigned j = 0; j < N; ++j)
            r += z(A[i * N + j].re, A[i * N + j].im) * z(v[j].re, v[j].im);
        r -= static_cast<long double>(lambda) * z(v[i].re, v[i].im);
        residual2 += std::norm(r);
        diagonal_error = std::max(diagonal_error, std::abs(static_cast<long double>(A[i * N + i].re) - 1));
    }
    std::printf("{\"case\":\"fixed_start_coherence\",\"backend\":\"host\",\"N\":16,\"B\":4,"
                "\"expected_leading_lambda\":1.46875,\"returned_lambda\":%.17g,"
                "\"converged\":%s,\"iterations\":%u,\"leading_overlap\":%.17g,"
                "\"residual_norm\":%.17g,\"start_projection_max\":%.17g,\"diagonal_max_error\":%.17g}\n",
                double(lambda), status.converged ? "true" : "false", status.iterations,
                double(std::abs(overlap)), double(std::sqrt(residual2)),
                double(start_projection), double(diagonal_error));
    // Success means the documented limitation was reproduced. A future algorithm fix
    // should update this reproducer and the manuscript, rather than preserve the failure.
    return status.converged && std::abs(lambda - 1.46875) > 0.1 &&
                   std::sqrt(residual2) < 1e-5L && std::abs(overlap) < 1e-3L ? 0 : 1;
}
