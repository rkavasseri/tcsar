// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// The fixed-start counterexample (paper review R1, draft-2 validation): an exact
// eigenpair that is not the leading one, which the residual monitor accepts from
// the default start basis. Shared by certify_test.cpp and device_test.cu.
#pragma once

#include <complex>
#include <vector>

#include <tceig/tceig.h>

namespace tceig_test {

// The fixed-start counterexample: Gamma = 0.96875 I + weight u u^H (weight 0.5 in the review), |u_i| = 1/4,
// u orthogonal to the default start basis (draft-2 validation vector).
inline const double kCounterU[16][2] = {
    {-4.308970457119537523e-02, -2.462585579425963789e-01}, {-1.618545409454894557e-01, 1.905337439282734635e-01},
    {-2.499988701393493495e-01, -7.516176213642248270e-04}, {-2.485660446216590436e-01, -2.673801528055910412e-02},
    {2.492793814837897526e-01, -1.896813029951087415e-02},  {1.219469521882343421e-01, -2.182405573031751811e-01},
    {-2.432748928558137458e-01, -5.759623690825938641e-02}, {-1.238217965495481687e-01, 2.171823259366247316e-01},
    {1.152346981694644945e-01, -2.218579823621237568e-01},  {-2.160590209720116284e-01, -1.257716162598534471e-01},
    {-2.466545367948383416e-01, -4.076198570388519377e-02}, {1.554018494118115934e-01, -1.958322373854433363e-01},
    {4.350998713106272314e-02, 2.461846482213193577e-01},   {2.324944570659285281e-01, 9.190390325562412810e-02},
    {2.027079357576532792e-01, -1.463198304430097241e-01},  {9.394033393425119116e-02, 2.316791178771219761e-01}};

inline std::vector<tceig::cf> counterexample(long double weight = 0.5L) {
    std::vector<tceig::cf> A(256);
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) {
            const std::complex<long double> ui(kCounterU[i][0], kCounterU[i][1]), uj(kCounterU[j][0], kCounterU[j][1]);
            const std::complex<long double> x = std::complex<long double>(i == j ? 0.96875L : 0.0L) + weight * ui * std::conj(uj);
            A[i * 16 + j] = {float(x.real()), float(x.imag())};
        }
    return A;
}

}  // namespace tceig_test
