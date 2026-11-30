// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.1 benchmark: FP32 butterfly back-projection vs K8 tiled at the same image
// size (n x n pixels) and pulse count (n). K4 runs on the frequency-domain
// problem (n pulses x n wavenumbers; the per-pulse range FFT is not timed,
// it is O(n^2 log n) and shared by any frequency-domain method). Reports
// end-to-end and per-stage times, sampled accuracy vs the direct FP64 sum,
// and the speedup over K8 tiled.
//   hipcc/nvcc -std=c++17 -O3 -I tccore/include -I src/backprojection/include -I src/backprojection/tests bench_k4.cu
#include <algorithm>
#include <cstring>
#include <random>
#include <string>

#include "k4_check.h"
#include "scenario.h"

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

using namespace k4_test;
namespace bp = tcsar::bp;

template <class F>
double median_ms(F&& f, int reps = 5) {
    RT(Event_t) a, b;
    CK(RT(EventCreate)(&a));
    CK(RT(EventCreate)(&b));
    f();
    CK(RT(DeviceSynchronize)());
    std::vector<float> t;
    for (int i = 0; i < reps; ++i) {
        CK(RT(EventRecord)(a, 0));
        f();
        CK(RT(EventRecord)(b, 0));
        CK(RT(EventSynchronize)(b));
        float ms;
        CK(RT(EventElapsedTime)(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

struct stage_timer {
    std::vector<std::pair<std::string, RT(Event_t)>> ev;
    static void hook(const char* n, void* c) {
        auto* s = static_cast<stage_timer*>(c);
        RT(Event_t) e;
        CK(RT(EventCreate)(&e));
        CK(RT(EventRecord)(e, 0));
        s->ev.push_back({n, e});
    }
};

static double k8_tiled_ms(unsigned n) {
    const double x0 = 4600.0 - 0.5 * n * 0.25, y0 = -0.5 * n * 0.25;
    const bp_test::scene s = bp_test::make_scene(n, n, n, {{x0 + n * 0.1, y0 + n * 0.1, 1.0}});
    bp::cf *dd, *dt;
    bp::pos3* dp;
    CK(RT(Malloc)(&dd, s.data.size() * sizeof(bp::cf)));
    CK(RT(Malloc)(&dp, s.plat.size() * sizeof(bp::pos3)));
    CK(RT(Malloc)(&dt, std::size_t(n) * n * sizeof(bp::cf)));
    CK(RT(Memcpy)(dd, s.data.data(), s.data.size() * sizeof(bp::cf), RT(MemcpyHostToDevice)));
    CK(RT(Memcpy)(dp, s.plat.data(), s.plat.size() * sizeof(bp::pos3), RT(MemcpyHostToDevice)));
    constexpr unsigned C = 32;
    const std::size_t lds = bp::lds_bytes_tiled<C>(s.g);
    const dim3 grid((n + 15) / 16, (n + 15) / 16);
    const double t = median_ms([&] { bp::bp_tiled_kernel<C><<<grid, bp::kTile * bp::kTile, lds>>>(dd, dp, s.g, dt); });
    CK(RT(GetLastError)());
    (void)RT(Free)(dd); (void)RT(Free)(dp); (void)RT(Free)(dt);
    return t;
}

static void run(unsigned n) {
    const double t8 = k8_tiled_ms(n);
    const auto ts = default_targets(n);
    const problem P = make_problem(n, ts);
    const std::vector<cf> f = to_cf(P.f);
    // Sampled reference: random pixels plus the target pixels.
    std::vector<std::pair<unsigned, unsigned>> px;
    std::mt19937 rng(n);
    const unsigned ns = n <= 512 ? 256 : 64;
    for (unsigned k = 0; k < ns; ++k) px.push_back({unsigned(rng() % n), unsigned(rng() % n)});
    for (const target& t : ts) px.push_back({unsigned(std::lround((t.X - P.x0) / P.dx)), unsigned(std::lround((t.Y - P.y0) / P.dy))});
    std::vector<cd> ref;
    for (auto& q : px) ref.push_back(direct_pixel(P, q.first, q.second));
    const unsigned Lmax = unsigned(std::log2(double(n)));
    // Production-relevant configs (accuracy plateaus from n = 512, K4_1_RESULTS.md):
    // (0,4) -58 dB, (1,6) -64..-72 dB (cheapest at -60 dB), (0,5) -82..-88 dB.
    for (const config& c : {config{0, 4}, config{1, 6}, config{0, 5}})
      for (bool exact : {true, false}) {
        const unsigned L = Lmax - c.dL;
        const plan pl(to_geom(P), L, c.q, exact);
        const std::size_t nc = pl.coef_count(), npx = std::size_t(n) * n;
        float* dM;
        cf *df, *dw, *d0, *d1, *di;
        CK(RT(Malloc)(&dM, pl.matrices().size() * sizeof(float)));
        CK(RT(Malloc)(&df, f.size() * sizeof(cf)));
        CK(RT(Malloc)(&dw, f.size() * sizeof(cf)));
        CK(RT(Malloc)(&d0, nc * sizeof(cf)));
        CK(RT(Malloc)(&d1, nc * sizeof(cf)));
        CK(RT(Malloc)(&di, npx * sizeof(cf)));
        CK(RT(Memcpy)(dM, pl.matrices().data(), pl.matrices().size() * sizeof(float), RT(MemcpyHostToDevice)));
        CK(RT(Memcpy)(df, f.data(), f.size() * sizeof(cf), RT(MemcpyHostToDevice)));
        const double t4 = median_ms([&] { run_device(pl, dM, df, dw, d0, d1, di); });
        CK(RT(GetLastError)());
        // Per-stage breakdown from one instrumented run.
        stage_timer st;
        stage_timer::hook("start", &st);
        run_device(pl, dM, df, dw, d0, d1, di, &stage_timer::hook, &st);
        CK(RT(DeviceSynchronize)());
        double lsrc = 0, ltgt = 0, leaf = 0, sw = 0, fin = 0;
        for (std::size_t k = 1; k < st.ev.size(); ++k) {
            float ms;
            CK(RT(EventElapsedTime)(&ms, st.ev[k - 1].second, st.ev[k].second));
            const std::string& nm = st.ev[k].first;
            (nm == "leaf" ? leaf : nm == "switch" ? sw : nm == "level_src" ? lsrc : nm == "level_tgt" ? ltgt : fin) += ms;
        }
        for (auto& e : st.ev) (void)RT(EventDestroy)(e.second);
        std::vector<cf> img(npx);
        CK(RT(Memcpy)(img.data(), di, npx * sizeof(cf), RT(MemcpyDeviceToHost)));
        long double num = 0, den = 0;
        for (std::size_t k = 0; k < px.size(); ++k) {
            const cf v = img[std::size_t(px[k].second) * n + px[k].first];
            num += std::norm(cd(v.re, v.im) - ref[k]);
            den += std::norm(ref[k]);
        }
        const double rel = double(std::sqrt(num / den));
        const double r = c.q * c.q, macs = 16.0 * r * r * double(pl.pairs() / 4) * L;  // level MACs
        std::printf("{\"bench\":\"k4_butterfly\",\"phase\":\"%s\",\"n\":%u,\"L\":%u,\"q\":%u,\"r\":%u,\"k4_ms\":%.3f,\"k8_tiled_ms\":%.3f,"
                    "\"speedup_vs_k8\":%.3f,\"rel_l2_sampled\":%.2e,\"db\":%.1f,\"leaf_ms\":%.3f,\"level_src_ms\":%.3f,"
                    "\"switch_ms\":%.3f,\"level_tgt_ms\":%.3f,\"final_ms\":%.3f,\"level_gmacs_per_s\":%.1f,\"coef_mb\":%.1f}\n",
                    exact ? "fp64" : "fp64ref+fp32off", n, L, c.q, c.q * c.q, t4, t8, t8 / t4, rel, 20 * std::log10(rel), leaf, lsrc, sw, ltgt, fin,
                    macs / ((lsrc + ltgt) * 1e-3) * 1e-9, double(nc) * sizeof(cf) * 1e-6);
        std::fflush(stdout);
        (void)RT(Free)(dM); (void)RT(Free)(df); (void)RT(Free)(dw); (void)RT(Free)(d0); (void)RT(Free)(d1); (void)RT(Free)(di);
    }
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    for (unsigned n : small ? std::vector<unsigned>{256, 512} : std::vector<unsigned>{512, 1024, 2048, 4096}) run(n);
    return 0;
}
