// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Matched-accuracy driver (tceig side). Reads a complex64 stack [date][row][col]
// and a list of sample pixel indices (uint32), uses the N most recent dates and
// the standard window for N, and for each variant
//   HERK precision {fp32, fp16x3} x certificate {off, on} x tolerance multiplier
// times the complete fused pipeline (stack in device memory -> unit phasors) and
// writes the phases of the sample pixels to <out_prefix>_N<n>_<variant>.bin
// (complex64, [sample][date]) for tceig/bench/matched_accuracy.py.
//   hipcc/nvcc -std=c++17 -O3 -I tccore/include -I tceig/include bench_matched.cu
//   ./bench_matched <stack.bin> <dates> <rows> <cols> <samples.u32> <N> <out_prefix> [reps]
#include <tceig/kernels.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

using cf = tceig::cf;

struct timing { double med, p10, p90, mn; };

template <class F>
static timing time_ms(F&& f, int reps) {
    RT(Event_t) a, b;
    CK(RT(EventCreate)(&a));
    CK(RT(EventCreate)(&b));
    f();  // warm up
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
    auto q = [&](double x) { return double(t[std::min<std::size_t>(t.size() - 1, std::size_t(x * (t.size() - 1) + 0.5))]); };
    return {q(0.5), q(0.1), q(0.9), double(t.front())};
}

struct ctx {
    const cf* dstack;
    tceig::image img;
    unsigned wr, wc;
    std::size_t P;
    const std::vector<std::uint32_t>* samples;
    const char* out_prefix;
    int reps;
};

template <class E>
static void run(const ctx& c, const char* herk, float tol_mult) {
    constexpr unsigned N = E::size;
    cf* dph;
    int* dit;
    CK(RT(Malloc)(&dph, c.P * N * sizeof(cf)));
    CK(RT(Malloc)(&dit, c.P * sizeof(int)));
    CK(RT(Memset)(dph, 0, c.P * N * sizeof(cf)));
    CK(tceig::configure<E>());
    const unsigned nb = unsigned(tceig::blocks_for<E>(c.P));
    const float tol = E::default_tol * tol_mult;
    const timing t = time_ms([&] {
        tceig::phase_link_kernel<E><<<nb, E::block_threads, E::lds_bytes>>>(c.dstack, c.img, c.wr, c.wc, 1, 0, c.P, dph,
                                                                            nullptr, dit, 200u, tol);
    }, c.reps);
    CK(RT(GetLastError)());
    std::vector<int> it(c.P);
    CK(RT(Memcpy)(it.data(), dit, c.P * sizeof(int), RT(MemcpyDeviceToHost)));
    double mean = 0;
    int mx = 0;
    std::size_t nonconv = 0;
    for (int x : it) { mean += std::abs(x); mx = std::max(mx, std::abs(x)); nonconv += x <= 0; }
    mean /= double(c.P);
    char tag[96];
    std::snprintf(tag, sizeof tag, "%s_cert%d_tol%g", herk, int(E::certify), double(tol_mult));
    std::printf("{\"bench\":\"matched\",\"impl\":\"tceig\",\"variant\":\"%s\",\"herk\":\"%s\",\"certify\":%d,"
                "\"tol_mult\":%g,\"tol\":%.4e,\"N\":%u,\"window\":\"%ux%u\",\"pixels\":%zu,\"ms\":%.4f,\"ms_p10\":%.4f,"
                "\"ms_p90\":%.4f,\"ms_min\":%.4f,\"reps\":%d,\"iters_mean\":%.3f,\"iters_max\":%d,\"nonconverged\":%zu}\n",
                tag, herk, int(E::certify), double(tol_mult), double(tol), N, c.wr, c.wc, c.P, t.med, t.p10, t.p90,
                t.mn, c.reps, mean, mx, nonconv);
    std::fflush(stdout);
    // Phases of the sample pixels only.
    std::vector<cf> ph(c.P * N), out;
    CK(RT(Memcpy)(ph.data(), dph, ph.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
    out.reserve(c.samples->size() * N);
    for (std::uint32_t s : *c.samples)
        for (unsigned d = 0; d < N; ++d) out.push_back(ph[std::size_t(s) * N + d]);
    const std::string fn = std::string(c.out_prefix) + "_N" + std::to_string(N) + "_" + tag + ".bin";
    if (FILE* f = std::fopen(fn.c_str(), "wb")) { std::fwrite(out.data(), sizeof(cf), out.size(), f); std::fclose(f); }
    (void)RT(Free)(dph);
    (void)RT(Free)(dit);
}

template <class... X>
using B = tceig::Block<X...>;

template <unsigned N>
static void sweep(const ctx& c) {
    namespace t = tceig;
    // Tolerance multipliers on EIG::default_tol, so both codes are swept toward
    // common targets. Host emulation: 1/16 still converges everywhere (about 10x
    // smaller error than the default for ~25% more iterations); 1/64 reaches the
    // FP32 floor and some pixels stop at the cap (reported as non-converged).
    const float mults[] = {0.0625f, 0.25f, 1.0f, 4.0f, 16.0f, 64.0f};
    for (float m : mults) run<B<t::Size<N>, t::Vectors<1>>>(c, "fp32", m);
    for (float m : {0.0625f, 1.0f}) run<B<t::Size<N>, t::Vectors<1>, t::Certify<true>>>(c, "fp32", m);
#if !defined(TCEIG_NO_MATRIX)
    for (float m : mults) run<B<t::Size<N>, t::Vectors<1>, t::HerkPrec<t::FP16x3>>>(c, "fp16x3", m);
    for (float m : {0.0625f, 1.0f}) run<B<t::Size<N>, t::Vectors<1>, t::HerkPrec<t::FP16x3>, t::Certify<true>>>(c, "fp16x3", m);
#endif
}

int main(int argc, char** argv) {
    if (argc < 8) {
        std::printf("usage: %s stack.bin dates rows cols samples.u32 N out_prefix [reps]\n", argv[0]);
        return 2;
    }
    const unsigned dates = unsigned(std::atoi(argv[2])), rows = unsigned(std::atoi(argv[3])),
                   cols = unsigned(std::atoi(argv[4])), N = unsigned(std::atoi(argv[6]));
    const int reps = argc > 8 ? std::atoi(argv[8]) : 31;
    if (N > dates) { std::printf("N > dates\n"); return 2; }
    const std::size_t P = std::size_t(rows) * cols;
    std::vector<cf> stack(std::size_t(dates) * P);
    FILE* f = std::fopen(argv[1], "rb");
    if (!f || std::fread(stack.data(), sizeof(cf), stack.size(), f) != stack.size()) { std::printf("cannot read %s\n", argv[1]); return 2; }
    std::fclose(f);
    std::vector<std::uint32_t> samples;
    if (FILE* g = std::fopen(argv[5], "rb")) {
        std::uint32_t s;
        while (std::fread(&s, sizeof s, 1, g) == 1) samples.push_back(s);
        std::fclose(g);
    }
    if (samples.empty()) { std::printf("cannot read samples %s\n", argv[5]); return 2; }
    for (std::uint32_t s : samples) if (s >= P) { std::printf("sample index out of range\n"); return 2; }
    cf* d;
    CK(RT(Malloc)(&d, std::size_t(N) * P * sizeof(cf)));
    CK(RT(Memcpy)(d, stack.data() + std::size_t(dates - N) * P, std::size_t(N) * P * sizeof(cf), RT(MemcpyHostToDevice)));
    ctx c{d, tceig::image{rows, cols, P}, 0, 0, P, &samples, argv[7], reps};
    // Same windows as the synthetic and real-data benchmarks.
    switch (N) {
        case 16: c.wr = 7;  c.wc = 7;  sweep<16>(c); break;
        case 32: c.wr = 9;  c.wc = 9;  sweep<32>(c); break;
        case 48: c.wr = 11; c.wc = 11; sweep<48>(c); break;
        case 64: c.wr = 11; c.wc = 15; sweep<64>(c); break;
        default: std::printf("N must be 16, 32, 48 or 64\n"); return 2;
    }
    (void)RT(Free)(d);
    return 0;
}
