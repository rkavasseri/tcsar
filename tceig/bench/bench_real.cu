// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig on a real SLC stack: fused phase linking (FP32 and FP16x3 HERK) on a
// coregistered complex stack read from a raw file (complex64, [date][row][col],
// e.g. a crop of OPERA CSLC-S1 bursts). The N most recent dates are used for
// N = 16, 32, 48, 64. Writes timing JSON lines, and the phases of the FP16x3 run
// for each N to <out_prefix>_N<n>.bin (complex64, [pixel][date]) for the accuracy
// comparison in tceig/bench/real_compare.py.
//   hipcc/nvcc -std=c++17 -O3 -I tccore/include -I tceig/include bench_real.cu
//   ./bench_real <stack.bin> <dates> <rows> <cols> <out_prefix>
#include <tceig/kernels.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

using cf = tceig::cf;

template <class F>
static double median_ms(F&& f, int reps = 11) {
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

template <class E>
static void run(const char* name, const cf* dstack, tceig::image img, unsigned wr, unsigned wc, std::size_t P,
                const char* out_prefix, bool write) {
    constexpr unsigned N = E::size;
    cf* dph;
    float* dlam;
    int* dit;
    CK(RT(Malloc)(&dph, P * N * sizeof(cf)));
    CK(RT(Malloc)(&dlam, P * sizeof(float)));
    CK(RT(Malloc)(&dit, P * sizeof(int)));
    CK(tceig::configure<E>());
    const unsigned nb = unsigned(tceig::blocks_for<E>(P));
    const double ms = median_ms([&] {
        tceig::phase_link_kernel<E><<<nb, E::block_threads, E::lds_bytes>>>(dstack, img, wr, wc, 1, 0, P, dph, dlam, dit);
    });
    CK(RT(GetLastError)());
    std::vector<int> it(P);
    CK(RT(Memcpy)(it.data(), dit, P * sizeof(int), RT(MemcpyDeviceToHost)));
    double mean = 0;
    int mx = 0, nonconv = 0;
    for (int x : it) { mean += std::abs(x); mx = std::max(mx, std::abs(x)); nonconv += x <= 0; }
    mean /= double(P);
    std::printf("{\"bench\":\"phase_link_real\",\"impl\":\"%s\",\"N\":%u,\"window\":\"%ux%u\",\"pixels\":%zu,\"ms\":%.4f,"
                "\"us_per_px\":%.5f,\"iters_mean\":%.2f,\"iters_max\":%d,\"nonconverged\":%d}\n",
                name, N, wr, wc, P, ms, 1e3 * ms / double(P), mean, mx, nonconv);
    std::fflush(stdout);
    if (write) {
        std::vector<cf> ph(P * N);
        CK(RT(Memcpy)(ph.data(), dph, ph.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
        char fn[512];
        std::snprintf(fn, sizeof fn, "%s_N%u.bin", out_prefix, N);
        FILE* f = std::fopen(fn, "wb");
        if (f) { std::fwrite(ph.data(), sizeof(cf), ph.size(), f); std::fclose(f); }
    }
    (void)RT(Free)(dph); (void)RT(Free)(dlam); (void)RT(Free)(dit);
}

template <unsigned N>
static void sizes(const std::vector<cf>& stack, unsigned dates, unsigned rows, unsigned cols, unsigned wr, unsigned wc,
                  const char* out_prefix) {
    if (N > dates) return;
    const std::size_t P = std::size_t(rows) * cols;
    // N most recent dates: the last N planes of the stack.
    const cf* src = stack.data() + std::size_t(dates - N) * P;
    cf* d;
    CK(RT(Malloc)(&d, std::size_t(N) * P * sizeof(cf)));
    CK(RT(Memcpy)(d, src, std::size_t(N) * P * sizeof(cf), RT(MemcpyHostToDevice)));
    const tceig::image img{rows, cols, P};
    namespace t = tceig;
    run<t::Block<t::Size<N>, t::Vectors<1>>>("fp32", d, img, wr, wc, P, out_prefix, false);
#if !defined(TCEIG_NO_MATRIX)
    run<t::Block<t::Size<N>, t::Vectors<1>, t::HerkPrec<t::FP16x3>>>("fp16x3herk", d, img, wr, wc, P, out_prefix, true);
#else
    run<t::Block<t::Size<N>, t::Vectors<1>>>("fp32_out", d, img, wr, wc, P, out_prefix, true);
#endif
    (void)RT(Free)(d);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::printf("usage: %s stack.bin dates rows cols out_prefix\n", argv[0]);
        return 2;
    }
    const unsigned dates = unsigned(std::atoi(argv[2])), rows = unsigned(std::atoi(argv[3])), cols = unsigned(std::atoi(argv[4]));
    std::vector<cf> stack(std::size_t(dates) * rows * cols);
    FILE* f = std::fopen(argv[1], "rb");
    if (!f || std::fread(stack.data(), sizeof(cf), stack.size(), f) != stack.size()) {
        std::printf("cannot read %s\n", argv[1]);
        return 2;
    }
    std::fclose(f);
    // Same windows as the synthetic benchmark.
    sizes<16>(stack, dates, rows, cols, 7, 7, argv[5]);
    sizes<32>(stack, dates, rows, cols, 9, 9, argv[5]);
    sizes<48>(stack, dates, rows, cols, 11, 11, argv[5]);
    sizes<64>(stack, dates, rows, cols, 11, 15, argv[5]);
    return 0;
}
