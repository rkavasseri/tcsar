// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tcsar/backprojection.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tcsar::execution {
using cf = bp::cf;
using position = bp::pos3;
using geometry = bp::geometry;

inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("dimension/byte-count overflow");
    return a * b;
}
inline std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::invalid_argument("byte-count overflow");
    return a + b;
}
inline std::size_t pixels(const geometry& g) { return checked_product(g.nx, g.ny); }
inline bool finite(cf a) { return std::isfinite(a.re) && std::isfinite(a.im); }

struct acquisition {
    geometry grid{};
    std::vector<cf> chirp; // sampled transmitted complex envelope; not a filter
    void validate() const {
        const auto& g = grid;
        if (!g.n_pulses || !g.n_range || !g.nx || !g.ny || chirp.empty() || chirp.size() > g.n_range)
            throw std::invalid_argument("empty dimensions or invalid chirp length");
        for (double x : {g.r0,g.dr,g.wavelength,g.x0,g.y0,g.dx,g.dy,g.z_img})
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite geometry");
        if (g.r0 <= 0 || g.dr <= 0 || g.wavelength <= 0 || g.dx <= 0 || g.dy <= 0)
            throw std::invalid_argument("ranges, wavelength and grid spacing must be positive");
        if (g.n_range > unsigned(std::numeric_limits<int>::max()/2) ||
            !std::isfinite(g.x0+(g.nx-1)*g.dx) || !std::isfinite(g.y0+(g.ny-1)*g.dy))
            throw std::invalid_argument("grid extent or K8 range index out of bounds");
        // The existing K8 host emulator uses a fixed 1024-sample window.
        const double half = .5 * (bp::kTile - 1) * std::hypot(g.dx,g.dy) / g.dr + 2;
        if (half > 511) throw std::invalid_argument("K8 host tile window exceeds 1024 samples");
        double energy = 0;
        for (cf z : chirp) {
            if (!finite(z)) throw std::invalid_argument("nonfinite chirp");
            energy += double(z.re)*z.re + double(z.im)*z.im;
        }
        if (!(energy > 0) || !std::isfinite(energy)) throw std::invalid_argument("invalid chirp energy");
        checked_product(checked_product(g.n_pulses,g.n_range),sizeof(cf));
        checked_product(pixels(g),sizeof(cf));
    }
};

struct plan {
    unsigned pulse_batch = 0, fft_size = 256;
    std::size_t raw_batch_bytes = 0, compressed_batch_bytes = 0;
    std::size_t trajectory_batch_bytes = 0, image_bytes = 0, partial_image_bytes = 0, filter_bytes = 0;
    std::size_t managed_buffer_bytes = 0;
    std::size_t full_compressed_history_bytes = 0;
    unsigned batches = 0;
};

inline plan make_plan(const acquisition& a, unsigned batch, unsigned fft,
                      std::size_t managed_budget = std::numeric_limits<std::size_t>::max()) {
    a.validate();
    if (!batch || (fft != 256 && fft != 1024))
        throw std::invalid_argument("batch must be positive; supported FFT lengths: 256, 1024");
    if (a.chirp.size() > fft) throw std::invalid_argument("chirp longer than FFT");
    plan p;
    p.pulse_batch = std::min(batch,a.grid.n_pulses); p.fft_size = fft;
    p.raw_batch_bytes = checked_product(checked_product(p.pulse_batch,a.grid.n_range),sizeof(cf));
    p.compressed_batch_bytes = p.raw_batch_bytes;
    p.trajectory_batch_bytes = checked_product(p.pulse_batch,sizeof(position));
    p.image_bytes = checked_product(pixels(a.grid),sizeof(cf));
    p.partial_image_bytes = p.image_bytes;
    p.filter_bytes = checked_product(a.chirp.size(),sizeof(cf));
    for (auto n : {p.raw_batch_bytes,p.compressed_batch_bytes,p.trajectory_batch_bytes,
                   p.image_bytes,p.partial_image_bytes,p.filter_bytes})
        p.managed_buffer_bytes = checked_sum(p.managed_buffer_bytes,n);
    p.full_compressed_history_bytes = checked_product(checked_product(a.grid.n_pulses,a.grid.n_range),sizeof(cf));
    p.batches = 1 + (a.grid.n_pulses-1)/p.pulse_batch;
    if (p.managed_buffer_bytes > managed_budget)
        throw std::invalid_argument("managed-buffer budget exceeded (FFT/emulator/reader overhead is additional)");
    return p;
}

// Producer owns file/sensor I/O. read() must fill exactly count pulse-major
// records. Exceptions abort the run; no partial image is a valid product.
struct pulse_source {
    virtual ~pulse_source() = default;
    virtual void read(unsigned first, unsigned count, cf* raw, position* platform) = 0;
};

inline std::vector<cf> matched_filter(const acquisition& a) {
    double energy=0;
    for (auto z:a.chirp) energy+=double(z.re)*z.re+double(z.im)*z.im;
    std::vector<cf> h(a.chirp.size());
    for (std::size_t k=0;k<h.size();++k) {
        auto z=a.chirp[h.size()-1-k];
        h[k]={float(z.re/energy),float(-z.im/energy)};
    }
    return h;
}
} // namespace tcsar::execution
