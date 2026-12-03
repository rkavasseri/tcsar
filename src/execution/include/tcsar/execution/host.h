// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "contract.h"
#include <tcsar/fastconv_host.h>
#include <chrono>

namespace tcsar::execution {
struct timings { double input_seconds=0, range_seconds=0, focus_seconds=0, accumulate_seconds=0, wall_seconds=0; };
struct result { std::vector<cf> image; plan schedule; timings time; std::size_t input_bytes=0; };
using clock = std::chrono::steady_clock;
inline double seconds(clock::time_point t) { return std::chrono::duration<double>(clock::now()-t).count(); }

template<unsigned FFT>
inline result run_host_impl(const acquisition& a, pulse_source& source, const plan& p) {
    const auto start=clock::now(); result out; out.schedule=p;
    out.image.assign(pixels(a.grid),cf{0,0});
    std::vector<cf> raw(std::size_t(p.pulse_batch)*a.grid.n_range), compressed(raw.size()), partial(out.image.size());
    std::vector<position> trajectory(p.pulse_batch);
    const auto h=matched_filter(a);
    for (unsigned first=0;first<a.grid.n_pulses;) {
        const unsigned count=std::min(p.pulse_batch,a.grid.n_pulses-first);
        auto t=clock::now();source.read(first,count,raw.data(),trajectory.data());
        for (std::size_t i=0;i<std::size_t(count)*a.grid.n_range;++i)
            if (!finite(raw[i])) throw std::runtime_error("nonfinite raw echo");
        for (unsigned i=0;i<count;++i) {
            const auto q=trajectory[i];
            if (!std::isfinite(q.x)||!std::isfinite(q.y)||!std::isfinite(q.z)||q.z<=a.grid.z_img)
                throw std::runtime_error("invalid platform position (must lie above flat image plane)");
            const auto& g=a.grid;
            const double xmax=g.x0+(g.nx-1)*g.dx,ymax=g.y0+(g.ny-1)*g.dy;
            const double nearest=std::hypot(q.x-std::clamp(q.x,g.x0,xmax),q.y-std::clamp(q.y,g.y0,ymax),q.z-g.z_img);
            double farthest=0;
            for(double x:{g.x0,xmax})for(double y:{g.y0,ymax})
                farthest=std::max(farthest,std::hypot(q.x-x,q.y-y,q.z-g.z_img));
            const double low=(nearest-g.r0)/g.dr,high=(farthest-g.r0)/g.dr+a.chirp.size();
            if(!std::isfinite(low)||!std::isfinite(high)||low<0||high>g.n_range)
                throw std::runtime_error("receive window does not contain full echoes for the requested image");
        }
        out.time.input_seconds+=seconds(t);
        out.input_bytes+=std::size_t(count)*(std::size_t(a.grid.n_range)*sizeof(cf)+sizeof(position));
        t=clock::now();
        const fastconv::geometry cg{a.grid.n_range,a.grid.n_range,int(h.size())-1,unsigned(h.size())};
        fastconv::host::run<FFT,tcfft::FP32>(raw.data(),a.grid.n_range,h.data(),compressed.data(),a.grid.n_range,cg,count);
        out.time.range_seconds+=seconds(t);
        t=clock::now(); auto bg=a.grid;bg.n_pulses=count;
        bp::tiled_host(compressed.data(),trajectory.data(),bg,partial.data());
        out.time.focus_seconds+=seconds(t);
        t=clock::now();
        for (std::size_t i=0;i<out.image.size();++i) out.image[i]=out.image[i]+partial[i];
        out.time.accumulate_seconds+=seconds(t);
        first+=count;
    }
    for (auto& z:out.image) {
        z.re/=a.grid.n_pulses;z.im/=a.grid.n_pulses;
        if (!finite(z)) throw std::runtime_error("nonfinite focused image");
    }
    out.time.wall_seconds=seconds(start);return out;
}

inline result run_host(const acquisition& a, pulse_source& source, unsigned batch=8, unsigned fft=256,
                       std::size_t budget=std::numeric_limits<std::size_t>::max()) {
    const auto p=make_plan(a,batch,fft,budget);
    return fft==256 ? run_host_impl<256>(a,source,p) : run_host_impl<1024>(a,source,p);
}
} // namespace tcsar::execution
