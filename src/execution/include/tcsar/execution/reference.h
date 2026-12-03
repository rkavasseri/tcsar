// SPDX-License-Identifier: Apache-2.0
// Independent direct convolution and distance/phase arithmetic. No K3, FFT,
// K8 interpolation helper, or tiled phase approximation enters this oracle.
#pragma once
#include "fixture.h"

namespace tcsar::execution {
inline std::vector<complex_ld> reference_image(const acquisition& a,const memory_source& s) {
    const auto& g=a.grid;a.validate();
    if (s.raw.size()!=std::size_t(g.n_pulses)*g.n_range || s.trajectory.size()!=g.n_pulses)
        throw std::invalid_argument("reference dimensions differ");
    long double energy=0;
    for (auto h:a.chirp) energy+=std::norm(complex_ld(h.re,h.im));
    std::vector<complex_ld> range(s.raw.size());
    for (unsigned p=0;p<g.n_pulses;++p) for(unsigned n=0;n<g.n_range;++n) {
        complex_ld acc=0;
        for(unsigned k=0;k<a.chirp.size() && std::size_t(n)+k<g.n_range;++k) {
            auto x=s.raw[std::size_t(p)*g.n_range+n+k],h=a.chirp[k];
            acc+=complex_ld(x.re,x.im)*std::conj(complex_ld(h.re,h.im))/energy;
        }
        range[std::size_t(p)*g.n_range+n]=acc;
    }
    std::vector<complex_ld> image(pixels(g));
    for(unsigned iy=0;iy<g.ny;++iy) for(unsigned ix=0;ix<g.nx;++ix) {
        complex_ld acc=0;
        for(unsigned p=0;p<g.n_pulses;++p) {
            const long double dx=s.trajectory[p].x-(g.x0+ix*(long double)g.dx);
            const long double dy=s.trajectory[p].y-(g.y0+iy*(long double)g.dy);
            const long double dz=s.trajectory[p].z-g.z_img;
            const long double r=std::sqrt(dx*dx+dy*dy+dz*dz),u=(r-g.r0)/g.dr;
            const long long k=static_cast<long long>(std::floor(u));
            if (k<0 || k+1>=g.n_range) continue;
            const auto left=range[std::size_t(p)*g.n_range+k],right=range[std::size_t(p)*g.n_range+k+1];
            acc+=(left+(u-k)*(right-left))*std::polar(1.L,4*pi*r/g.wavelength);
        }
        image[std::size_t(iy)*g.nx+ix]=acc/(long double)g.n_pulses;
    }
    return image;
}
struct quality { double relative_l2=0,phase_p99_rad=0,peak_magnitude_db=0;std::size_t peak_index=0,reference_peak_index=0,phase_samples=0; };
inline quality compare(const std::vector<cf>& image,const std::vector<complex_ld>& ref) {
    if (image.size()!=ref.size() || image.empty()) throw std::invalid_argument("comparison dimensions");
    long double err=0,signal=0,peak=0,outpeak=0;quality q;std::vector<double> phases;
    for(std::size_t i=0;i<ref.size();++i) {
        if (!finite(image[i])) throw std::runtime_error("nonfinite image in validation");
        auto z=complex_ld(image[i].re,image[i].im);err+=std::norm(z-ref[i]);signal+=std::norm(ref[i]);
        if(std::abs(ref[i])>peak){peak=std::abs(ref[i]);q.reference_peak_index=i;}
        if(std::abs(z)>outpeak){outpeak=std::abs(z);q.peak_index=i;}
    }
    if (!(signal>0)) throw std::invalid_argument("zero reference energy");
    for(std::size_t i=0;i<ref.size();++i) if(std::abs(ref[i])>=.1L*peak)
        phases.push_back(double(std::abs(std::arg(complex_ld(image[i].re,image[i].im)*std::conj(ref[i])))));
    std::sort(phases.begin(),phases.end());q.phase_samples=phases.size();
    q.phase_p99_rad=phases[std::min(phases.size()-1,std::size_t(std::ceil(.99*phases.size())-1))];
    q.relative_l2=double(std::sqrt(err/signal));q.peak_magnitude_db=double(20*std::log10(outpeak/peak));return q;
}
} // namespace tcsar::execution
