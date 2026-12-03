// SPDX-License-Identifier: Apache-2.0
// Deterministic raw chirped echoes, not pre-focused or range-compressed data.
#pragma once
#include "contract.h"
#include <complex>

namespace tcsar::execution {
constexpr long double pi=3.141592653589793238462643383279502884L;
using complex_ld=std::complex<long double>;
struct target { double x,y,z; cf reflectivity; };
struct memory_source : pulse_source {
    unsigned samples=0;
    std::vector<cf> raw;
    std::vector<position> trajectory;
    void read(unsigned first,unsigned count,cf* dst,position* pos) override {
        if (std::size_t(first)+count>trajectory.size()) throw std::out_of_range("pulse source exhausted");
        std::copy_n(raw.data()+std::size_t(first)*samples,std::size_t(count)*samples,dst);
        std::copy_n(trajectory.data()+first,count,pos);
    }
};
struct fixture { acquisition spec; memory_source source; std::vector<target> targets; };

// Four samples per nominal bandwidth-limited range cell. Causal, symmetric
// finite LFM envelope. Fractional delays are evaluated analytically before
// rounding raw measurements to complex64.
inline complex_ld envelope(long double u,unsigned taps) {
    if (u<0 || u>taps-1) return {};
    const long double v=u-.5L*(taps-1);
    return std::polar(1.L,pi*(.25L/(taps-1))*v*v);
}
inline fixture make_fixture(unsigned pulses=65,unsigned nx=32,unsigned ny=32,bool multiple=true) {
    if (pulses<2 || !nx || !ny) throw std::invalid_argument("fixture needs >=2 pulses and a nonempty image");
    fixture f; auto& g=f.spec.grid;
    g.n_pulses=pulses;g.nx=nx;g.ny=ny;g.dx=.5;g.dy=.5;
    g.x0=4600.-double(nx/2)*g.dx;g.y0=-double(ny/2)*g.dy;g.z_img=0;
    g.wavelength=.24;g.dr=.125;
    f.targets.push_back({4600.,0.,0.,{1.f,0.f}});
    if (multiple) {
        f.targets.push_back({g.x0+0.23*(nx-1)*g.dx,g.y0+0.31*(ny-1)*g.dy,0.,{.12f,.16f}});
        f.targets.push_back({g.x0+0.73*(nx-1)*g.dx,g.y0+0.79*(ny-1)*g.dy,0.,{-.04f,.03f}});
    }
    double rmin=std::numeric_limits<double>::max(),rmax=0;
    for (unsigned p=0;p<pulses;++p) {
        position q{0.,-512.+1024.*p/(pulses-1),2000.};f.source.trajectory.push_back(q);
        const double xx=std::clamp(q.x,g.x0,g.x0+(nx-1)*g.dx);
        const double yy=std::clamp(q.y,g.y0,g.y0+(ny-1)*g.dy);
        rmin=std::min(rmin,std::sqrt((xx-q.x)*(xx-q.x)+(yy-q.y)*(yy-q.y)+q.z*q.z));
        for (unsigned x:{0u,nx-1}) for(unsigned y:{0u,ny-1}) {
            double dx=g.x0+x*g.dx-q.x,dy=g.y0+y*g.dy-q.y;
            rmax=std::max(rmax,std::sqrt(dx*dx+dy*dy+q.z*q.z));
        }
    }
    constexpr unsigned taps=65;
    g.r0=rmin-16*g.dr;g.n_range=unsigned(std::ceil((rmax-g.r0)/g.dr))+taps+17;
    for (unsigned k=0;k<taps;++k) { auto z=envelope(k,taps);f.spec.chirp.push_back({float(z.real()),float(z.imag())}); }
    f.source.samples=g.n_range;f.source.raw.assign(std::size_t(pulses)*g.n_range,cf{0,0});
    for (unsigned p=0;p<pulses;++p) for (auto t:f.targets) {
        auto q=f.source.trajectory[p];
        const long double dx=q.x-t.x,dy=q.y-t.y,dz=q.z-t.z;
        const long double r=std::sqrt(dx*dx+dy*dy+dz*dz),delay=(r-g.r0)/g.dr;
        const auto carrier=complex_ld(t.reflectivity.re,t.reflectivity.im)*std::polar(1.L,-4*pi*r/g.wavelength);
        for (unsigned k=0;k<g.n_range;++k) {
            const auto z=carrier*envelope(k-delay,taps);
            auto& v=f.source.raw[std::size_t(p)*g.n_range+k];v.re+=float(z.real());v.im+=float(z.imag());
        }
    }
    f.spec.validate();return f;
}
} // namespace tcsar::execution
