// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "contract.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>

namespace tcsar::execution {
namespace fs=std::filesystem;
inline void binary_contract() {
    const std::uint16_t one=1;
    if (*reinterpret_cast<const unsigned char*>(&one)!=1 || sizeof(float)!=4 || sizeof(double)!=8 ||
        !std::numeric_limits<float>::is_iec559 || !std::numeric_limits<double>::is_iec559 || sizeof(cf)!=8 || sizeof(position)!=24)
        throw std::runtime_error("V1 files require little-endian IEEE float32/float64");
}
inline void write_binary(const fs::path& p,const void* data,std::size_t bytes) {
    std::ofstream f(p,std::ios::binary);f.write(static_cast<const char*>(data),std::streamsize(bytes));
    if(!f) throw std::runtime_error("cannot write "+p.string());
}
inline void read_exact(std::ifstream& f,void* data,std::size_t bytes) {
    if (!f.read(static_cast<char*>(data),std::streamsize(bytes))) throw std::runtime_error("truncated binary input");
}
inline acquisition load_spec(const fs::path& dir) {
    binary_contract();std::ifstream f(dir/"acquisition.txt");std::string magic;unsigned taps=0;acquisition a;auto& g=a.grid;
    f>>magic>>g.n_pulses>>g.n_range>>taps>>g.r0>>g.dr>>g.wavelength>>g.nx>>g.ny>>g.x0>>g.y0>>g.dx>>g.dy>>g.z_img;
    if(!f||magic!="TCSAR_RAW_V1"||!taps||taps>1024)throw std::runtime_error("invalid acquisition.txt or unsupported chirp length");
    std::string extra;if(f>>extra)throw std::runtime_error("unexpected acquisition metadata fields");
    if(fs::file_size(dir/"chirp.c64")!=std::size_t(taps)*sizeof(cf))throw std::runtime_error("chirp length differs from metadata");
    a.chirp.resize(taps);std::ifstream c(dir/"chirp.c64",std::ios::binary);read_exact(c,a.chirp.data(),taps*sizeof(cf));a.validate();return a;
}
inline void save_spec(const fs::path& dir,const acquisition& a) {
    a.validate();binary_contract();const auto& g=a.grid;
    std::ofstream f(dir/"acquisition.txt");f<<std::setprecision(17)<<"TCSAR_RAW_V1\n"<<g.n_pulses<<' '<<g.n_range<<' '<<a.chirp.size()<<'\n'
      <<g.r0<<' '<<g.dr<<' '<<g.wavelength<<'\n'<<g.nx<<' '<<g.ny<<'\n'<<g.x0<<' '<<g.y0<<' '<<g.dx<<' '<<g.dy<<' '<<g.z_img<<'\n';
    if(!f)throw std::runtime_error("cannot write acquisition metadata");
    write_binary(dir/"chirp.c64",a.chirp.data(),a.chirp.size()*sizeof(cf));
}
struct file_source : pulse_source {
    acquisition spec;std::ifstream echoes,positions;
    explicit file_source(const fs::path& dir):spec(load_spec(dir)),echoes(dir/"echoes.c64",std::ios::binary),positions(dir/"positions.f64",std::ios::binary) {
        const auto& g=spec.grid;
        if(fs::file_size(dir/"echoes.c64")!=checked_product(checked_product(g.n_pulses,g.n_range),sizeof(cf)) ||
           fs::file_size(dir/"positions.f64")!=checked_product(g.n_pulses,sizeof(position)))
            throw std::runtime_error("binary input size differs from acquisition metadata");
    }
    void read(unsigned first,unsigned count,cf* raw,position* platform) override {
        if(std::size_t(first)+count>spec.grid.n_pulses)throw std::out_of_range("pulse read outside acquisition");
        echoes.seekg(std::streamoff(std::size_t(first)*spec.grid.n_range*sizeof(cf)));positions.seekg(std::streamoff(std::size_t(first)*sizeof(position)));
        read_exact(echoes,raw,std::size_t(count)*spec.grid.n_range*sizeof(cf));read_exact(positions,platform,std::size_t(count)*sizeof(position));
    }
};
} // namespace tcsar::execution
