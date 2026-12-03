// SPDX-License-Identifier: Apache-2.0
#include <tcsar/execution/host.h>
#include <tcsar/execution/io.h>
#include <tcsar/execution/reference.h>
#include <iostream>
#include <map>
#include <sys/resource.h>

using namespace tcsar::execution;
static std::size_t natural(const std::string& s) {
    if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("expected unsigned decimal integer");
    std::size_t n=0;auto v=std::stoull(s,&n);if(n!=s.size()||v>std::numeric_limits<std::size_t>::max())throw std::invalid_argument("integer out of range");return std::size_t(v);
}
static unsigned uint_arg(const std::string& s) {
    auto v=natural(s);if(v>std::numeric_limits<unsigned>::max())throw std::invalid_argument("dimension out of range");return unsigned(v);
}
int main(int argc,char** argv) {
    try {
        std::map<std::string,std::string> args;bool reference=false;
        for(int i=1;i<argc;++i) {
            std::string k=argv[i];
            if(k=="--reference"){reference=true;continue;}
            if(k!="--generate"&&k!="--input"&&k!="--output"&&k!="--batch"&&k!="--fft"&&k!="--budget")throw std::invalid_argument("unknown argument: "+k);
            if(i+1==argc||args.count(k))throw std::invalid_argument("missing/duplicate argument: "+k);
            args[k]=argv[++i];
        }
        if(args.count("--generate")) {
            if(args.size()!=1||reference)throw std::invalid_argument("--generate accepts only a new directory");
            const fs::path dir=args.at("--generate");if(fs::exists(dir))throw std::runtime_error("refusing to overwrite fixture directory");
            auto f=make_fixture();fs::create_directories(dir);save_spec(dir,f.spec);
            write_binary(dir/"echoes.c64",f.source.raw.data(),f.source.raw.size()*sizeof(cf));
            write_binary(dir/"positions.f64",f.source.trajectory.data(),f.source.trajectory.size()*sizeof(position));
            std::ofstream truth(dir/"truth.json");truth<<std::setprecision(17)<<"{\"generator\":\"continuous_fractional_delay_lfm_v1\",\"noise\":false,\"targets\":[";
            bool first=true;for(auto t:f.targets){if(!first)truth<<',';first=false;truth<<"{\"xyz_m\":["<<t.x<<','<<t.y<<','<<t.z<<"],\"reflectivity\":["<<t.reflectivity.re<<','<<t.reflectivity.im<<"]}";}truth<<"]}\n";
            if(!truth)throw std::runtime_error("cannot write fixture truth");
            std::cout<<"Generated raw chirped echoes in "<<dir<<'\n';return 0;
        }
        if(!args.count("--input")||!args.count("--output"))throw std::invalid_argument("usage: sar_execution_host --generate DIR | --input DIR --output NEW_DIR [--batch N] [--fft 256|1024] [--budget BYTES] [--reference]");
        const fs::path in=args.at("--input"),outdir=args.at("--output");
        if(fs::exists(outdir))throw std::runtime_error("refusing to overwrite output directory");
        const auto start=clock::now();file_source source(in);
        const unsigned batch=args.count("--batch")?uint_arg(args.at("--batch")):8;
        const unsigned fft=args.count("--fft")?uint_arg(args.at("--fft")):256;
        const auto budget=args.count("--budget")?natural(args.at("--budget")):std::numeric_limits<std::size_t>::max();
        const auto r=run_host(source.spec,source,batch,fft,budget);
        fs::create_directories(outdir);write_binary(outdir/"image.c64",r.image.data(),r.image.size()*sizeof(cf));
        const double e2e=seconds(start);rusage usage{};getrusage(RUSAGE_SELF,&usage);
        std::size_t rss=std::size_t(usage.ru_maxrss);
#if !defined(__APPLE__)
        rss*=1024;
#endif
        quality q;
        if(reference) {
            // This deliberately materializes input for the independent oracle,
            // after execution timing/RSS. Never count it as bounded execution.
            memory_source all;all.samples=source.spec.grid.n_range;all.trajectory.resize(source.spec.grid.n_pulses);
            all.raw.resize(std::size_t(all.samples)*all.trajectory.size());source.read(0,unsigned(all.trajectory.size()),all.raw.data(),all.trajectory.data());
            q=compare(r.image,reference_image(source.spec,all));
        }
        const auto& p=r.schedule;const auto& g=source.spec.grid;
        std::ofstream m(outdir/"metrics.json");m<<std::setprecision(12)
          <<"{\n  \"schema\":1,\n  \"backend\":\"host_emulation\",\n  \"hardware_performance_claim\":false,\n"
          <<"  \"shape\":["<<g.ny<<','<<g.nx<<"],\n  \"pulses\":"<<g.n_pulses<<",\n  \"range_samples\":"<<g.n_range<<",\n"
          <<"  \"pulse_batch\":"<<p.pulse_batch<<",\n  \"batches\":"<<p.batches<<",\n  \"fft_size\":"<<p.fft_size<<",\n"
          <<"  \"managed_buffer_bytes\":"<<p.managed_buffer_bytes<<",\n  \"raw_batch_bytes\":"<<p.raw_batch_bytes
          <<",\n  \"compressed_batch_bytes\":"<<p.compressed_batch_bytes<<",\n  \"trajectory_batch_bytes\":"<<p.trajectory_batch_bytes
          <<",\n  \"image_bytes\":"<<p.image_bytes<<",\n  \"partial_image_bytes\":"<<p.partial_image_bytes<<",\n  \"filter_bytes\":"<<p.filter_bytes
          <<",\n  \"full_compressed_history_bytes\":"<<p.full_compressed_history_bytes<<",\n  \"input_payload_bytes\":"<<r.input_bytes+source.spec.chirp.size()*sizeof(cf)
          <<",\n  \"compressed_rows_written_bytes_logical\":"<<p.full_compressed_history_bytes<<",\n  \"measured_dram_bytes\":null,\n"
          <<"  \"peak_process_rss_before_reference_bytes\":"<<rss<<",\n  \"input_seconds\":"<<r.time.input_seconds
          <<",\n  \"range_seconds\":"<<r.time.range_seconds<<",\n  \"focus_seconds\":"<<r.time.focus_seconds
          <<",\n  \"accumulate_seconds\":"<<r.time.accumulate_seconds<<",\n  \"execution_seconds\":"<<r.time.wall_seconds<<",\n  \"file_to_image_seconds\":"<<e2e<<",\n"
          <<"  \"grid\":{\"x0_m\":"<<g.x0<<",\"y0_m\":"<<g.y0<<",\"z_m\":"<<g.z_img<<",\"dx_m\":"<<g.dx<<",\"dy_m\":"<<g.dy<<"},\n"
          <<"  \"output\":{\"file\":\"image.c64\",\"dtype\":\"little_endian_complex64\",\"layout\":\"y_x\",\"units\":\"arbitrary_complex_reflectivity\",\"normalization\":\"chirp_energy_and_pulse_count\",\"radiometrically_calibrated\":false},\n"
          <<"  \"reference\":";
        if(reference)m<<"{\"relative_l2\":"<<q.relative_l2<<",\"phase_p99_rad\":"<<q.phase_p99_rad<<",\"phase_samples\":"<<q.phase_samples<<",\"peak_magnitude_db\":"<<q.peak_magnitude_db<<",\"peak_index\":"<<q.peak_index<<",\"reference_peak_index\":"<<q.reference_peak_index<<"}";
        else m<<"null";
        m<<"\n}\n";if(!m)throw std::runtime_error("cannot write result metadata");
        if(reference&&(q.relative_l2>1e-4||q.phase_p99_rad>1e-3||std::abs(q.peak_magnitude_db)>.01||q.peak_index!=q.reference_peak_index))
            throw std::runtime_error("independent reference contract failed; metrics retained, run invalid");
        std::cout<<"Focused "<<g.n_pulses<<" pulses into "<<g.nx<<'x'<<g.ny<<" complex pixels; batch "<<p.pulse_batch<<"; managed buffers "<<p.managed_buffer_bytes<<" bytes\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"sar_execution_host: "<<e.what()<<'\n';return 2;}
}
