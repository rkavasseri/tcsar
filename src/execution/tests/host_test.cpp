// SPDX-License-Identifier: Apache-2.0
#include <tcsar/execution/host.h>
#include <tcsar/execution/reference.h>
#include <tcsar/execution/io.h>
#include <iostream>
#include <functional>

using namespace tcsar::execution;
static unsigned checks=0;
static void require(bool ok,const char* why){++checks;if(!ok)throw std::runtime_error(why);}
static void rejects(const std::function<void()>& f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"invalid input accepted");}
int main(){
    try {
        // Non-square and partial 16x16 tiles; final pulse batch is incomplete.
        for(bool multiple:{false,true}) {
            auto f=make_fixture(33,29,23,multiple);const auto reference=reference_image(f.spec,f.source);
            for(unsigned fft:{256u,1024u}) for(unsigned batch:{1u,7u,16u,33u,99u}) {
                auto r=run_host(f.spec,f.source,batch,fft);auto q=compare(r.image,reference);
                std::cout<<"raw_to_complex multiple="<<multiple<<" fft="<<fft<<" batch="<<batch<<" l2="<<q.relative_l2<<" phase99="<<q.phase_p99_rad<<'\n';
                require(q.relative_l2<1e-4,"complex relative error");require(q.phase_p99_rad<1e-3,"phase error");
                require(std::abs(q.peak_magnitude_db)<.01,"peak amplitude");require(q.peak_index==q.reference_peak_index,"peak location");
                require(r.input_bytes==f.source.raw.size()*sizeof(cf)+f.source.trajectory.size()*sizeof(position),"pulse source read count");
                if(!multiple)require(q.peak_index==std::size_t(f.spec.grid.ny/2)*f.spec.grid.nx+f.spec.grid.nx/2,"known point not focused on its pixel");
            }
        }
        auto f=make_fixture(17,19,17,true);
        auto small=make_plan(f.spec,3,256),full=make_plan(f.spec,17,256);
        require(small.managed_buffer_bytes<full.managed_buffer_bytes,"bounded plan did not reduce managed allocation");
        rejects([&]{make_plan(f.spec,3,256,small.managed_buffer_bytes-1);});
        require(make_plan(f.spec,3,256,small.managed_buffer_bytes).pulse_batch==3,"exact budget rejected");
        rejects([&]{make_plan(f.spec,0,256);});rejects([&]{make_plan(f.spec,3,257);});
        auto bad=f.spec;bad.grid.dr=0;rejects([&]{make_plan(bad,3,256);});
        bad=f.spec;bad.grid.dx=1000;rejects([&]{make_plan(bad,3,256);});
        bad=f.spec;bad.chirp.assign(65,cf{0,0});rejects([&]{make_plan(bad,3,256);});
        bad=f.spec;bad.grid.r0+=1000;rejects([&]{run_host(bad,f.source);});
        rejects([&]{checked_product(std::numeric_limits<std::size_t>::max(),2);});
        auto raw=f.source.raw[0];f.source.raw[0].re=std::numeric_limits<float>::quiet_NaN();rejects([&]{run_host(f.spec,f.source);});f.source.raw[0]=raw;
        auto pos=f.source.trajectory[0];f.source.trajectory[0].z=0;rejects([&]{run_host(f.spec,f.source);});f.source.trajectory[0]=pos;
        const auto dir=fs::temp_directory_path()/("tcsar-execution-test-"+std::to_string(clock::now().time_since_epoch().count()));fs::create_directory(dir);
        try {
            save_spec(dir,f.spec);write_binary(dir/"echoes.c64",f.source.raw.data(),f.source.raw.size()*sizeof(cf));
            write_binary(dir/"positions.f64",f.source.trajectory.data(),f.source.trajectory.size()*sizeof(position));
            file_source file(dir);auto r=run_host(file.spec,file,3,256);
            require(compare(r.image,reference_image(f.spec,f.source)).relative_l2<1e-4,"file round trip");
            fs::resize_file(dir/"echoes.c64",16);rejects([&]{file_source truncated(dir);});
        }catch(...){fs::remove_all(dir);throw;}fs::remove_all(dir);
        std::cout<<checks<<" execution checks passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
