#include <tceig/tceig.h>
#include "counterexample.h"
#include <complex>
#include <vector>
#include <cstdio>
#include <cmath>
int main(){
 using E=tceig::Block<tceig::Size<16>,tceig::Vectors<1>,tceig::Certify<true>>;
 using z=std::complex<long double>;
 for(long double alpha:{0.5L,0.0005L}){
  std::vector<tceig::cf>A(256),v(16);std::vector<unsigned char>lds(E::lds_bytes);
  for(unsigned i=0;i<16;++i)for(unsigned j=0;j<16;++j){
   z ui(tceig_test::kCounterU[i][0],tceig_test::kCounterU[i][1]),uj(tceig_test::kCounterU[j][0],tceig_test::kCounterU[j][1]);
   z a=z(i==j?1-alpha/16:0)+alpha*ui*std::conj(uj);
   A[i*16+j]={float(a.real()),float(a.imag())};
  }
  E::load_matrix(lds.data(),A.data(),16);E::solve(lds.data());E::store_vectors(lds.data(),v.data());
  auto s=E::status(lds.data(),0);auto lam=E::eigenvalue(lds.data(),0,0);
  z ov=0;long double residual=0;
  for(unsigned i=0;i<16;++i){z ui(tceig_test::kCounterU[i][0],tceig_test::kCounterU[i][1]);ov+=std::conj(ui)*z(v[i].re,v[i].im);z rr=0;for(unsigned j=0;j<16;++j)rr+=z(A[i*16+j].re,A[i*16+j].im)*z(v[j].re,v[j].im);rr-=static_cast<long double>(lam)*z(v[i].re,v[i].im);residual+=std::norm(rr);}
  printf("alpha=%.8g expected_largest=%.10g returned=%.10g converged=%d certified=%d restarts=%u iters=%u leading_overlap=%.3g residual=%.3g\n",double(alpha),double(1-alpha/16+alpha),double(lam),int(s.converged),int(s.certified),s.restarts,s.iterations,double(std::abs(ov)),double(std::sqrt(residual)));
 }
}
