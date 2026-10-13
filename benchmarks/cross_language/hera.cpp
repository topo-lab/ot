#include "worker.hpp"
#include <hera/bottleneck.h>
#include <hera/wasserstein.h>
int main(int argc,char**argv){J s;std::ifstream(argv[1])>>s;auto x=readbin<double>(s,"x"),y=readbin<double>(s,"y");std::vector<std::pair<double,double>> a,b;for(size_t i=0;i<x.size()/2;++i)a.emplace_back(x[2*i],x[2*i+1]);for(size_t i=0;i<y.size()/2;++i)b.emplace_back(y[2*i],y[2*i+1]);std::string fn=s["fn"];
 return serve([&]()->V{auto aa=a,bb=b;if(fn=="bottleneck")return {hera::bottleneckDistExact(aa,bb)};hera::AuctionParams<double> p;p.wasserstein_power=2.;p.internal_p=hera::get_infinity<double>();p.delta=1e-6;return {hera::wasserstein_dist(aa,bb,p)};});}
