#include "worker.hpp"
#include <EMD.h>
int main(int argc,char**argv){J s;std::ifstream(argv[1])>>s;auto c=readbin<double>(s,"x");int n=s["n"];V a(n,1./n);
return serve([&]()->V{V g(n*n),u(n),v(n);double cost;int status=EMD_wrap(n,n,a.data(),a.data(),c.data(),g.data(),u.data(),v.data(),&cost,10000000,nullptr,nullptr);if(status!=OPTIMAL)throw std::runtime_error("POT did not converge");return {cost};});}
