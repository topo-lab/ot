#include "worker.hpp"
#include <lemon/list_graph.h>
#include <lemon/network_simplex.h>
int main(int argc,char**argv){J s;std::ifstream(argv[1])>>s;auto c=readbin<double>(s,"x");int n=s["n"];
return serve([&]()->V{lemon::ListDigraph g;std::vector<lemon::ListDigraph::Node> a,b;for(int i=0;i<n;++i){a.push_back(g.addNode());b.push_back(g.addNode());}lemon::ListDigraph::ArcMap<double> costs(g);lemon::ListDigraph::NodeMap<double> supply(g);for(int i=0;i<n;++i){supply[a[i]]=1./n;supply[b[i]]=-1./n;for(int j=0;j<n;++j)costs[g.addArc(a[i],b[j])]=c[i*n+j];}lemon::NetworkSimplex<lemon::ListDigraph,double,double> ns(g);auto r=ns.costMap(costs).supplyMap(supply).run();if(r!=decltype(ns)::OPTIMAL)throw std::runtime_error("LEMON did not converge");return {ns.totalCost<double>()};});}
