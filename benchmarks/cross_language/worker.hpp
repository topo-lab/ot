#pragma once
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <functional>
#include <cmath>
using J=nlohmann::json;
using V=std::vector<double>;
template<class T> std::vector<T> readbin(const J& s,const std::string& key){
 if(!s.contains(key)) return {};
 std::ifstream f(s.at(key).get<std::string>(),std::ios::binary|std::ios::ate);
 if(!f) throw std::runtime_error("missing input "+key);
 auto n=f.tellg(); std::vector<T> v(size_t(n)/sizeof(T)); f.seekg(0);f.read((char*)v.data(),n);return v;
}
J encode(const V& v){ J a=J::array();for(double x:v) if(std::isfinite(x)) a.push_back(x);else a.push_back("inf");return a; }
int serve(const std::function<V()>& call){
 std::string line; while(std::getline(std::cin,line)){
  size_t k=std::stoull(line); V out;auto t=std::chrono::steady_clock::now();
  for(size_t i=0;i<k;++i) out=call();
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/k;
  std::cout<<J{{"ms",ms},{"output",encode(out)}}.dump()<<std::endl;
 } return 0;
}
