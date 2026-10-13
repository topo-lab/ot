using JSON3, LinearAlgebra, Ripserer, PersistenceDiagrams, OptimalTransport
BLAS.set_num_threads(1)
s=JSON3.read(read(ARGS[1],String));f=String(s.fn);n=Int(s.n)
rd(k)=hasproperty(s,k) ? reinterpret(Float64,read(String(getproperty(s,k)))) |> collect : Float64[]
x=rd(:x);y=rd(:y)
if f=="rips"
 pts=[Tuple(x[i:i+2]) for i in 1:3:length(x)]
 call=()->ripserer(pts;dim_max=1,threshold=Float64(s.threshold))
 keep=r->[v for (d,diag) in enumerate(r) for p in diag for v in (d-1,birth(p),death(p))]
elseif f=="bottleneck" || f=="wasserstein"
 A=PersistenceDiagram([(x[i],x[i+1]) for i in 1:2:length(x)]);B=PersistenceDiagram([(y[i],y[i+1]) for i in 1:2:length(y)])
 metric=f=="bottleneck" ? Bottleneck() : Wasserstein(2,Inf)
 call=()->metric(A,B);keep=r->[r]
elseif f=="sinkhorn"
 C=permutedims(reshape(x,n,n));a=fill(1.0/n,n)
 call=()->sinkhorn(a,a,C,0.05;atol=1e-9,rtol=0,maxiter=100000)
 keep=r->[sum(r.*C),max(sum(abs.(vec(sum(r;dims=1)).-a)),sum(abs.(vec(sum(r;dims=2)).-a)))]
else
 error("unsupported")
end
# Compile on tiny inputs of identical types, before signalling readiness.
if f=="rips"
 ripserer(pts[1:min(10,length(pts))];dim_max=1,threshold=Float64(s.threshold))
elseif f=="bottleneck" || f=="wasserstein"
 tiny=PersistenceDiagram([(0.0,1.0),(0.1,0.9)]);metric(tiny,tiny)
elseif f=="sinkhorn"
 sinkhorn([.5,.5],[.5,.5],[0. 1.;1. 0.],.05;atol=1e-9,rtol=0,maxiter=100000)
end
println("{\"ready\":true}");flush(stdout)
for line in eachline(stdin)
 k=parse(Int,line);r=nothing;t=time_ns()
 for i in 1:k;r=call();end
 ms=(time_ns()-t)/1e6/k
 out=[isfinite(v) ? v : "inf" for v in keep(r)]
 println(JSON3.write((ms=ms,output=out)));flush(stdout)
end
