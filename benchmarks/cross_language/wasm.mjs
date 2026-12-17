import fs from 'node:fs';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';
const s=JSON.parse(fs.readFileSync(process.argv[2]));
const api=await import(pathToFileURL(process.argv[3]).href);await api.load(fs.readFileSync(process.argv[4]));
const read=(key,Type=Float64Array)=>{if(!s[key])return null;const b=fs.readFileSync(s[key]);return new Type(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));};
const x=read('x'),y=read('y'),n=s.n,fn=s.fn,points={coords:x,d:3},a=new Float64Array(n).fill(1/n);
const c={vertices:read('vertices',Int32Array),offsets:read('offsets',Uint32Array),filtrations:read('filtrations'),scale:'value'};
let call;
if(fn==='zigzag'){const ops=[];for(let i=0;i<x.length;){const [type,cell,dim,value,k]=x.subarray(i,i+5);i+=5;const boundary=Array.from(x.subarray(i,i+k));i+=k;ops.push(type===0?{type:'insert',cell,dim,boundary}:{type:'remove',cell});}call=()=>({pairs:api.zigzagPersistence(ops).indexPairs});}

if(fn==='rips')call=()=>api.ripsPersistence(points,{maxDim:1,maxEdgeLength:s.threshold,coeff:2});
if(fn==='ripsComplex')call=()=>api.ripsComplex(points,{maxSimplexDim:3,maxEdgeLength:s.threshold});
if(fn==='witnessComplex')call=()=>api.witnessComplex(points,{landmarks:s.landmarks,maxSquaredRelaxation:s.relaxation,maxSimplexDim:3});
if(fn==='dcechComplex')call=()=>api.delaunayCechComplex(points,{maxRadius:s.radius,maxSimplexDim:3});
if(fn==='alphaComplex')call=()=>api.alphaComplex(points);
if(fn==='alpha')call=()=>api.alphaPersistence(points);
if(fn==='persistence')call=()=>api.persistence(c,{coeff:2});
if(fn.startsWith('cubical'))call=()=>api.cubicalPersistence({values:x,shape:Array(fn==='cubical3'?3:2).fill(n)},{construction:fn==='cubicalV'?'V':'T',coeff:2});
if(fn==='bottleneck')call=()=>api.diagramBottleneck(x,y);
if(fn==='wasserstein')call=()=>api.diagramWasserstein(x,y,{order:2,internalP:Infinity});
if(fn==='emd')call=()=>api.emd(a,a,x);
if(fn==='sinkhorn')call=()=>{const r=api.sinkhorn(a,a,x,{reg:.05,tol:1e-9,maxIter:100000});r.plan=api.sinkhornPlan(a,a,x,r.f,r.g,.05);return r;};
if(fn==='wasserstein1d')call=()=>api.wasserstein1d(x,y,{a:readA,b:readB,p:1});
const readA=read('a'),readB=read('b');
function output(r){
 if(fn.endsWith('Complex')){let z=[];for(let i=0;i<r.filtrations.length;i++){let v=Array.from(r.vertices.subarray(r.offsets[i],r.offsets[i+1]));z.push(v.length,r.filtrations[i],...v);}return z;}
 if(r.pairs){let z=[];r.pairs.forEach((p,d)=>{for(let i=0;i<p.length;i+=2)z.push(d,p[i],p[i+1]);});return z;}
 if(fn==='sinkhorn')return [r.transportCost,r.marginalError];
 return [typeof r==='number'?r:r.distance??r.cost];
}
for await(const line of readline.createInterface({input:process.stdin})){const k=+line;let r;const t=performance.now();for(let i=0;i<k;i++)r=call();const ms=(performance.now()-t)/k;console.log(JSON.stringify({ms,output:output(r).map(x=>Number.isFinite(x)?x:'inf')}));}
