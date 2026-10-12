import fs from 'node:fs';import readline from 'node:readline';import {pathToFileURL} from 'node:url';
const s=JSON.parse(fs.readFileSync(process.argv[2])),base=process.argv[3],name=process.argv[4];
const read=k=>{const b=fs.readFileSync(s[k]);return new Float64Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));};
const x=read('x'),n=s.n;let call,keep;
if(name==='topojs'){
 const api=await import(pathToFileURL(base+'/@manohar_maharshi/topojs/dist/src/index.js'));
 call=()=>api.computePersistentHomology(x,3,s.threshold,1);keep=r=>r.pairs.filter(p=>p.death<0||p.death>p.birth).flatMap(p=>[p.dim,p.birth,p.death<0?'inf':p.death]);
}else{
 const api=await import(pathToFileURL(base+'/ruvector-math-wasm/ruvector_math_wasm.js'));api.initSync({module:fs.readFileSync(base+'/ruvector-math-wasm/ruvector_math_wasm_bg.wasm')});
 const solver=new api.WasmSinkhorn(.05,100000),a=new Float64Array(n).fill(1/n);
 call=()=>{const r=solver.solveTransport(x,a,a,n,n);const out={cost:r.cost,p:r.plan};r.free();return out;};
 keep=r=>{let err=0;for(let i=0;i<n;i++){let row=0,col=0;for(let j=0;j<n;j++){row+=r.p[i*n+j];col+=r.p[j*n+i];}err+=Math.abs(row-1/n)+Math.abs(col-1/n);}return [r.cost,err];};
}
for await(const line of readline.createInterface({input:process.stdin})){const k=+line;let r;const t=performance.now();for(let i=0;i<k;i++)r=call();const ms=(performance.now()-t)/k;console.log(JSON.stringify({ms,output:keep(r)}));}
