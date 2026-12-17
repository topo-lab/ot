// Patch only the checked wasm-bindgen shape. Inputs remain owned by the
// generated Rust shim. Before calling it, failed copies are freed here.
import { readFileSync, writeFileSync, appendFileSync } from 'node:fs';
const [file, wasmFile, maximum] = process.argv.slice(2);
let src=readFileSync(file,'utf8');
const types = {F64:'Float64Array',F32:'Float32Array',I32:'Int32Array',U32:'Uint32Array',U8:'Uint8Array'};
src=src.replace(/getArray(F64|F32|I32|U32|U8)FromWasm0\((ret\[0\], ret\[1\])\)\.slice\(\)/g,(_,t,args)=>`new ${types[t]}(getArray${t}FromWasm0(${args}))`);
// Each export's public function name (the one an error names).
const names={
 pairwise_cost:'pairwiseCost',sinkhorn_solve:'sinkhorn',sliced_wasserstein_solve:'slicedWasserstein',
 emd_reserve:'emd',emd_run:'emd',emd_error:'emd',emd_verify:'emdVerify',wasserstein_1d_solve:'wasserstein1d',
 sinkhorn_plan:'sinkhornPlan',sinkhorn_plan_packed:'sinkhornPlan',sinkhorn_divergence_detailed:'sinkhornDivergence',
 directions_first:'randomDirections',directions_next:'randomDirections',directions_error:'randomDirections',
 unbalanced_solve:'sinkhornUnbalanced',barycenter_detailed:'barycenter',gromov_detailed:'entropicGromovWasserstein',
 persistence_wasserstein:'diagramWasserstein',persistence_bottleneck:'diagramBottleneck',matmul_f32:'GpuMatmul'
};
const blocks=[];
// Exported functions.
const re=/^(export function (\w+)\(([^\n]*)\)|    (?:(?:static |get )?)(\w+)\(([^\n]*)\)) \{/gm;
for(const m of src.matchAll(re)) {
 const start=m.index, brace=start+m[0].length-1;
 let at=brace+1, depth=1;
 while(depth && at<src.length) { depth+=(src[at]==='{')-(src[at]==='}');at++; }
 if(depth) throw new Error('unbalanced glue function');
 const body=src.slice(brace+1,at-1), name=m[2]??m[4], args=(m[3]??m[5]).split(',').map(s=>s.trim()).filter(Boolean);
 if (!body.includes('wasm.') || name.startsWith('__')) continue;
 const arrays=[...body.matchAll(/passArray\w+ToWasm0\((\w+), wasm\.__wbindgen_malloc\)/g)].map(m=>m[1]);
 let input=name === 'emd_reserve' ? 'elements: len' : name === 'emd_run' ? 'n, m, elements:len' : name==='directions_first' ? 'dimension:d, rows' : name==='directions_next' ? 'rows' : arrays.map(n=>`${JSON.stringify(n)}: ${n}.length`).join(',');
 if (arrays.includes('x') && arrays.includes('y') && args.includes('d')) input = 'n: x.length/d, m: y.length/d, dimension: d';
 if (name === 'wasserstein_1d_solve') input = 'n: x.length, m: y.length';
 if (arrays.includes('a') && arrays.includes('b')) input = 'n:a.length, m:b.length'+(arrays.includes('cost')?', costEntries:cost.length':'');
 if (name === 'sliced_wasserstein_solve') input = 'n:x.length/d, m:y.length/d, dimension:d, projectionElements:projections.length';
 if (name === 'emd_reserve') input = 'elements:len, n:arguments[1]??0, m:arguments[2]??0';
 if (name === 'barycenter_detailed') input = 'n, m:weights.length, costEntries:cost.length';
 if (name === 'matmul_f32') input = 'n, m';
 if (name === 'sinkhorn_plan_packed') input = 'n, m, costEntries:n*m';
 if (name === 'persistence_wasserstein' || name === 'persistence_bottleneck') input = 'n:dgm1.length/2,m:dgm2.length/2';
 // the options as the TypeScript API names them, codes spelled as their values
 const publicNames = {max_pivots:'maxPivots',max_iter:'maxIter',epsilon_scaling:'epsilonScaling',reg_m:'regM',inner_max_iter:'innerMaxIter',internal_p:'internalP',initial_plan:'initialPlan'};
 // arguments of the binding that are not options of the public function (sizes already in `input`)
 const internal = {emd_run:['n','m','len'], sinkhorn_plan_packed:['n','m'], emd_verify:['reported'], directions_first:['rows'], directions_next:['rows']}[name] ?? [];
 const params=(name==='emd_reserve' ? ['maxPivots:arguments[3]??0'] : args.filter(n=>!arrays.includes(n) && !internal.includes(n)).flatMap(n=> {
   // sinkhorn_solve's method code: 0 sinkhornStabilized, 1 sinkhornKnopp (over-relaxed), 2 sinkhornStabilized, 3 sinkhornKnopp (plain)
   if (name==='sinkhorn_solve' && n==='method') return ['"method": (method % 2 ? "sinkhornKnopp" : "sinkhornStabilized")', '"overrelaxation": method < 2'];
   if (name==='pairwise_cost' && n==='metric') return ['"metric": ["sqeuclidean","euclidean","minkowski"][metric]'];
   return [`${JSON.stringify(publicNames[n]??n)}: ${n}`];
 })).join(',');
 let b=body.replace(/passArray(\w+)ToWasm0\((\w+), wasm\.__wbindgen_malloc\)/g,(_,t,a)=>`passArray${t}ToWasm0(${a}, (size, align) => __oomAllocate(size, align, copies, context))`);
 if(/passArray\w+ToWasm0\([^\n]*wasm\.__wbindgen_malloc/.test(b)) throw new Error('unpatched input');
 // All input copies are consumed and freed by the Rust shim, including Err.
 b=b.replace(/^(\s*)(const ret = wasm\.)/m,'$1copies.length = 0;\n$1$2');
 // Known one-shot buffers must also respect Rust Layout's isize ceiling:
 // capacity overflow happens before the allocator and leaves no null record.
 const singleBuffer = name==='emd_reserve' ? 'len*8' : name==='pairwise_cost' ? '(x.length/d)*(y.length/d)*8' : name==='directions_first' ? 'd*rows*8' : null;
 if(singleBuffer) b=`if (${singleBuffer} > 2147483647) throw __oomCapacity(context, '${name==='emd_reserve'?'transport solver':name==='pairwise_cost'?'cost matrix':'directions'}', ${singleBuffer});\n`+b;
 // Existing free native Result refusal in the streamed directions ABI.
 if (/^directions_(first|next)$/.test(name)) b=b.replace(/(const ret = wasm\.[^;]+;)/, '$1\n    if (ret < 0) { const r = new Uint32Array(wasm.memory.buffer,__oomRecordAddress,5); if (r[0]) throw __oomCapacity(context,"directions-scratch",r[0],{alignment:r[1],functionId:r[2],memoryBytes:r[4]*65536}); }');
 // Free returned vectors even if the JS output copy fails.
 b=b.replace(/(\s*)var (v\d+) = (new (?:Float64Array|Float32Array|Int32Array|Uint32Array|Uint8Array)\([^\n]+\));\n\s*(wasm\.__wbindgen_free\([^\n]+\);)\n\s*return \2;/g,
 (_,ws,v,expr,free)=>`${ws}try { return ${expr}; } catch (error) {
        if (error instanceof RangeError) throw __oomCapacity(context, 'output-copy', ret[1] * ${expr.includes('64')?8:expr.includes('8Array')?1:4}, {elementBytes:${expr.includes('64')?8:expr.includes('8Array')?1:4}, elements:ret[1]});
        throw error;
    } finally { ${free} }`);
 const inherited = m[2] ? '' : '...this.__oomContext?.input,';
 const context=`const context = { function: ${JSON.stringify(names[name]??name)}, input: {${inherited}${input}}, parameters: {${params}} };`;
 blocks.push({start:brace+1,end:at-1,text:`\n    ${context}\n    const copies = [];\n    __oomBegin();\n    try {${b}\n    } catch (error) {\n        if (!__oomPoisoned) for (const [ptr, size, align] of copies) wasm.__wbindgen_free(ptr, size, align);\n        throw __oomNormalize(error, context);\n    }\n`});
}
if(blocks.length<10) throw new Error('too few patched glue functions');
for(const b of blocks.reverse()) src=src.slice(0,b.start)+b.text+src.slice(b.end);
src=src.replace(/static __wrap\(ptr\)/g,'static __wrap(ptr, context)');
src=src.replace(/(\w+\.__wrap)\(ret\)/g,'$1(ret, context)');
src=src.replace(/(\b(this|obj)\.__wbg_ptr = (?!0;)[^;]+;)/g,'$1\n        $2.__oomContext = context;');
// Handle generations cover getters/methods and delayed finalizers as well as calls.
src=src.replace(/(\b(this|obj)\.__wbg_ptr = [^;]+;)/g, '$1\n        $2.__oomEpoch = __oomEpoch;');
// Zeroing a destroyed object's pointer must not revive its generation.
src=src.replace(/this\.__wbg_ptr = 0;\n        this\.__oomEpoch = __oomEpoch;/g,'this.__wbg_ptr = 0;');
src=src.replace(/(    (?:get )?\w+\([^\n]*\) \{\n)([\s\S]*?)(?=^    \})/gm,(all,head,body)=>{
 if (!body.includes('wasm.') || head.includes('constructor(')) return all;
 return head+'        if (this.__oomEpoch !== undefined && this.__oomEpoch !== __oomEpoch) throw new Error("wasm handle is invalid after instance recovery or unload");\n'+body;
});
src=src.replace(/(\w+Finalization)\.register\((this|obj), \2\.__wbg_ptr, \2\)/g,'$1.register($2, {ptr:$2.__wbg_ptr, epoch:__oomEpoch}, $2)');
src=src.replace(/new FinalizationRegistry\(ptr => wasm\.(\w+)\(ptr, 1\)\)/g,'new FinalizationRegistry(({ptr,epoch}) => { if (epoch === __oomEpoch) wasm.$1(ptr, 1); })');
// Every raw wasm invocation marks traps before a generated finally can free
// vectors. Frees become no-ops while poisoned; recovery happens in the outer
// call catch, after that finally has unwound.
if ((src.match(/wasm = instance\.exports;/g)??[]).length !== 1) throw new Error('wasm export assignment shape changed');
src=src.replace('wasm = instance.exports;', 'wasm = __oomExports(instance.exports);\n    __oomEpoch++;\n    __oomInitialBytes = wasm.memory.buffer.byteLength;\n    __oomRecordAddress = wasm.__oom_record();\n    __capacityRecordAddress = wasm.__capacity_record();');
src=src.replace(/(export function __ot_unload\(\) \{)/g,'$1\n    __oomEpoch++;');
const fin='function __wbg_finalize_init(instance, module) {';
if(!src.includes(fin)) throw new Error('missing glue finalizer');
src=src.replace(fin,fin+`\n    const limits = WebAssembly.Module.customSections(module, 'topolab.memory-limit');\n    if (limits.length) __oomLimit = Number(new TextDecoder().decode(limits[limits.length - 1]));`);
const helpers=readFileSync(new URL('./fit_runtime.js',import.meta.url),'utf8')+'\n'+readFileSync(new URL('./memory_runtime.js',import.meta.url),'utf8').replace('__DEFAULT_LIMIT__',maximum);
const tail=src.indexOf('\nasync function __wbg_load(module, imports) {');
if(tail<0) throw new Error('missing glue loader');
src=src.slice(0,tail)+helpers+src.slice(tail);
writeFileSync(file,src);
appendFileSync(file.replace(/\.js$/, '.d.ts'), '\nexport function __oom_on_recover(callback: (memory: WebAssembly.Memory) => void): void;\nexport function __oom_status(): {memory: WebAssembly.Memory; epoch: number};\n');
// Custom metadata keeps diagnostics correct when load() receives a compiled
// WebAssembly.Module, whose standard JS API does not expose memory limits.
const leb=n=>{const a=[];do{const b=n%128;n=Math.floor(n/128);a.push(b|(n?128:0));}while(n);return a;};
const name=new TextEncoder().encode('topolab.memory-limit');
const payload=Uint8Array.from([...leb(name.length),...name,...new TextEncoder().encode(maximum)]);
appendFileSync(wasmFile,Uint8Array.from([0,...leb(payload.length),...payload]));
if(src.includes('export function emd_reserve(')) appendFileSync(file.replace(/\.js$/, '.d.ts'), '\nexport function emd_reserve(len: number, n: number, m: number, maxPivots: number): number;\n');
console.log('fallible input copies patched: '+blocks.length+' wrappers; memory maximum '+maximum);
