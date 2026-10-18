// Patch only the checked wasm-bindgen shape. Inputs remain owned by the
// generated Rust shim. Before calling it, failed copies are freed here.
import { readFileSync, writeFileSync, appendFileSync } from 'node:fs';
const [file, wasmFile, maximum] = process.argv.slice(2);
let src=readFileSync(file,'utf8');
// Only the wasm export is used by the glue allocator; do not expose an
// unowned raw allocation as a callable JS helper.
const allocatorWrapper = /^export function oom_reserve\([^\n]*\) \{\n[\s\S]*?^\}\n/gm;
if ((src.match(allocatorWrapper) ?? []).length !== 1) throw new Error('allocator wrapper shape changed');
src = src.replace(allocatorWrapper, '');
const declarations = file.replace(/\.js$/, '.d.ts');
writeFileSync(declarations, readFileSync(declarations, 'utf8').replace(/^export function oom_reserve[^\n]*\n/gm, ''));

const types = {F64:'Float64Array',F32:'Float32Array',I32:'Int32Array',U32:'Uint32Array',U8:'Uint8Array'};
src=src.replace(/getArray(F64|F32|I32|U32|U8)FromWasm0\((ret\[0\], ret\[1\])\)\.slice\(\)/g,(_,t,args)=>`new ${types[t]}(getArray${t}FromWasm0(${args}))`);
const names={
 cubicalPersistenceFlat:'cubicalPersistence',cubicalVertexPersistenceFlat:'cubicalPersistence',
 ripsPersistenceFlat:'ripsPersistence',ripsPersistenceFromDistanceMatrixFlat:'ripsPersistence',
 weightedAlphaPipeline:'alphaPersistence',cechPipeline:'cechPersistence',kFoldCoverPipeline:'kFoldCoverPersistence',
 pairwise_cost:'pairwiseCost',sinkhorn_solve:'sinkhorn',sliced_wasserstein_solve:'slicedWasserstein',wasserstein_1d:'wasserstein1d',
 emd_reserve:'emd',emd_run:'emd',wasserstein_1d_solve:'wasserstein1d'
};
const blocks=[];
// Exported functions and the PreparedComplex constructor (same input ABI).
const re=/^(export function (\w+)\(([^\n]*)\)|    constructor\(([^\n]*)\)) \{/gm;
for(const m of src.matchAll(re)) {
 const start=m.index, brace=start+m[0].length-1;
 let at=brace+1, depth=1;
 while(depth && at<src.length) { depth+=(src[at]==='{')-(src[at]==='}');at++; }
 if(depth) throw new Error('unbalanced glue function');
 const body=src.slice(brace+1,at-1), name=m[2]??'prepareComplex', args=(m[3]??m[4]).split(',').map(s=>s.trim()).filter(Boolean);
 if(!body.includes('passArray') && !['emd_reserve'].includes(name)) continue;
 const arrays=[...body.matchAll(/passArray\w+ToWasm0\((\w+), wasm\.__wbindgen_malloc\)/g)].map(m=>m[1]);
 let input=name === 'emd_reserve' ? 'elements: len' : arrays.map(n=>`${JSON.stringify(n)}: ${n}.length`).join(',');
 if (arrays.includes('points') && args.includes('dimension')) input = 'points: points.length / dimension, dimension, coordinateElements: points.length';
 if (arrays.includes('matrix') && args.includes('num_points')) input = 'rows: num_points, columns: num_points, entries: matrix.length';
 if (arrays.includes('coords') && name.startsWith('weightedAlpha')) input = 'points: coords.length / 4, storedCoordinatesPerPoint: 4';
 if (name === 'cubicalPersistenceFlat' || name === 'cubicalComplexFlat') input = 'shape: Array.from(dimensions), cells: values.length';
 if (arrays.includes('x') && arrays.includes('y') && args.includes('d')) input = 'n: x.length/d, m: y.length/d, dimension: d';
 if (name === 'wasserstein_1d_solve') input = 'n: x.length, m: y.length';
 if (name === 'sinkhorn_solve') input = 'n:a.length, m:b.length, costEntries:cost.length';
 const publicNames = {threshold:'maxEdgeLength',max_dim:'maxDim',modulus:'coeff',max_edge_length:'maxEdgeLength',max_simplex_dimension:'maxDim',max_simplex_dim:'maxDim',max_radius:'maxRadius',max_squared_radius:'maxSquaredRadius',coeff_field:'coeff',with_simplices:'complex',flat_tolerance:'flatTolerance',max_iter:'maxIter',epsilon_scaling:'epsilonScaling',reg_m:'regM',min_persistence:'minPersistence'};
 const params=args.filter(n=>!arrays.includes(n)).map(n=> {
   const value=n==='max_squared_radius' && /weightedAlpha|kFoldCover/.test(name) ? '(max_squared_radius === 0 ? Infinity : max_squared_radius)' : n==='flat_tolerance' ? '(Number.isNaN(flat_tolerance) ? undefined : flat_tolerance)' : n;
   return `${JSON.stringify(publicNames[n]??n)}: ${value}`;
 }).join(',');
 let b=body.replace(/passArray(\w+)ToWasm0\((\w+), wasm\.__wbindgen_malloc\)/g,(_,t,a)=>`passArray${t}ToWasm0(${a}, (size, align) => __oomAllocate(size, align, copies, context))`);
 if(/passArray\w+ToWasm0\([^\n]*wasm\.__wbindgen_malloc/.test(b)) throw new Error('unpatched input');
 // All input copies are consumed and freed by the Rust shim, including Err.
 b=b.replace(/^(\s*)(const ret = wasm\.)/m,'$1copies.length = 0;\n$1$2');
 // Free returned vectors even if the JS output copy fails.
 b=b.replace(/(\s*)var (v\d+) = (new (?:Float64Array|Float32Array|Int32Array|Uint32Array|Uint8Array)\([^\n]+\));\n\s*(wasm\.__wbindgen_free\([^\n]+\);)\n\s*return \2;/g,
 (_,ws,v,expr,free)=>`${ws}try { return ${expr}; } catch (error) {
        if (error instanceof RangeError) throw __oomCapacity(context, 'output-copy', ret[1] * ${expr.includes('64')?8:expr.includes('8Array')?1:4}, {elementBytes:${expr.includes('64')?8:expr.includes('8Array')?1:4}, elements:ret[1]});
        throw error;
    } finally { ${free} }`);
 const context=`const context = { function: ${JSON.stringify(names[name]??name.replace(/Flat$/, ''))}, input: {${input}}, parameters: {${params}} };`;
 blocks.push({start:brace+1,end:at-1,text:`\n    ${context}\n    const copies = [];\n    try {${b}\n    } catch (error) {\n        for (const [ptr, size, align] of copies) wasm.__wbindgen_free(ptr, size, align);\n        throw __oomNormalize(error, context);\n    }\n`});
}
if(blocks.length<10) throw new Error('too few patched glue functions');
for(const b of blocks.reverse()) src=src.slice(0,b.start)+b.text+src.slice(b.end);
const fin='function __wbg_finalize_init(instance, module) {';
if(!src.includes(fin)) throw new Error('missing glue finalizer');
src=src.replace(fin,fin+`\n    const limits = WebAssembly.Module.customSections(module, 'topolab.memory-limit');\n    if (limits.length) __oomLimit = Number(new TextDecoder().decode(limits[limits.length - 1]));`);
const helpers=`
let __oomLimit = ${Number(maximum)};
function __oomCapacity(context, phase, requestedBytes, extra = {}) {
    const details = { ...context, phase, requestedBytes, inUseBytes: null,
        committedBytes: wasm.memory.buffer.byteLength, limitBytes: __oomLimit, allocationLimitBytes: Math.min(__oomLimit, 2147483647), ...extra };
    if (extra.elementBytes > 0) details.capacityEstimate = {
        maximumElements: Math.floor(details.allocationLimitBytes / extra.elementBytes),
        method: 'Absolute ceiling for this buffer alone; other allocations and fragmentation reduce it. This is not a promise that the entire call fits.'
    };
    if (context.function === 'wasserstein1d' || context.function === 'slicedWasserstein') {
        const perPoint = context.function === 'wasserstein1d' ? 56 : 16 * context.input.dimension + 56;
        details.capacityEstimate = {
            maximumEqualSamples: Math.floor(Math.max(0, __oomLimit - 2*1024*1024) / perPoint),
            method: 'Fresh wasm32 instance peak-buffer model for equal support lengths: input copies, projected supports when sliced, 16-byte keyed sort entries and 4-byte indices; 2 MiB fixed allowance. Excludes JS heap, allocator fragmentation and retained memory; an estimate, not a guarantee.'
        };
    }
    const describe = value => JSON.stringify(value, (_key, x) => typeof x === 'number' && !Number.isFinite(x) ? String(x) : x);
    const remedy = /rips|Rips/.test(context.function) ? 'Use fewer points, a smaller maxEdgeLength or maxDim, or the native build (no wasm32 memory limit).' : /cubical|Cubical/.test(context.function) ? 'Use fewer grid cells, or the native build (no wasm32 memory limit).' : /alpha|Alpha|cech|Cech|kFold/.test(context.function) ? 'Use fewer points, a smaller maxRadius/maxSquaredRadius or maxDim, or the native build (no wasm32 memory limit).' : 'Use fewer points or samples, smaller matrices, or the native build (no wasm32 memory limit).';
    const error = new RangeError(context.function + ': allocation failed while building ' + phase +
        '; requested ' + requestedBytes + ' bytes, WebAssembly maximum ' + __oomLimit +
        ' bytes; input ' + describe(context.input) + '; parameters ' + describe(context.parameters) +
        (details.capacityEstimate?.maximumEqualSamples !== undefined ? '. About ' + details.capacityEstimate.maximumEqualSamples + ' samples per side fit the fresh-instance buffer model for equal lengths; fragmentation and retained memory reduce this estimate' : details.capacityEstimate ? '. This buffer alone can hold at most ' + details.capacityEstimate.maximumElements + ' elements; other allocations reduce that ceiling' : '') +
        '. ' + remedy);
    error.code = 'TOO_LARGE'; error.details = details;
    return error;
}
function __oomAllocate(size, align, copies, context) {
    const ptr = Number.isSafeInteger(size) && size >= 0 && size <= __oomLimit ? wasm.oom_reserve(size / align, align) >>> 0 : 0;
    if (ptr === 0) throw __oomCapacity(context, 'input-copy', size, {elements: size / align, elementBytes: align});
    copies.push([ptr, size, align]);
    return ptr;
}
function __oomNormalize(error, context) {
    if (error && error.code === 'TOO_LARGE') {
        const info = error.details;
        if (info && !info.function) {
            const widths = {'pairwise-cost':8,'pairwise-row':8,'transposed-coordinates':8,'sorted-support':16,'sorted-indices':4,'source-projection':8,'target-projection':8,'emd-scratch':8};
            const width = widths[info.phase];
            const layout = width ? {...info,elementBytes:width,elements:info.requestedBytes/width} : info;
            return __oomCapacity(context, info.phase, info.requestedBytes, layout);
        }
        return error;
    }
    const match = /allocation failed[^:]*: phase=([^;]+); requestedBytes=(\\d+); elements=(\\d+); elementBytes=(\\d+)/.exec(error && error.message);
    if (!match) return error;
    return __oomCapacity(context, match[1], Number(match[2]), {elements:Number(match[3]), elementBytes:Number(match[4])});
}
`;
const tail=src.indexOf('\nasync function __wbg_load(module, imports) {');
if(tail<0) throw new Error('missing glue loader');
src=src.slice(0,tail)+helpers+src.slice(tail);
writeFileSync(file,src);
// Custom metadata keeps diagnostics correct when load() receives a compiled
// WebAssembly.Module, whose standard JS API does not expose memory limits.
const leb=n=>{const a=[];do{const b=n%128;n=Math.floor(n/128);a.push(b|(n?128:0));}while(n);return a;};
const name=new TextEncoder().encode('topolab.memory-limit');
const payload=Uint8Array.from([...leb(name.length),...name,...new TextEncoder().encode(maximum)]);
appendFileSync(wasmFile,Uint8Array.from([0,...leb(payload.length),...payload]));
console.log('fallible input copies patched: '+blocks.length+' wrappers; memory maximum '+maximum);
