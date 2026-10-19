// Embedded inside each generated glue instance by patch_memory_glue.mjs.
let __oomLimit = __DEFAULT_LIMIT__;
let __oomEpoch = 0, __oomPoisoned = false, __oomInitialBytes = 0;
let __oomRecovery = () => {};
let __oomCallDepth = 0, __oomFailureContext;
export function __oom_on_recover(callback) { __oomRecovery = callback; }
export function __oom_status() { return {memory:wasm.memory, epoch:__oomEpoch}; }
function __oomExports(raw) {
    const exports = {...raw};
    for (const [name, fn] of Object.entries(raw)) {
        if (typeof fn !== 'function') continue;
        exports[name] = (...args) => {
            if (__oomPoisoned) {
                if (/free|dealloc/.test(name)) return;
                throw new WebAssembly.RuntimeError('instance already trapped');
            }
            __oomCallDepth++;
            try {
                const result=fn(...args);
                if (__oomPoisoned) throw new WebAssembly.RuntimeError('nested engine call trapped');
                return result;
            }
            catch (error) {
                if (error instanceof WebAssembly.RuntimeError) __oomPoisoned = true;
                throw error;
            } finally { __oomCallDepth--; }
        };
    }
    return exports;
}
function __oomBegin() {
    if (__oomPoisoned) throw new WebAssembly.RuntimeError('instance already trapped');
    // A previous fallible reservation may have returned an ordinary error.
    // Clear only the failure marker; Rust exports set their own function id.
    new Uint32Array(wasm.memory.buffer, __oomRecordAddress, 5)[0] = 0;
    new Uint32Array(wasm.memory.buffer, __capacityRecordAddress, 5).fill(0);
}
function __oomCapacity(context, phase, requestedBytes, extra = {}) {
    const memoryBytes = wasm.memory.buffer.byteLength;
    const details = {...context, phase, requestedBytes, inUseBytes:null,
        memoryBytes, committedBytes:memoryBytes, limitBytes:__oomLimit,
        allocationLimitBytes:Math.min(__oomLimit,2147483647), ...extra};
    if (extra.elementBytes > 0) details.capacityEstimate = {
        maximumElements: Math.floor(details.allocationLimitBytes / extra.elementBytes),
        method:'Absolute ceiling for this buffer alone; other allocations and fragmentation reduce it. Not a largest-fitting whole-input estimate.'
    };
    // Pairwise costs have a known full working set: output 8*n*m,
    // input copies, transposed y, and one row. Estimate equal support sizes
    // at the original dimension using 75% of fresh-instance headroom.
    if (context.function==='pairwiseCost' && context.input.n===context.input.m && context.input.dimension>0) {
        const linear=8*(3*context.input.dimension+1);
        const budget=Math.max(0,(__oomLimit-__oomInitialBytes)*0.75);
        const samples=Math.floor(2*budget/(Math.sqrt(linear*linear+32*budget)+linear));
        details.capacityEstimate={maximumEqualSamples:samples, failingSamples:context.input.n,
            method:'Fresh-instance pairwise working-set model: 8*n*n + 8*n*(3*d+1) bytes, same dimension, using 75% of headroom after initial memory. Excludes JS heap and fragmentation; estimate, not a guarantee. Discard retained handles first.'};
    }
    __oomEstimate(details);
    const describe = value => JSON.stringify(value,(_key,x)=>typeof x==='number' && !Number.isFinite(x)?String(x):x);
    const remedy = /rips/i.test(context.function) ? 'Use fewer points, a smaller maxEdgeLength or maxDim, or the native build.' : /cubical/i.test(context.function) ? 'Use fewer grid cells, or the native build.' : /alpha|cech|kFold/i.test(context.function) ? 'Use fewer points, a smaller maxRadius/maxSquaredRadius or maxDim, or the native build.' : 'Use fewer points or samples, smaller matrices, or the native build.';
    const ceiling = requestedBytes > 2147483647 ? '; exceeds the wasm32 per-allocation ceiling (just below 2 GiB)' : '';
    const fit = details.estimatedMaxInput;
    const estimate = fit ? '. About '+fit.toLocaleString('en-US')+' '+details.estimateUnit+' should fit with these parameters'+(details.estimatedInputShape ? ' (shape '+details.estimatedInputShape.join(' × ')+')' : '')+' in a fresh instance; estimate, not a guarantee' : '. No whole-input fit estimate is available for this stage';
    const error = new RangeError(context.function+': input too large for WebAssembly memory while building '+phase+'; '+__oomSize(requestedBytes)+' requested'+ceiling+'; '+__oomSize(details.memoryBytes)+' committed (live usage unknown) of a '+__oomSize(__oomLimit)+' maximum; input '+describe(context.input)+'; parameters '+describe(context.parameters)+estimate+'. '+remedy);
    error.code='TOO_LARGE'; error.details=details;
    return error;
}
function __oomAllocate(size, align, copies, context) {
    const ptr=Number.isSafeInteger(size) && size>=0 && size<=Math.min(__oomLimit,2147483647) ? wasm.oom_reserve(size/align,align)>>>0 : 0;
    if (!ptr) throw __oomCapacity(context,'input-copy',size,{elements:size/align,elementBytes:align});
    copies.push([ptr,size,align]);
    return ptr;
}
function __oomNormalize(error, context) {
    if (error instanceof WebAssembly.RuntimeError) {
        // A nested user callback may catch a trap while an outer Rust call
        // is still on the stack. Recover only after all old wasm frames exit.
        __oomFailureContext ??= context;
        if (__oomCallDepth) throw error;
        context=__oomFailureContext;
        __oomFailureContext=undefined;
        // Read the poisoned instance before replacing any glue state. Do not
        // call back into it: even the record's address is cached at finalize.
        const record=Array.from(new Uint32Array(wasm.memory.buffer,__oomRecordAddress,5));
        const capacity=Array.from(new Uint32Array(wasm.memory.buffer,__capacityRecordAddress,5));
        const failure=(capacity[0] || capacity[1]) ? __oomCapacity(context,__oomPhases[capacity[3]]??'allocator',capacity[0]+4294967296*capacity[1],{
            capacityOverflow:true,alignment:capacity[2],functionId:record[2],phaseId:capacity[3],memoryBytes:capacity[4]*65536
        }) : record[0] ? __oomCapacity(context,__oomPhases[record[3]]??'allocator',record[0],{
            alignment:record[1],functionId:record[2],phaseId:record[3],memoryBytes:record[4]*65536
        }) : new Error(context.function+': internal WebAssembly trap ('+error.message+'); instance recovered',{cause:error});
        const compiled=wasmModule;
        const start=performance.now();
        __oomPoisoned=false;
        try {
            __wbg_finalize_init(new WebAssembly.Instance(compiled,__wbg_get_imports()),compiled);
        } catch (recoveryError) {
            __oomPoisoned=true;
            throw new Error(context.function+': WebAssembly instance recovery failed',{cause:recoveryError});
        }
        if (failure.details) failure.details.recoveryMilliseconds=performance.now()-start;
        // Memory views, scratch addresses and handles are invalidated before
        // control returns to the caller, including for an internal trap.
        __oomRecovery(wasm.memory);
        throw failure;
    }
    if (error && error.code==='TOO_LARGE') return error.details?.function ? error : __oomCapacity(context,error.details.phase,error.details.requestedBytes,error.details);
    // Existing allocation Result errors are retained only where already free.
    const match=/out of memory allocating (\d+) elements/.exec(error?.message);
    if (match) {
        const record=new Uint32Array(wasm.memory.buffer,__oomRecordAddress,5);
        if(record[0]) return __oomCapacity(context,__oomPhases[record[3]]??'allocator',record[0],{alignment:record[1],functionId:record[2],phaseId:record[3],memoryBytes:record[4]*65536});
    }
    return error;
}
let __oomRecordAddress=0, __capacityRecordAddress=0;
