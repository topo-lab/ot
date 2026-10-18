import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {smallMemory} from './small-memory.mjs';
import * as raw from '../pkg/ot_wasm.js';
const compiled=await WebAssembly.compile(smallMemory(await readFile(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url))));
function pressure(engine){const blocks=[];for(const size of [1048576,65536,1024,16,1]){let ptr;while((ptr=engine.oom_reserve(size,8)))blocks.push([ptr,size*8]);}return ()=>{for(const [ptr,size]of blocks)engine.__wbindgen_free(ptr,size,8);};}
const cases=[
 ['version',()=>{},()=>raw.version()],
 ['emd_reserve',()=>{},()=>raw.emd_reserve(128)],
 ['emd_run',engine=>{const ptr=raw.emd_reserve(21);new Float64Array(engine.memory.buffer,ptr,8).set([0.5,0.5,0.5,0.5,0,1,1,0]);},()=>raw.emd_run(2,2,4,0)],
 ['emd_error',()=>raw.emd_run(1,1,1,0),()=>raw.emd_error()],
 ['directions_first',()=>{},()=>raw.directions_first(2,42,1024)],
 ['directions_next',()=>raw.directions_first(2,42,1),()=>raw.directions_next(1024)],
 ['directions_error',()=>raw.directions_first(0,42,1),()=>raw.directions_error()]
];
for(const [name,setup,invoke]of cases)test('scalar export '+name+' refuses real 64 MiB pressure and remains usable',()=>{
 raw.__ot_unload();const engine=raw.initSync({module:compiled});setup(engine);
 const release=pressure(engine);
 assert.throws(invoke,error=>{assert.equal(error.code,'TOO_LARGE',error.message);assert.ok(error.details.requestedBytes>0);assert.equal(error.details.limitBytes,67108864);return true;});
 // Fallible Result paths unwind normally. Release test-owned allocations;
 // trapped paths have discarded that entire memory without calling it again.
 if(raw.__oom_status().memory===engine.memory) release();
 assert.deepEqual(raw.pairwise_cost(Float64Array.of(0),Float64Array.of(1),1,0,2),Float64Array.of(1));
 raw.__ot_unload();
});
