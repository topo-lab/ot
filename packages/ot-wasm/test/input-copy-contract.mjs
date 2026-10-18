// Probe the actual compiled input-copy boundary of every array-taking binding.
// These are boundary tests; successful small inputs and algorithm working
// allocations are covered separately. They do not prove every internal buffer.
export function exerciseInputCopies(assert,bindings,recover) {
 const arrays = new Map();
 const types={F64:Float64Array,F32:Float32Array,I32:Int32Array,U32:Uint32Array,U8:Uint8Array,32:Uint32Array,8:Uint8Array};
 let checked=0;
 for(const [name,fn] of Object.entries(bindings)) {
   if(typeof fn!=='function') continue;
   const source=Function.prototype.toString.call(fn);
   const signature=/^(?:class[\s\S]*?constructor|function [^(]*)\(([^)]*)\)/.exec(source);
   const copies=[...source.matchAll(/passArray(\w+)ToWasm0\((\w+),/g)];
   if(!signature || !copies.length) continue;
   const names=signature[1].split(',').map(x=>x.trim());
   const kinds=new Map(copies.map(m=>[m[2],m[1]]));
   const chosen=copies.find(m=>m[2]!=='dimensions');
   assert.ok(chosen, name+' needs a non-shape array for this probe');
   const kind=chosen[1],Constructor=types[kind];
   if(!arrays.has(kind)) arrays.set(kind,new Constructor(Math.ceil(65*1024*1024/Constructor.BYTES_PER_ELEMENT)));
   const args=names.map(n=>n===chosen[2]?arrays.get(kind):n==='dimensions'?Uint32Array.of(1,1):kinds.has(n)?new types[kinds.get(n)](1):1);
   assert.throws(()=>name==='PreparedComplex'?Reflect.construct(fn,args):fn(...args),error=>{
      assert.equal(error.code,'TOO_LARGE',name+': '+error.message);
      assert.ok(error instanceof RangeError,name);
      assert.equal(error.details.phase,'input-copy',name);
      assert.equal(error.details.limitBytes,64*1024*1024,name);
      assert.ok(error.details.requestedBytes>64*1024*1024,name);
      return true;
   });
   recover();checked++;
 }
 assert.ok(checked>=14,'binding inventory unexpectedly shrank: '+checked);
 return checked;
}
