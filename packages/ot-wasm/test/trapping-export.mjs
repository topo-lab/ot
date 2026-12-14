// Replace one export's body; all other exports and the original memory limit
// survive. body(index) gives the new body's bytes; index(name) is the function
// index of another export.
function replaceExport(bytes, target, body) {
 const read=(a,at)=>{let n=0,s=0,b;do{b=a[at++];n+=(b&127)*2**s;s+=7;}while(b&128);return [n,at];};
 const leb=n=>{const a=[];do{const b=n%128;n=Math.floor(n/128);a.push(b|(n?128:0));}while(n);return a;};
 const sections=[],exports=new Map();let at=8;
 while(at<bytes.length){const id=bytes[at++];let size;[size,at]=read(bytes,at);const data=bytes.slice(at,at+size);sections.push({id,data});at+=size;
  if(id===7){let p=0,count;[count,p]=read(data,p);for(let i=0;i<count;i++){let len,idx;[len,p]=read(data,p);const name=new TextDecoder().decode(data.subarray(p,p+len));p+=len;const kind=data[p++];[idx,p]=read(data,p);if(kind===0) exports.set(name,idx);}}
 }
 const index=name=>{if(!exports.has(name)) throw Error('missing export '+name);return exports.get(name);};
 const target_index=index(target),replacement=body(index,leb);
 const imports=WebAssembly.Module.imports(new WebAssembly.Module(bytes)).filter(x=>x.kind==='function').length;
 const code=sections.find(x=>x.id===10);let p=0,count;[count,p]=read(code.data,p);const out=[...leb(count)];
 for(let i=0;i<count;i++){let size;[size,p]=read(code.data,p);const b=i===target_index-imports?replacement:code.data.subarray(p,p+size);out.push(...leb(b.length));for(const x of b)out.push(x);p+=size;}
 code.data=Uint8Array.from(out);const result=[...bytes.subarray(0,8)];for(const {id,data} of sections){result.push(id,...leb(data.length));for(const b of data)result.push(b);}return Uint8Array.from(result);
}

// Make one export execute a real unreachable instruction with an empty
// allocator record.
export function trappingExport(bytes, target) {
 return replaceExport(bytes, target, () => Uint8Array.of(0, 0x00, 0x0b));
}

// Make one export write what memory-phase's panic hook writes for a
// capacity-overflow panic (a buffer the standard library refused before its
// size was checked) into the capacity record, then trap: 2^31 bytes,
// alignment 0, the phase id, the committed pages.
export function capacityOverflowExport(bytes, target, phase) {
 return replaceExport(bytes, target, (index, leb) => {
  const record = [0x10, ...leb(index('__capacity_record'))]; // call: the record's address
  return Uint8Array.of(0,
   ...record, 0x41, 0x80, 0x80, 0x80, 0x80, 0x78, 0x36, 0x02, 0x00, // [0] = 2^31 (i32.const -2^31)
   ...record, 0x41, ...leb(phase), 0x36, 0x02, 0x0c, // [3] = phase
   ...record, 0x3f, 0x00, 0x36, 0x02, 0x10, // [4] = memory.size
   0x00, 0x0b); // unreachable
 });
}

// Simulate an out-of-order call at the Wasm boundary. The real Rust stream
// rejects next(rows) before first(), returning -1 and a diagnostic.
export function directionsBeforeStart(bytes) {
  return replaceExport(bytes, 'directions_first', (index, leb) => Uint8Array.of(
    0, 0x20, 2, // local.get rows
    0x10, ...leb(index('directions_next')), 0x0b,
  ));
}
