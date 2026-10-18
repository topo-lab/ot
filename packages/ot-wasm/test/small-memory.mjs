// A real wasm instance with a 64 MiB maximum, no simulated JS error.
export function smallMemory(bytes, pages = 1024) {
  const read = (a, at) => { let n=0, shift=0, b; do { b=a[at++]; n+=(b&127)*2**shift; shift+=7; } while(b&128); return [n,at]; };
  const leb = (n) => { const a=[]; do { const b=n%128; n=Math.floor(n/128); a.push(b|(n?128:0)); } while(n); return a; };
  const out=[...bytes.subarray(0,8)]; let at=8, found=false;
  while(at<bytes.length) {
    const id=bytes[at++]; let size; [size,at]=read(bytes,at); const end=at+size;
    let section=bytes.subarray(at,end);
    if(id===5) {
      let count,flags,min,oldMax; [count,at]=read(bytes,at); [flags,at]=read(bytes,at); [min,at]=read(bytes,at);
      if(flags&1) [oldMax,at]=read(bytes,at);
      if(count!==1 || min>pages || flags>1 || at!==end) throw new Error('unexpected memory section');
      section=Uint8Array.from([...leb(count),1,...leb(min),...leb(pages)]); found=true;
    }
    out.push(id,...leb(section.length));
    for(const b of section) out.push(b);
    at=end;
  }
  if(!found) throw new Error('no wasm memory section');
  const name = new TextEncoder().encode('topolab.memory-limit');
  const payload = [...leb(name.length), ...name, ...new TextEncoder().encode(String(pages*65536))];
  out.push(0,...leb(payload.length),...payload);
  return Uint8Array.from(out);
}
export function checkCapacityError(assert, invoke) {
  assert.throws(invoke, e => {
    assert.ok(e instanceof RangeError, `${e.name}: ${e.message}`);
    assert.equal(e.code, 'TOO_LARGE');
    assert.ok(e.details && e.details.function && e.details.phase);
    assert.ok(e.details.requestedBytes > 0);
    assert.equal(e.details.limitBytes, 64*1024*1024);
    assert.ok(e.details.input && Object.keys(e.details.input).length);
    assert.match(e.message, /fewer|smaller|native/);
    return true;
  });
}
