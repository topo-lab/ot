// Make one export execute a real unreachable instruction with an empty
// allocator record. All other exports and the original memory limit survive.
export function trappingExport(bytes, target) {
 const read=(a,at)=>{let n=0,s=0,b;do{b=a[at++];n+=(b&127)*2**s;s+=7;}while(b&128);return [n,at];};
 const leb=n=>{const a=[];do{const b=n%128;n=Math.floor(n/128);a.push(b|(n?128:0));}while(n);return a;};
 const sections=[];let at=8,index;
 while(at<bytes.length){const id=bytes[at++];let size;[size,at]=read(bytes,at);const data=bytes.slice(at,at+size);sections.push({id,data});at+=size;
  if(id===7){let p=0,count;[count,p]=read(data,p);for(let i=0;i<count;i++){let len,idx;[len,p]=read(data,p);const name=new TextDecoder().decode(data.subarray(p,p+len));p+=len;const kind=data[p++];[idx,p]=read(data,p);if(name===target && kind===0) index=idx;}}
 }
 if(index===undefined) throw Error('missing export '+target);
 const imports=WebAssembly.Module.imports(new WebAssembly.Module(bytes)).filter(x=>x.kind==='function').length;
 const code=sections.find(x=>x.id===10);let p=0,count;[count,p]=read(code.data,p);const out=[...leb(count)];
 for(let i=0;i<count;i++){let size;[size,p]=read(code.data,p);const body=i===index-imports?Uint8Array.of(0,0,11):code.data.subarray(p,p+size);out.push(...leb(body.length));for(const b of body)out.push(b);p+=size;}
 code.data=Uint8Array.from(out);const result=[...bytes.subarray(0,8)];for(const {id,data} of sections){result.push(id,...leb(data.length));for(const b of data)result.push(b);}return Uint8Array.from(result);
}
