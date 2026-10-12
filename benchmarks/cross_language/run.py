#!/usr/bin/env python3
"""Run persistent workers sequentially, alternating rounds. See README.md."""
import re, argparse,hashlib,json,os,pathlib,platform,selectors,statistics,subprocess,time
import numpy as np
P=argparse.ArgumentParser();P.add_argument('--env',type=pathlib.Path,required=True);P.add_argument('--repo',type=pathlib.Path,required=True);P.add_argument('--kind',choices=['tda','ot'],required=True);P.add_argument('--only',default='');P.add_argument('--smoke',action='store_true');P.add_argument('--label',default='run');P.add_argument('--extra',action='store_true');a=P.parse_args()
E=a.env.resolve();R=a.repo.resolve();H=pathlib.Path(__file__).resolve().parent
THREADS={k:'1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','VECLIB_NUM_THREADS','NUMEXPR_NUM_THREADS','JULIA_NUM_THREADS','RAYON_NUM_THREADS','CRIPSER_NUM_THREADS']}
os.environ.update(THREADS);os.environ['JULIA_DEPOT_PATH']=str(E/'julia-depot');os.environ['R_LIBS_USER']=str(E/'r-library')
D=R/'benchmarks/python_comparison'/('data' if a.kind=='tda' else 'data_sweep')
M=json.loads((D/'manifest.json').read_text());specs=[]
def add(fn,n,**kw):specs.append(dict(fn=fn,n=n,**kw))
def file(name):return str(D/(name+'.bin'))
if a.kind=='tda':
 sw=M['params']['sweep']
 for n in [15,100,400]:
  tag='n'+str(n);head=np.fromfile(file('zz_'+tag+'_ops'),dtype='<i4').reshape(-1,4);bd=np.fromfile(file('zz_'+tag+'_boundary'),dtype='<i4');records=[];pos=0
  for typ,cell,dim,k in head:
   records.extend([typ,cell,dim,0,k]);records.extend(bd[pos:pos+k]);pos+=k
  dest=E/'inputs'/f'zigzag_{n}.bin';dest.parent.mkdir(exist_ok=True);np.asarray(records,dtype='<f8').tofile(dest);add('zigzag',n,x=str(dest))
 for r in sw['rips']:
  if r['n'] in [10,200,2000]:
   for fn in ['rips','ripsComplex']:add(fn,r['n'],x=file(r['points']),threshold=r['thr'])
 for r in sw['persistence']:
  if r['n'] in [10,200,2000]:add('persistence',r['n'],**{k:file(r['complex']+'_'+k) for k in ['vertices','offsets','filtrations']})
 for r in sw['alpha']:
  if r['n'] in [10,300,10000]:add('alphaComplex',r['n'],x=file(r['points']))
 for r in sw['cech']:
  if r['n'] in [10,200,2000]:add('dcechComplex',r['n'],x=file(r['points']),radius=r['r'])
 for r in sw['witness']:
  if r['n'] in [10,300,10000]:add('witnessComplex',r['n'],x=file(r['points']),landmarks=r['landmarks'],relaxation=r['maxAlphaSquare'])
 for fn,fam,sizes in [('cubicalT','cubical_2d',[8,64,1024]),('cubicalV','cubical_2d',[8,64,1024]),('cubical3','cubical_3d',[4,16,128])]:
  for r in sw[fam]:
   if r['n'] in sizes:add(fn,r['n'],x=file(r['grid']))
 # The historic distance sweep merges dimensions; drop the dimension column exactly as its adapter does.
 for r in sw['distances']:
  if r['n'] in [10,200,2000]:
   paths={}
   for k in ['a','b']:
    raw=np.fromfile(file(r[k]),dtype='<f8').reshape(-1,3)[:,1:].copy();dest=E/'inputs'/('tda_'+r[k]+'.bin');dest.parent.mkdir(exist_ok=True);raw.tofile(dest);paths[k]=str(dest)
   for fn in ['bottleneck','wasserstein']:add(fn,r['n'],x=paths['a'],y=paths['b'])
else:
 for fn,sizes in [('emd',[8,128,2048]),('sinkhorn',[8,128,2048]),('bottleneck',[8,128,2048]),('wasserstein',[8,128,2048]),('wasserstein1d',[8,4096,1048576])]:
  for n in sizes:
   if fn in ['emd','sinkhorn']:add(fn,n,x=file(f'C_{n}'))
   elif fn=='wasserstein1d':add(fn,n,x=file(f'w1_u_{n}'),y=file(f'w1_v_{n}'),a=file(f'w1_a_{n}'),b=file(f'w1_b_{n}'))
   else:add(fn,n,x=file(f'pd_a_{n}'),y=file(f'pd_b_{n}'))
if a.only:specs=[s for s in specs if re.search(a.only,f"{s['fn']}_{s['n']}")]
TMP=E/'specs';TMP.mkdir(exist_ok=True)
def command(name,path):
 if name=='wasm':return ['node',str(H/'wasm.mjs'),str(path),str(R/('dist/index.js' if a.kind=='tda' else 'packages/ot-wasm/dist/src/index.js')),str(R/('dist/tda.wasm' if a.kind=='tda' else 'packages/ot-wasm/pkg/ot_wasm_bg.wasm'))]
 if name=='julia':return [str(E/'julia-1.11.7/bin/julia'),'--startup-file=no','--project='+str(E/'julia-project'),str(H/'julia.jl'),str(path)]
 if name.startswith('R-'):return [str(E/'conda/bin/Rscript'),'--vanilla',str(H/'r.R'),str(path),name[2:]]
 if name in ['topojs','ruvector']:return ['node',str(H/'other.mjs'),str(path),str(E/'npm/node_modules'),name]
 return [str(E/'bin'/name),str(path)]
def workers(s):
 f=s['fn'];v=['wasm'];v+=['geometry'] if f in ['alphaComplex','dcechComplex','witnessComplex'] else ['native']
 if a.kind=='tda' and f not in ['wasserstein','zigzag']:v+=['gudhi']
 if f=='rips':v+=['ripser']
 if f=='zigzag':v+=['dionysus']
 if f=='persistence':v+=['phat']
 if f.startswith('cubical'):v+=['cripserV' if f=='cubicalV' else 'cripserT']
 if f in ['bottleneck','wasserstein']:v+=['hera']
 if f=='emd':v+=['pot','lemon']
 if a.extra:
  if f in ['rips','bottleneck','wasserstein','sinkhorn']:v+=['julia']
  if f=='rips':v+=['R-TDA','R-TDAstats','topojs']
  if f=='emd':v+=['R-transport']
  if f=='sinkhorn':v+=['ruvector']
  if f=='persistence':v+=['lophat']
 return v
class Worker:
 def __init__(self,name,path):
  self.name=name;self.err=open(E/'logs'/f'{a.kind}-{path.stem}-{name}.log','w');self.p=subprocess.Popen(command(name,path),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
  if name=='julia':
   sel=selectors.DefaultSelector();sel.register(self.p.stdout,selectors.EVENT_READ);ready=sel.select(600);sel.close()
   if not ready:self.close();raise TimeoutError('Julia startup/JIT exceeded budget')
   if not json.loads(self.p.stdout.readline()).get('ready'):self.close();raise RuntimeError('Julia did not initialize')
 def call(self,k,timeout=15):
  self.p.stdin.write(str(k)+'\n');self.p.stdin.flush();sel=selectors.DefaultSelector();sel.register(self.p.stdout,selectors.EVENT_READ)
  ready=sel.select(timeout);sel.close()
  if not ready:raise TimeoutError('worker exceeded call budget')
  line=self.p.stdout.readline()
  if not line:raise RuntimeError('worker exited: see isolated log')
  return json.loads(line)
 def close(self):
  if self.p.poll() is None:self.p.terminate()
  try:self.p.wait(timeout=3)
  except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.err.close()
def canonical(s,v):
 x=np.array([float(t) for t in v]);f=s['fn']
 if f.endswith('Complex'):
  rows=[];i=0
  while i<len(x):
   k=int(x[i]);rows.append((tuple(sorted(map(int,x[i+2:i+2+k]))),x[i+1]));i+=2+k
  rows.sort();return rows
 if f in ['rips','persistence','cubicalT','cubicalV','cubical3','alpha','zigzag']:
  q=x.reshape(-1,3);return q[np.lexsort((q[:,2],q[:,1],q[:,0]))]
 return x
def agree(s,ref,got,name):
 if name=='R-TDA' and s['fn']=='rips':
  ref=ref.copy();ref[np.isinf(ref)]=s['threshold'];ref=ref[np.lexsort((ref[:,2],ref[:,1],ref[:,0]))]
 if s['fn'].endswith('Complex'):
  ok=len(ref)==len(got) and [x[0] for x in ref]==[x[0] for x in got] and np.allclose([x[1] for x in ref],[x[1] for x in got],atol=1e-10,rtol=1e-9);return {'ok':bool(ok),'counts':[len(ref),len(got)],'simplex_sets_equal':[x[0] for x in ref]==[x[0] for x in got],'max_relative_value_error':float(np.max(np.abs(np.array([x[1] for x in ref])-np.array([x[1] for x in got]))/np.maximum(1,np.abs([x[1] for x in ref])))) if len(ref)==len(got) else None,'tolerance':'values atol 1e-10 rtol 1e-9, identical simplex sets'}
 tol=2e-6 if name in ['ripser','R-TDAstats','R-TDA'] else (1e-6 if name=='hera' and s['fn']=='wasserstein' else 1e-10)
 if s['fn']=='sinkhorn':ok=abs(ref[0]-got[0])<=1e-6*max(1,abs(ref[0])) and got[1]<=1e-6 and ref[1]<=1e-6
 else:ok=ref.shape==got.shape and np.allclose(ref,got,rtol=tol,atol=tol,equal_nan=False)
 return {'ok':bool(ok),'counts':[int(ref.size),int(got.size)],'tolerance':tol,'max_abs_error':float(np.max(np.abs(ref[np.isfinite(ref)]-got[np.isfinite(got)]))) if ref.shape==got.shape and np.array_equal(np.isfinite(ref),np.isfinite(got)) and np.isfinite(ref).any() else None}
def quiet():
 t=time.time();initial=subprocess.check_output(['uptime'],text=True).strip()
 while os.getloadavg()[0]>=6 and time.time()-t<1800:
  print('waiting for load <6:',os.getloadavg()[0],flush=True);time.sleep(30)
 return {'initial_uptime':initial,'uptime':subprocess.check_output(['uptime'],text=True).strip(),'wait_seconds':time.time()-t,'load':os.getloadavg(),'overloaded':os.getloadavg()[0]>=6}
rows=[]
meta={'kind':a.kind,'commit':subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),'machine':platform.platform(),'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),'threads':THREADS,'rounds':7,'warm_ms':200,'batch_ms':25,'smoke':a.smoke,'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
# A timing group is this library's selected suite; case-level loads are additionally recorded.
meta['load_gate']='checked before every function/size group'
for s in specs:
 gate={'skipped':'smoke validation only'} if a.smoke else quiet()
 sid=f"{s['fn']}_{s['n']}";path=TMP/(a.kind+'_'+sid+'.json');path.write_text(json.dumps(s));print(sid,flush=True)
 row={'gate':gate,'fn':s['fn'],'n':s['n'],'parameters':{k:v for k,v in s.items() if not isinstance(v,str) or k=='fn'},'inputs':{k:{'file':pathlib.Path(v).name,'sha256':hashlib.sha256(pathlib.Path(v).read_bytes()).hexdigest()} for k,v in s.items() if k!='fn' and isinstance(v,str)},'load_before':os.getloadavg(),'implementations':{}}
 live={};ref=None
 try:
  for name in workers(s):
   d={};row['implementations'][name]=d
   try:
    w=Worker(name,path);live[name]=w
    executable=pathlib.Path(command(name,path)[0]);d['driver_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest() if executable.is_file() else None
    first=w.call(1)
    if first['ms']>10000:raise TimeoutError('call exceeds 10 s')
    out=canonical(s,first['output'])
    if name=='wasm':ref=out
    d['agreement']=agree(s,ref,out,name);d['output_sha256']=hashlib.sha256(json.dumps(first['output']).encode()).hexdigest()
    if not d['agreement']['ok']:raise ValueError('output agreement failed; excluded from rankings')
    if a.smoke:d['validated']=True;w.close();del live[name];continue
    start=time.time();one=max(first['ms'],.1) if first['ms']<=0 else first['ms']
    while time.time()-start<.2:
     one=w.call(max(1,min(100000,int(25/max(one,.001)))) )['ms']
    d['batch']=max(1,min(100000,int(25/max(one,.001))));d['samples_ms']=[]
   except Exception as exc:
    d['error']=str(exc).replace(str(E),'<env>').replace(str(R),'<repo>')
    if name in live:live.pop(name).close()
  for round in range(0 if a.smoke else 7):
   for name in list(live)[::1 if round%2==0 else -1]:
    d=row['implementations'][name]
    try:d['samples_ms'].append(live[name].call(d['batch'])['ms'])
    except Exception as exc:d['error']=str(exc).replace(str(E),'<env>').replace(str(R),'<repo>');live.pop(name).close()
  for name in list(live):
   d=row['implementations'][name]
   try:
    d['agreement_after']=agree(s,ref,canonical(s,live[name].call(1)['output']),name)
    if not d['agreement_after']['ok']:d['error']='output changed after repeated calls'
   except Exception as exc:d['error']=str(exc).replace(str(E),'<env>')
  for name,d in row['implementations'].items():
   if d.get('samples_ms') and not d.get('error'):d['median_ms']=statistics.median(d['samples_ms'])
  for name,d in row['implementations'].items():
   if 'median_ms' not in d:continue
   d['ratios']={}
   for ours in ['wasm','native','geometry']:
    base=row['implementations'].get(ours,{}).get('median_ms')
    if base:d['ratios'][ours]=d['median_ms']/base
  row['wasm_native_ratio']=row['implementations'].get('wasm',{}).get('median_ms',0)/(row['implementations'].get('native',row['implementations'].get('geometry',{})).get('median_ms') or float('inf')) or None
 finally:
  for w in live.values():w.close()
 row['load_after']=os.getloadavg();rows.append(row)
 dest=H/'results'/(a.label+'.json');dest.write_text(json.dumps({'meta':meta,'rows':rows},indent=2,allow_nan=False)+'\n')
 print({k:v.get('median_ms',v.get('error','valid')) for k,v in row['implementations'].items()},flush=True)
