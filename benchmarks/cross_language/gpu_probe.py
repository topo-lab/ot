#!/usr/bin/env python3
"""MPS capability and matched-accuracy probe; no performance claim on failed checks."""
import argparse,json,os,pathlib,subprocess,time
p=argparse.ArgumentParser();p.add_argument('--env',required=True,type=pathlib.Path);a=p.parse_args();E=a.env.resolve();H=pathlib.Path(__file__).resolve().parent
os.environ.update({k:'1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']});os.environ['KEOPS_CACHE_FOLDER']=str(E/'cache/keops')
import numpy as np
import torch,geomloss,pykeops
info={'torch':torch.__version__,'geomloss':geomloss.__version__,'pykeops':pykeops.__version__,'mps':torch.backends.mps.is_available(),'cuda':torch.cuda.is_available(),'backend':'tensorized','timed':False,'rows':[],'notes':['KeOps GPU backend is CUDA, not MPS. Online MPS probe exited with signal 11 after reporting CPU-only fallback.','Tensorized GeomLoss can run on MPS; CPU and MPS objectives/accuracy must be checked before ranking.']}
D=E/'ot-build/benchmarks/python_comparison/data_sweep'
for n in [8,128,2048]:
 x=np.fromfile(D/f'gpu_x_{n}.bin',dtype='<f8').reshape(n,2);y=np.fromfile(D/f'gpu_y_{n}.bin',dtype='<f8').reshape(n,2)
 C=((x[:,None,:]-y[None,:,:])**2).sum(-1);C.tofile(E/f'gpu-cost-{n}.bin')
 spec={'fn':'sinkhorn','n':n,'x':str(E/f'gpu-cost-{n}.bin')};(E/'gpu-spec.json').write_text(json.dumps(spec))
 # CPU uses reg=.05 as in the existing CPU Sinkhorn sample. GeomLoss's
 # p=2 ground cost is half the squared distance: double its potentials and
 # use half the regularization, producing the same squared-cost problem.
 ref=json.loads(subprocess.run([str(E/'bin/native'),str(E/'gpu-spec.json')],input='1\n',text=True,capture_output=True,check=True).stdout)['output']
 X=torch.tensor(x,dtype=torch.float32,device='mps');Y=torch.tensor(y,dtype=torch.float32,device='mps');M=torch.tensor(C,dtype=torch.float32,device='mps')
 row={'n':n,'regularization':.05,'cpu_cost':ref[0],'cpu_marginal_l1':ref[1],'attempts':[]}
 for scaling in [.5,.9,.99]:
  try:
   loss=geomloss.SamplesLoss('sinkhorn',p=2,blur=np.sqrt(.025),debias=False,potentials=True,scaling=scaling,backend='tensorized')
   f,g=loss(X,Y);plan=torch.exp((2*f.reshape(-1,1)+2*g.reshape(1,-1)-M)/.05)/(n*n);torch.mps.synchronize()
   plan=plan.cpu().numpy().astype('float64');err=max(abs(plan.sum(0)-1/n).sum(),abs(plan.sum(1)-1/n).sum());cost=float((plan*C).sum())
   row['attempts'].append({'scaling':scaling,'cost':cost,'marginal_l1':float(err),'agrees':bool(err<=1e-4 and abs(cost-ref[0])<=1e-4)})
   if row['attempts'][-1]['agrees']:break
  except Exception as exc:row['attempts'].append({'scaling':scaling,'error':str(exc)})
 info['rows'].append(row)
 (H/'results/gpu-probe.json').write_text(json.dumps(info,indent=2)+'\n')
 print(json.dumps(row),flush=True)
