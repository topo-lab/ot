#!/usr/bin/env python3
"""Independent POT comparisons with convergence and fixed-budget diagnostics.

Debiased agreement is scoped to smooth histograms on small 1D supports and
the stated regularizations. A high-regularization drifting reference is kept
as an explicit unresolved case rather than silently dropped.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import ot


def generate():
    cases=[]
    for n in [3,5]:
        x=np.linspace(0,1,n); cost=(x[:,None]-x[None,:])**2
        for trial in range(4):
            rng=np.random.default_rng(20261004+10*n+trial)
            a=rng.random((n,3))+.5; a/=a.sum(axis=0)
            weights=np.array([.2,.3,.5])
            for reg in [.01,.05]:
                kwargs=dict(weights=weights,method='sinkhorn_log',log=True,warn=False)
                p,log=ot.bregman.barycenter_debiased(a,cost,reg,numItermax=10000,stopThr=1e-12,**kwargs)
                pp,ll=ot.bregman.barycenter_debiased(a,cost,reg,numItermax=20000,stopThr=1e-13,**kwargs)
                drift=float(np.max(np.abs(pp-p)))
                accepted=log['err'][-1]<1e-10 and drift<1e-8 and abs(p.sum()-1)<1e-8
                cases.append(dict(n=n,hists=a.T.ravel().tolist(),cost=cost.ravel().tolist(),weights=weights.tolist(),reg=reg,
                                  barycenter=pp.tolist(),reference_error=float(ll['err'][-1]),reference_drift=drift,
                                  reference_status='accepted' if accepted else 'unresolved convergence'))
    n=5; rng=np.random.default_rng(246); a=rng.random((n,3))+.5; a/=a.sum(axis=0)
    cost=(np.linspace(0,1,n)[:,None]-np.linspace(0,1,n)[None,:])**2
    p,log=ot.bregman.barycenter_debiased(a,cost,.5,weights=[.2,.3,.5],method='sinkhorn_log',numItermax=10000,stopThr=1e-12,log=True,warn=False)
    pp,ll=ot.bregman.barycenter_debiased(a,cost,.5,weights=[.2,.3,.5],method='sinkhorn_log',numItermax=20000,stopThr=1e-13,log=True,warn=False)
    stress=dict(n=n,hists=a.T.ravel().tolist(),cost=cost.ravel().tolist(),weights=[.2,.3,.5],reg=.5,
                reference_status='drifting; no accepted histogram oracle',reference_drift=float(np.max(np.abs(p-pp))),
                reference_budgets=[10000,20000])
    assert stress['reference_drift']>1e-3
    gw=[]
    for n in [2,3]:
        x=np.linspace(0,1,n); c=np.abs(x[:,None]-x[None,:]); w=np.full(n,1/n)
        starts=[('product',np.outer(w,w)),('diagonal',np.diag(w)),('reversed',np.fliplr(np.diag(w)))]
        for reg in [.05,.2]:
            for name,initial in starts:
                plan=ot.gromov.entropic_gromov_wasserstein(c,c,w,w,epsilon=reg,G0=initial,max_iter=10000,tol=1e-12,numItermax=100000,stopThr=1e-13)
                discrepancy=ot.gromov.gwloss(*ot.gromov.init_matrix(c,c,w,w,"square_loss"),plan)
                # Direct O(n^4) loss, independent of POT's tensor decomposition.
                loss=float(sum((c[i,k]-c[j,l])**2*plan[i,j]*plan[k,l] for i in range(n) for j in range(n) for k in range(n) for l in range(n)))
                assert abs(loss-discrepancy)<1e-10 and np.max(abs(plan.sum(axis=0)-w))<1e-10, (n,name,reg,loss,discrepancy)
                gw.append(dict(n=n,name=name,reg=reg,cost=c.ravel().tolist(),weights=w.tolist(),initial=initial.ravel().tolist(),plan=plan.ravel().tolist(),objective=loss))
    return dict(oracle='POT debiased log barycenter and entropic GW with shared initial plans',pot=ot.__version__,numpy=np.__version__,seed=20261004,
                barycenter_debiased=cases,barycenter_stress=stress,gromov=gw)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'test/fixtures/experimental.json')
    args=parser.parse_args(); args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(generate(),separators=(',',':'),allow_nan=False)+'\n')
    print(args.output)
