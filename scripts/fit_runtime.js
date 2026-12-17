// Only evaluated on refusal. Sizes describe a fresh instance with retained
// handles discarded; this is an estimate, never an admission check.
// The phases the Rust code sets (memory_phase::set, oom::enter); 0 and an
// unset phase read as the allocator.
const __oomPhases = {9:'cost matrix', 10:'transport plan', 11:'transport solver',
    12:'sorted samples', 13:'projections', 14:'directions', 15:'result', 16:'matrix product'};
function __oomSize(bytes) {
    const units=['bytes','KiB','MiB','GiB'];
    let u=0; while(bytes>=1024 && u<3) {bytes/=1024;u++;}
    return bytes.toFixed(2)+' '+units[u];
}
function __oomEstimate(details) {
    const {function:fn,input:i,parameters:p,requestedBytes:r}=details;
    const headroom=Math.max(0,details.limitBytes-__oomInitialBytes);
    // Committed pages are NOT live usage. Their sum with the failed request
    // is a conservative pressure observation, not an exact peak calculation.
    const pressure=details.memoryBytes+r;
    const budget=0.5*headroom;
    const limits=details.allocationLimitBytes;
    let n,m,degree=2,working,unit='points per side',law,reference;
    if(fn==='diagramWasserstein' && i.n>0 && i.m>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=x=>(x+1)*(ratio*x+1)>16777216?Infinity:64*(x+1)*(ratio*x+1)+512*(1+ratio)*x;
        unit='pairs per source diagram';law='Diagram Wasserstein O((n+1)*(m+1)), finite-pair counts bounded by total pairs, fixed ratio; includes cost matrix, diagonal node and simplex scratch. Existing 16777216-entry cap still applies.';
        if(n===m&&p.order===2&&p.internalP===Infinity) reference={size:2048,limitBytes:2147483648,unit:'pairs per diagram',parameters:'finite uniform birth-death pairs, order=2, internalP=Infinity'};
    } else if(fn==='pairwiseCost' && i.n>0 && i.m>0 && i.dimension>0) {
        n=i.n;m=i.m;const ratio=m/n,d=i.dimension;
        working=x=>8*ratio*x*x+8*x*(d*(1+2*ratio)+ratio);
        law='Pairwise cost matrix 8*n*m bytes plus 8*(d*n+2*d*m+m) input/transpose/row bytes; fixed dimension and aspect ratio.';
    } else if(['emd','emdVerify','sinkhorn','sinkhornPlan','sinkhornUnbalanced','sinkhornDivergence','entropicGromovWasserstein','barycenter'].includes(fn) && i.n>0 && i.m>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=fn==='entropicGromovWasserstein' ? x=>128*(1+ratio+ratio*ratio)*x*x+512*(1+ratio)*x
            :fn==='barycenter' ? x=>64*x*x+64*x*i.m
            :fn==='sinkhornDivergence' ? x=>32*(1+ratio+ratio*ratio)*x*x+512*(1+ratio)*x
            :x=>(fn==='sinkhornPlan'?24:64)*ratio*x*x+512*(1+ratio)*x;
        law=fn==='barycenter' ? 'Barycenter O(n^2+n*k), fixed number k of histograms; cost, kernel and scaling buffers.'
            :fn==='entropicGromovWasserstein' ? 'Gromov-Wasserstein O(n^2+m^2+n*m), fixed support ratio; costs, gradients and plans.'
            :fn==='sinkhornDivergence' ? 'Sinkhorn divergence O(n*m+n^2+m^2), fixed support ratio; three cost matrices.'
            :'Dense OT O(n*m+n+m), fixed support ratio; cost, solver scratch and transport plan. Conservative full-working-set allowance.';
        unit=fn==='barycenter'?'support points':'source points';
        if(((fn==='emd'&&p.maxPivots===0)||(fn==='sinkhorn'&&p.method==='sinkhornStabilized'&&p.overrelaxation===true&&p.reg===0.1&&p.maxIter===10000&&p.tol===0.000001&&p.epsilonScaling===0.5)) && n===m)
            reference={size:8192,limitBytes:4294967296,unit:'points per side',parameters:'uniform unit-square squared-Euclidean costs and masses; default EMD or stabilized Sinkhorn reg=0.1, tol=1e-6, maxIter=10000, epsilonScaling=0.5'};
    } else if((fn==='wasserstein1d'||fn==='slicedWasserstein') && i.n>0 && i.m>0) {
        n=i.n;m=i.m;degree=1;const ratio=m/n,d=i.dimension??1;
        working=x=>64*(1+ratio)*x+8*d*(1+ratio)*x+(fn==='slicedWasserstein'?16*(1+ratio)*x+8*(i.projectionElements??0):0);
        unit='source samples';law='Sorting memory O(n+m) (time O((n+m) log(n+m))); input copies, keyed sort buffers, index permutations'+(fn==='slicedWasserstein'?', projections O(d*(n+m)+directions*d), processed one direction at a time.':'.');
        if(n===m && ((fn==='wasserstein1d'&&p.p===1)||(fn==='slicedWasserstein'&&d===2&&p.p===2&&i.projectionElements===8)))
            reference={size:fn==='wasserstein1d'?67108864:33554432,limitBytes:4294967296,unit:'samples per side',parameters:fn==='wasserstein1d'?'uniform unit-interval samples, p=1':'uniform unit-square clouds, p=2, four axis directions'};
    } else if(fn==='randomDirections' && i.rows>0 && i.dimension>0) {
        n=i.rows;degree=1;working=x=>16*i.dimension*x+64*i.dimension;
        unit='directions';law='Direction buffer O(rows*d), fixed dimension; output and scratch.';
    } else if(fn==='GpuMatmul' && i.n>0 && i.m>0 && p.k>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=x=>4*(ratio*x*x+p.k*(1+ratio)*x);
        unit='matrix rows';law='f32 matrix multiply memory 4*(n*m+k*(n+m)), fixed inner dimension k and output aspect ratio.';
    }
    if(!working || !(n>0) || !Number.isFinite(r) || !(r>0)) {
        details.estimateMethod='Omitted: data-dependent output size or reduction fill, or missing input dimensions, prevent a whole-input estimate. Input-copy and result-copy ceilings alone do not predict pipeline capacity.';
        return;
    }
    // Invert both the full working-set model and the failed structure's
    // measured pressure under its known degree. Round down, never up.
    const structural=n*Math.min(1,(budget/Math.max(pressure,1))**(1/degree), (limits/r)**(1/degree));
    let lo=0,hi=Math.min(n,structural);
    for(let k=0;k<48;k++) {const mid=(lo+hi)/2;if(working(mid)<=budget)lo=mid;else hi=mid;}
    let fit=Math.floor(lo);
    if(reference) {
        // Cross-check against the measured doubling ladder at the same parameters.
        // A measured largest success is a conservative ceiling, not the true
        // maximum. Scaling that reference is still only a model at 64 MiB.
        fit=Math.min(fit,Math.floor(reference.size*(details.limitBytes/reference.limitBytes)**(1/degree)));
        details.capacityReference=reference;
    }
    if(fit<1) {details.estimateMethod=law+' Omitted: fixed inputs or the modeled working set leave no positive retry size.';return;}
    if(i.shape) {
        const factor=(fit/n)**(1/i.shape.length);
        const shape=i.shape.map(x=>Math.max(1,Math.floor(x*factor)));
        fit=shape.reduce((a,b)=>a*b,1);details.estimatedInputShape=shape;
    } else if(m && fn!=='barycenter') details.estimatedInputShape=[fit,Math.floor(fit*m/n)];
    if(fit<1 || (details.estimatedInputShape?.some(x=>x<1))) return;
    details.estimatedMaxInput=fit;
    details.estimateUnit=unit;
    details.estimateMethod=law+' Invert requestedBytes and committedBytes pressure with growth degree '+degree+'; take the smaller of that and the full working-set model using 50% of fresh-instance headroom, bounded by the single-buffer ceiling'+(reference?' and cross-checked against a measured capacity run at the stated parameters':'')+'. Round down. Discard retained handles first; fragmentation, data-dependent fill and later stages can reduce capacity. Estimate, not a guarantee.';
}
