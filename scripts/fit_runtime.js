// Only evaluated on refusal. Sizes describe a fresh instance with retained
// handles discarded; this is an estimate, never an admission check.
const __oomPhases = ['allocator','edge list','adjacency matrix','edge collapse',
    'coboundary columns','Delaunay triangulation','filtration','boundary matrix',
    'cubical cells','cost matrix','transport plan','transport solver',
    'sorted samples','projections','directions','result','input validation',
    'geometric neighborhoods','zigzag interval state','volume optimization',
    'representation grid','ladder matrices','mapper cover','catalogue'];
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
    if(fn==='ripsPersistence' && (p.maxDim??1)<=1 && (p.maxEdgeLength===Infinity) && p.coeff===2) {
        n=i.points??i.rows;
        // Infinity bounds edges by n*(n-1)/2; the enclosing-radius shortcut
        // can remove some. Radix staging and reduction also occupy memory.
        working=x=>(i.rows?56:48)*x*x+8*(i.dimension??0)*x;
        unit='points';law='Rips edge storage O(n^2), at most n*(n-1)/2 edges; same maxDim<=1, Infinity and coeff=2. Reduction is data dependent.';
        if(p.maxDim===1&&((i.dimension===3)||i.rows)) reference={report:42,size:i.rows?4096:8192,limitBytes:2147483648,unit:'points',parameters:'uniform unit-cube cloud, maxDim=1, Infinity, coeff=2; dense Euclidean matrix when applicable'};
    } else if((fn==='cubicalComplex'||fn==='cubicalPersistence') && i.shape?.length>=1 && i.shape.length<=3 && (fn==='cubicalComplex'||p.coeff===2)) {
        const d=i.shape.length; n=i.cells;degree=1;
        working=x=>32*3**d*x;
        unit='grid cells';law='Cubical cell count O(3^d * voxels), fixed dimension and aspect ratio, coeff=2. Reduction fill depends on values; conservative structural model.';
        if(fn==='cubicalPersistence'&&p.construction!=='V'&&d>=2&&i.shape.every(x=>x===i.shape[0])) reference={report:42,size:(d===2?4096**2:128**3),limitBytes:2147483648,unit:'grid cells',parameters:'uniform values, construction T, coeff=2, equal grid sides'};
    } else if(fn==='ripsComplex' && p.maxEdgeLength===Infinity && p.maxDim>=0 && p.maxDim<=3) {
        n=i.points??i.rows;degree=Math.max(i.rows?2:1,p.maxDim+1);
        working=x=>{let cells=0,choose=1;for(let k=1;k<=p.maxDim+1;k++){choose*=Math.max(0,x-k+1)/k;cells+=choose;}return 64*cells+(i.rows?8*x*x:8*x*(i.dimension??1));};
        unit='points';law='Full Rips complex bounded by sum(k=1..maxDim+1) binomial(n,k) simplices, plus graph and input, at Infinity; fixed maxDim<=3.';
    } else if(fn==='diagramWasserstein' && i.n>0 && i.m>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=x=>(x+1)*(ratio*x+1)>16777216?Infinity:64*(x+1)*(ratio*x+1)+512*(1+ratio)*x;
        unit='pairs per source diagram';law='Diagram Wasserstein O((n+1)*(m+1)), finite-pair counts bounded by total pairs, fixed ratio; includes cost matrix, diagonal node and simplex scratch. Existing 16777216-entry cap still applies.';
        if(n===m&&p.order===2&&p.internal_p===Infinity) reference={report:42,size:2048,limitBytes:2147483648,unit:'pairs per diagram',parameters:'finite uniform births/lifetimes, order=2, internalP=Infinity'};
    } else if(fn==='persistenceLandscape' && i.gridPoints>0 && p.first>=1 && p.last>=p.first) {
        n=i.gridPoints;degree=1;
        working=x=>8*x*(p.last-p.first+1+2*Math.min(p.last,16)+8)+64*i.pairElements;
        unit='grid points';law='Landscape memory O(gridPoints*levels+pairs), fixed first/last levels and same pairs. Includes output, per-grid work and sort buffers.';
    } else if(fn==='persistenceImage' && i.shape?.every(x=>x>0)) {
        n=i.cells;degree=1;
        working=x=>32*x+64*i.pairElements;
        unit='pixels';law='Persistence image memory O(rows*cols+pairs), fixed aspect ratio and same pairs. Output and per-axis work; double output allowance.';
    } else if(fn==='pairwiseCost' && i.n>0 && i.m>0 && i.dimension>0) {
        n=i.n;m=i.m;const ratio=m/n,d=i.dimension;
        working=x=>8*ratio*x*x+8*x*(d*(1+2*ratio)+ratio);
        law='Pairwise cost matrix 8*n*m bytes plus 8*(d*n+2*d*m+m) input/transpose/row bytes; fixed dimension and aspect ratio.';
    } else if(['emd','emdVerify','sinkhorn','sinkhornPlan','sinkhornUnbalanced','sinkhornDivergence','gromovWasserstein','barycenter'].includes(fn) && i.n>0 && i.m>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=fn==='gromovWasserstein' ? x=>128*(1+ratio+ratio*ratio)*x*x+512*(1+ratio)*x
            :fn==='barycenter' ? x=>64*x*x+64*x*i.m
            :fn==='sinkhornDivergence' ? x=>32*(1+ratio+ratio*ratio)*x*x+512*(1+ratio)*x
            :x=>(fn==='sinkhornPlan'?24:64)*ratio*x*x+512*(1+ratio)*x;
        law=fn==='barycenter' ? 'Barycenter O(n^2+n*k), fixed number k of histograms; cost, kernel and scaling buffers.'
            :fn==='gromovWasserstein' ? 'Gromov-Wasserstein O(n^2+m^2+n*m), fixed support ratio; costs, gradients and plans.'
            :fn==='sinkhornDivergence' ? 'Sinkhorn divergence O(n*m+n^2+m^2), fixed support ratio; three cost matrices.'
            :'Dense OT O(n*m+n+m), fixed support ratio; cost, solver scratch and transport plan. Conservative full-working-set allowance.';
        unit=fn==='barycenter'?'support points':'source points';
        if(((fn==='emd'&&p.maxPivots===0)||(fn==='sinkhorn'&&p.method===0&&p.reg===0.1&&p.maxIter===10000&&p.tol===0.000001&&p.epsilonScaling===0.5)) && n===m)
            reference={report:42,size:8192,limitBytes:4294967296,unit:'points per side',parameters:'uniform unit-square squared-Euclidean costs and masses; default EMD or log Sinkhorn reg=0.1, tol=1e-6, maxIter=10000, epsilonScaling=0.5'};
    } else if((fn==='wasserstein1d'||fn==='slicedWasserstein') && i.n>0 && i.m>0) {
        n=i.n;m=i.m;degree=1;const ratio=m/n,d=i.dimension??1;
        working=x=>64*(1+ratio)*x+8*d*(1+ratio)*x+(fn==='slicedWasserstein'?16*(1+ratio)*x+8*(i.projectionElements??0):0);
        unit='source samples';law='Sorting memory O(n+m) (time O((n+m) log(n+m))); input copies, keyed sort buffers, index permutations'+(fn==='slicedWasserstein'?', projections O(d*(n+m)+directions*d), processed one direction at a time.':'.');
        if(n===m && ((fn==='wasserstein1d'&&p.p===1)||(fn==='slicedWasserstein'&&d===2&&p.p===2&&i.projectionElements===8)))
            reference={report:42,size:fn==='wasserstein1d'?67108864:33554432,limitBytes:4294967296,unit:'samples per side',parameters:fn==='wasserstein1d'?'uniform unit-interval samples, p=1':'uniform unit-square clouds, p=2, four axis directions'};
    } else if(fn==='randomDirections' && i.rows>0 && i.dimension>0) {
        n=i.rows;degree=1;working=x=>16*i.dimension*x+64*i.dimension;
        unit='directions';law='Direction buffer O(rows*d), fixed dimension; output and scratch.';
    } else if(fn==='GpuMatmul' && i.n>0 && i.m>0 && p.k>0) {
        n=i.n;m=i.m;const ratio=m/n;
        working=x=>4*(ratio*x*x+p.k*(1+ratio)*x);
        unit='matrix rows';law='f32 matrix multiply memory 4*(n*m+k*(n+m)), fixed inner dimension k and output aspect ratio.';
    }
    if(!working || !(n>0) || !Number.isFinite(r) || !(r>0)) {
        details.estimateMethod='Omitted: data-dependent output size or reduction fill, or missing input dimensions, prevent an honest whole-input estimate. Input-copy and result-copy ceilings alone do not predict pipeline capacity.';
        return;
    }
    // Invert both the full working-set model and the failed structure's
    // measured pressure under its known degree. Round down, never up.
    const structural=n*Math.min(1,(budget/Math.max(pressure,1))**(1/degree), (limits/r)**(1/degree));
    let lo=0,hi=Math.min(n,structural);
    for(let k=0;k<48;k++) {const mid=(lo+hi)/2;if(working(mid)<=budget)lo=mid;else hi=mid;}
    let fit=Math.floor(lo);
    if(reference) {
        // Cross-check against the same-parameter report-42 doubling ladder.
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
    details.estimateMethod=law+' Invert requestedBytes and committedBytes pressure with growth degree '+degree+'; take the smaller of that and the full working-set model using 50% of fresh-instance headroom, bounded by the single-buffer ceiling'+(reference?' and cross-checked against report 42 at the stated parameters':'')+'. Round down. Discard retained handles first; fragmentation, data-dependent fill and later stages can reduce capacity. Estimate, not a guarantee.';
}
