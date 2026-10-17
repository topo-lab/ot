# pot: disagreements

Engine code is unchanged. Inputs and both complete outputs are in the linked JSON.
Tests pin `ours` only for the named cases, at the original comparison tolerance,
and check the recorded convergence status exactly.

## sinkhorn-ff7b6eff7ad15241

Input, upstream `expected`, current `ours`, and diagnostics: [sinkhorn-ff7b6eff7ad15241.json](sinkhorn-ff7b6eff7ad15241.json).

100-bin Gaussians, squared index distance, regularization 1e-05.
POT cost 0.0; ours 99.73176116236776.
Exact-rational two-marginal L1 errors: POT 0.76463300141, ours 0.020161049403.

Jensen's inequality gives a normalized feasible cost at least 99.26292318:
the square of the difference of the two means. The exact rational bound is
recorded in the JSON. POT's zero cost fails this bound and is not a feasible
solution. Its underflowed plan stays on the diagonal and cannot move the
unequal Gaussian marginals. Our plan is much nearer feasibility but still
has a residual above 0.02 and reports `converged: false`. Neither output
is an accepted solution at the requested tolerance. No optimum is claimed.
The upstream reference remains explicitly unresolved.

## debiased-e71a6affb9a4abc7

Input, upstream `expected`, current `ours`, and diagnostics: [debiased-e71a6affb9a4abc7.json](debiased-e71a6affb9a4abc7.json).

100-bin fixed-support debiased barycenter, regularization 0.01.
Maximum histogram difference: 0.00010064077564, beyond 1e-7.
Both complete histograms are in the JSON. Our 100,000-step solve reports
`converged: false`. POT stops before its 20,000-step budget; repeating with
a 40,000-step maximum returns the same histogram, but this only tests its
stopping rule, not independent optimality.

An independent first-order check solves each histogram-to-candidate OT
problem and the candidate self-OT problem to 1e-13, then evaluates
the weighted target potentials minus half the two self potentials.
For a positive constrained optimum this gradient must be constant.
POT gradient span: 6.12773538164e-06; ours: 7.48719278937e-07.
Weighted gradient RMS: POT 2.55985957945e-09; ours 6.30914765579e-10.
Largest inner marginal error: 6.85700440949e-14.
The current histogram is closer to this necessary stationary condition;
neither is certified as the mathematical minimizer. The flat debiased
objective makes histogram accuracy much harder than these residuals suggest.
It would be incorrect to declare POT's histogram ground truth or mark our
exhausted result converged. This experimental disagreement remains unresolved.

## debiased-ae7ce272e624a095

Input, upstream `expected`, current `ours`, and diagnostics: [debiased-ae7ce272e624a095.json](debiased-ae7ce272e624a095.json).

100-bin fixed-support debiased barycenter, regularization 0.1.
Maximum histogram difference: 7.00612495599e-05, beyond 1e-7.
Both complete histograms are in the JSON. Our 100,000-step solve reports
`converged: false`. POT stops before its 20,000-step budget; repeating with
a 40,000-step maximum returns the same histogram, but this only tests its
stopping rule, not independent optimality.

An independent first-order check solves each histogram-to-candidate OT
problem and the candidate self-OT problem to 1e-13, then evaluates
the weighted target potentials minus half the two self potentials.
For a positive constrained optimum this gradient must be constant.
POT gradient span: 2.15405861943e-05; ours: 2.24111121905e-06.
Weighted gradient RMS: POT 5.20937269198e-08; ours 1.39655838295e-09.
Largest inner marginal error: 1.45503994067e-15.
The current histogram is closer to this necessary stationary condition;
neither is certified as the mathematical minimizer. The flat debiased
objective makes histogram accuracy much harder than these residuals suggest.
It would be incorrect to declare POT's histogram ground truth or mark our
exhausted result converged. This experimental disagreement remains unresolved.

## gromov-001efb8b452e71c1

Input, upstream `expected`, current `ours`, and diagnostics: [gromov-001efb8b452e71c1.json](gromov-001efb8b452e71c1.json).

10-point symmetric square-loss entropic GW, product initial plan,
regularization 0.01.
POT quadratic objective 0.0023346523992901695; ours 0.0023346527117058175.
Maximum plan difference 1.45756996676e-08.
Exact-rational marginal L1 error: POT 1.1454399381e-07; ours 4.50186930461e-10.
POT's inner solve warns and fails the 1e-8 reference acceptance threshold.
Our plan is more feasible at this budget, but the stricter requested
inner/outer certification is not met and `converged` is false.
GW is nonconvex; neither this local plan nor POT's is certified globally
optimal. This is an unresolved reference/convergence case, not evidence
that the mathematical definitions differ.
