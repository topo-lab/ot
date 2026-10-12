# Protocol and failure checklist

Before implementing drivers: reject mismatched parameters, precision, diagram multiplicities,
essential bars, filtration conventions, or OT accuracy; never rank a failed check.
Exclude process startup, JIT, parsing and file IO. Do not reuse a mutated reduction state.
Consume every result, include construction and result allocation, and record native output
materialization differences. Warm for at least 200 ms; batch short calls to about 25 ms;
alternate implementation order for seven rounds; enforce a 10-second call budget.
Wait for load <6 before each group, up to 30 minutes; record uptime, wait and overload.
Pin numerical thread variables; record uncontrollable runtime helper threads.
No source from external benchmark libraries is vendored. Dependencies live in CROSS_ENV.
Failed/unimplemented comparators remain explicit coverage gaps. No inference from old Python timings.
