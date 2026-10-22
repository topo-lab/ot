#!/usr/bin/env python3
import collections,json,pathlib
H=pathlib.Path(__file__).resolve().parent
j=json.loads((H/'results/cross-language.json').read_text());rows=j['rows']
lines=['| Function | Size | Comparator | ms | vs wasm × | vs native × |','|---|---:|---|---:|---:|---:|']
for r in rows:
 for name,v in r['implementations'].items():
  if 'median_ms' in v:
   ratios=v['ratios'];native=ratios.get('native',ratios.get('geometry'))
   fmt=lambda x:f'{x:.3g}' if x is not None else '—'
   lines.append(f"| {r['fn']} | {r['n']} | {name} | {v['median_ms']:.6g} | {fmt(ratios.get('wasm'))} | {fmt(native)} |")
  else:lines.append(f"| {r['fn']} | {r['n']} | {name} | excluded: {v.get('error','no measurement')} | — | — |")
lines+=['','Ratios = comparator / ours. Above one favors Topolab. Native and wasm are distinct columns.','',f"Build: `{j['meta']['commit']}`. Machine: {j['meta']['cpu']}, {j['meta']['machine']}.",'','| Function | Size | wasm/native | Start load | Gate wait (s) | Overloaded |','|---|---:|---:|---:|---:|---|']
for r in rows:lines.append(f"| {r['fn']} | {r['n']} | {r['wasm_native_ratio'] or 0:.3g} | {r['load_before'][0]:.2f} | {r['gate']['wait_seconds']:.1f} | {r['gate']['overloaded']} |")
losses=[(r['fn'],r['n'],k,v['ratios']['wasm']) for r in rows for k,v in r['implementations'].items() if k not in ['wasm','native','geometry'] and v.get('ratios',{}).get('wasm',1)<1]
lines+=['','Checked losses against wasm: '+('; '.join(f'{f} n={n}: {k} ({x:.3g}×)' for f,n,k,x in losses) or 'none in this sample')+'.','','See [README](README.md) for input scope, tolerances, timer boundaries, thread limitations and excluded exports. Causes of speed differences are unexplained. This is a sampled single-machine experiment, not a blanket package ranking.']
BANNER='# Cross-language comparison: results\n\n'+"> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest\n> measured configuration of every other package, and not independently reviewed. It is history, not a current\n> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README\n> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.\n"+'\n'
(H/'REPORT.md').write_text(BANNER+'\n'.join(lines)+'\n')
