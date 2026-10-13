// Produce an approval artifact, then test its real installed exports. No
// registry/hosting writes, Git tags, releases or visibility changes occur.
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createHash } from 'node:crypto';

const args = process.argv.slice(2);
const root = resolve(args[0] ?? '.');
const outIndex = args.indexOf('--out');
const out = resolve(outIndex < 0 ? join(root, 'release') : args[outIndex + 1]);
const run = (cmd, argv, cwd = root) => execFileSync(cmd, argv, { cwd, encoding: 'utf8', maxBuffer: 1 << 24 });
const manifest = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
const tda = manifest.name === '@topolab/tda-wasm';
if (!tda && manifest.name !== '@topolab/ot-wasm') throw new Error('Expected a Topolab engine package.');
if (manifest.private !== true) throw new Error('Keep the source manifest private until publication approval.');
const preview = JSON.parse(run('npm', ['pack', '--dry-run', '--ignore-scripts', '--json']))[0];
const expected = tda ? ['dist/ladder/tda_ladder_bg.wasm', 'dist/tda.wasm'] : ['pkg/ot_wasm_bg.wasm'];
const binaries = preview.files.map((f) => f.path).filter((f) => f.endsWith('.wasm')).sort();
if (JSON.stringify(binaries) !== JSON.stringify(expected)) throw new Error(`Unexpected WASM files (${binaries}); rebuild in a clean checkout.`);
for (const file of ['LICENSE', 'THIRD_PARTY_LICENSES.md', 'README.md']) {
  if (!preview.files.some((f) => f.path === file)) throw new Error(`Package omits ${file}`);
}
const stage = mkdtempSync(join(tmpdir(), 'topolab-publication-stage-'));
for (const { path } of preview.files) {
  const dest = join(stage, path);
  mkdirSync(dirname(dest), { recursive: true });
  cpSync(join(root, path), dest);
}
// Only the approval archive is publishable; the repository remains private.
delete manifest.private;
delete manifest.scripts;
delete manifest.devDependencies;
manifest.publishConfig = { access: 'public' };
writeFileSync(join(stage, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
mkdirSync(out, { recursive: true });
const packed = JSON.parse(run('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', out], stage))[0];
const archive = join(out, packed.filename);
const consumer = mkdtempSync(join(tmpdir(), 'topolab-installed-consumer-'));
writeFileSync(join(consumer, 'package.json'), '{"private":true,"type":"module"}\n');
run('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', archive], consumer);
const check = tda
  ? `const d = api.ripsPersistence(api.pointCloud([[0,0],[1,0],[0,1]]), {maxDim:1,maxEdgeLength:2}); if(d.pairs[0].length !== 6) throw new Error('Rips smoke failed'); const {mapper}=await import('${manifest.name}/mapper'); if(typeof mapper!=='function') throw new Error('Mapper export missing'); await import('${manifest.name}/ladder');`
  : `const r=api.emd([0.5,0.5],[0.5,0.5],[0,1,1,0]); if(r.cost!==0 || !api.emdVerify([0.5,0.5],[0.5,0.5],[0,1,1,0],r).ok) throw new Error('EMD smoke failed'); await import('${manifest.name}/experimental');`;
const source = `import {readFile} from 'node:fs/promises'; import * as api from '${manifest.name}'; await api.load(await readFile(new URL(import.meta.resolve('${manifest.name}/${tda ? 'tda' : 'ot'}.wasm')))); if(api.version()!==${JSON.stringify(manifest.version)}) throw new Error('Version mismatch'); ${check} api.unload();`;
writeFileSync(join(consumer, 'worker.mjs'), source);
writeFileSync(join(consumer, 'smoke.mjs'), source + `\nimport {Worker} from 'node:worker_threads'; await new Promise((resolve,reject)=>{const w=new Worker(new URL('./worker.mjs',import.meta.url)); w.on('error',reject);w.on('exit',code=>code===0?resolve():reject(new Error('Worker failed '+code)));});\n`);
run(process.execPath, ['smoke.mjs'], consumer);
const sha256 = createHash('sha256').update(readFileSync(archive)).digest('hex');
const evidence = { package: manifest.name, version: manifest.version, commit: run('git', ['rev-parse', 'HEAD']).trim(), archive: packed.filename, sha256, wasm: binaries, installedNode: true, installedWorker: true, uploaded: false };
writeFileSync(join(out, packed.filename + '.json'), JSON.stringify(evidence, null, 2) + '\n');
console.log(JSON.stringify(evidence, null, 2));
