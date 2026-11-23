// Produce an approval artifact, then test its real installed exports. No
// registry/hosting writes, Git tags, releases or visibility changes occur.
//
// The archive's README.md is the package root's README.npm.md when that file
// exists (the short README of the npm page; the long README.md stays in the
// repository), and the archive carries no docs/*.md: the documentation is the
// docs site. README.npm.md may hold absolute links only, because npm renders a
// relative link against a repository that the package does not declare.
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
const tda = manifest.name === '@topolab/tda';
if (!tda && manifest.name !== '@topolab/ot') throw new Error('Expected a topolab engine package.');
if (manifest.private !== true) throw new Error('Keep the source manifest private until publication approval.');
const preview = JSON.parse(run('npm', ['pack', '--dry-run', '--ignore-scripts', '--json']))[0];
const expected = tda ? ['dist/ladder/tda_ladder_bg.wasm', 'dist/tda.wasm'] : ['pkg/ot_wasm_bg.wasm'];
const binaries = preview.files.map((f) => f.path).filter((f) => f.endsWith('.wasm')).sort();
if (JSON.stringify(binaries) !== JSON.stringify(expected)) throw new Error(`Unexpected WASM files (${binaries}); rebuild in a clean checkout.`);
for (const file of ['LICENSE', 'THIRD_PARTY_LICENSES.md', 'README.md']) {
  if (!preview.files.some((f) => f.path === file)) throw new Error(`Package omits ${file}`);
}
const SHORT_README = 'README.npm.md';
const shortReadme = existsSync(join(root, SHORT_README)) ? readFileSync(join(root, SHORT_README), 'utf8') : null;
if (shortReadme !== null) {
  const relative = shortReadme.split('\n').flatMap((line, i) => (/\]\((?!http|#|mailto:)/.test(line) ? [`${SHORT_README}:${i + 1}: ${line.trim()}`] : []));
  if (relative.length) throw new Error(`${SHORT_README} has a relative link; every link must be absolute:\n${relative.join('\n')}`);
}
/** Files of the package root that the archive leaves out. */
const unpublished = (path) => path === SHORT_README || /^docs\/.*\.md$/i.test(path);
const stage = mkdtempSync(join(tmpdir(), 'topolab-publication-stage-'));
for (const { path } of preview.files) {
  if (unpublished(path)) continue;
  const dest = join(stage, path);
  mkdirSync(dirname(dest), { recursive: true });
  cpSync(join(root, path), dest);
}
if (shortReadme !== null) writeFileSync(join(stage, 'README.md'), shortReadme);
// Only the approval archive is publishable; the repository remains private.
delete manifest.private;
delete manifest.scripts;
delete manifest.devDependencies;
if (Array.isArray(manifest.files)) manifest.files = manifest.files.filter((entry) => !unpublished(entry));
manifest.publishConfig = { access: 'public' };
writeFileSync(join(stage, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
mkdirSync(out, { recursive: true });
const packed = JSON.parse(run('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', out], stage))[0];
const archive = join(out, packed.filename);
const leftIn = packed.files.map((f) => f.path).filter(unpublished);
if (leftIn.length) throw new Error(`The archive still contains ${leftIn.join(', ')}.`);
const consumer = mkdtempSync(join(tmpdir(), 'topolab-installed-consumer-'));
writeFileSync(join(consumer, 'package.json'), '{"private":true,"type":"module"}\n');
run('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', archive], consumer);
const installed = join(consumer, 'node_modules', ...manifest.name.split('/'));
if (shortReadme !== null && readFileSync(join(installed, 'README.md'), 'utf8') !== shortReadme) throw new Error(`The installed README.md is not ${SHORT_README}.`);
if (existsSync(join(installed, SHORT_README))) throw new Error(`The installed package still contains ${SHORT_README}.`);
const check = tda
  ? `const d = api.ripsPersistence(api.pointCloud([[0,0],[1,0],[0,1]]), {maxDim:1,maxEdgeLength:2}); if(d.pairs[0].length !== 6) throw new Error('Rips smoke failed'); await import('${manifest.name}/ladder');`
  : `const r=api.emd([0.5,0.5],[0.5,0.5],[0,1,1,0]); if(r.cost!==0 || !api.emdVerify([0.5,0.5],[0.5,0.5],[0,1,1,0],r).ok) throw new Error('EMD smoke failed'); await import('${manifest.name}/experimental');`;
const source = `import {readFile} from 'node:fs/promises'; import * as api from '${manifest.name}'; await api.load(await readFile(new URL(import.meta.resolve('${manifest.name}/${tda ? 'tda' : 'ot'}.wasm')))); if(api.version()!==${JSON.stringify(manifest.version)}) throw new Error('Version mismatch'); ${check} api.unload();`;
writeFileSync(join(consumer, 'worker.mjs'), source);
writeFileSync(join(consumer, 'smoke.mjs'), source + `\nimport {Worker} from 'node:worker_threads'; await new Promise((resolve,reject)=>{const w=new Worker(new URL('./worker.mjs',import.meta.url)); w.on('error',reject);w.on('exit',code=>code===0?resolve():reject(new Error('Worker failed '+code)));});\n`);
run(process.execPath, ['smoke.mjs'], consumer);
const sha256 = createHash('sha256').update(readFileSync(archive)).digest('hex');
const evidence = { package: manifest.name, version: manifest.version, commit: run('git', ['rev-parse', 'HEAD']).trim(), archive: packed.filename, sha256, files: packed.files.length, readme: shortReadme === null ? 'README.md' : SHORT_README, wasm: binaries, installedNode: true, installedWorker: true, uploaded: false };
writeFileSync(join(out, packed.filename + '.json'), JSON.stringify(evidence, null, 2) + '\n');
console.log(JSON.stringify(evidence, null, 2));
