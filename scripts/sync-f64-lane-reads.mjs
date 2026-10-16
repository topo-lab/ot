#!/usr/bin/env node
/**
 * scripts/f64_lane_reads.mjs (the build's rewrite of every f64x2 lane read,
 * for Rosetta for Linux) and its test probe
 * packages/ot-wasm/test/fixtures/rosetta_probe.mjs are verbatim copies of
 * @topolab/tda-wasm's scripts/f64_lane_reads.mjs and
 * test/fixtures/rosetta_probe.mjs, which own them; copied rather than
 * depended on, like crates/musl-math (scripts/sync-musl-math.mjs).
 * scripts/f64_lane_reads.UPSTREAM.json records the tda-wasm commit and the
 * SHA-256 of each copied file.
 *
 *   node scripts/sync-f64-lane-reads.mjs --check
 *       exit 1 unless every copy matches its recorded hash (npm test);
 *   node scripts/sync-f64-lane-reads.mjs --compare <tda-wasm checkout> [--ref <git ref>]
 *       exit 1 unless every copy equals tda-wasm's file at <ref> (default
 *       origin/main): the drift check, run where tda-wasm is checked out;
 *   node scripts/sync-f64-lane-reads.mjs --from <tda-wasm checkout> [--ref <git ref>]
 *       copy tda-wasm's files at <ref> and record the commit and the hashes.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, realpathSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const UPSTREAM = join(ROOT, 'scripts', 'f64_lane_reads.UPSTREAM.json');
/** The files copied: tda-wasm's path, and this repository's. */
export const FILES = {
  'scripts/f64_lane_reads.mjs': 'scripts/f64_lane_reads.mjs',
  'test/fixtures/rosetta_probe.mjs': 'packages/ot-wasm/test/fixtures/rosetta_probe.mjs',
};

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const local = (file) => join(ROOT, FILES[file]);

/** Each copy's problem against the record, or [] when all match. */
export function check() {
  const record = JSON.parse(readFileSync(UPSTREAM, 'utf8'));
  const problems = [];
  for (const file of Object.keys(FILES)) {
    const want = record.files[file]?.sha256;
    const got = sha256(readFileSync(local(file)));
    if (want !== got) problems.push(`${FILES[file]}: SHA-256 ${got}, recorded ${want}`);
    if (record.files[file] && record.files[file].copy !== FILES[file]) problems.push(`${file}: recorded as copied to ${record.files[file].copy}, not ${FILES[file]}`);
  }
  for (const file of Object.keys(record.files)) {
    if (!(file in FILES)) problems.push(`f64_lane_reads.UPSTREAM.json records ${file}, which is not copied`);
  }
  return problems;
}

function upstream(checkout, ref) {
  const git = (args, encoding) => execFileSync('git', ['-C', checkout, ...args], { encoding, maxBuffer: 1 << 26 });
  const commit = git(['rev-parse', `${ref}^{commit}`], 'utf8').trim();
  const files = Object.fromEntries(Object.keys(FILES).map((f) => [f, git(['show', `${commit}:${f}`], 'buffer')]));
  return { commit, files };
}

const args = process.argv.slice(2);
const at = (flag) => {
  const i = args.indexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
};
const isMain = () => {
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
};
if (process.argv[1] && isMain()) {
  const ref = at('--ref') ?? 'origin/main';
  if (args.includes('--check')) {
    const problems = check();
    for (const p of problems) console.error(p);
    if (problems.length) {
      console.error('the copies of tda-wasm\'s lane-read rewriter differ from the record; copy them again with --from');
      process.exit(1);
    }
    console.log(`f64_lane_reads: ${Object.keys(FILES).length} files match f64_lane_reads.UPSTREAM.json`);
  } else if (at('--compare')) {
    const { commit, files } = upstream(at('--compare'), ref);
    const differ = Object.keys(FILES).filter((f) => !readFileSync(local(f)).equals(files[f]));
    if (differ.length) {
      console.error(`tda-wasm at ${commit} differs in: ${differ.join(', ')}; run --from to copy it`);
      process.exit(1);
    }
    console.log(`f64_lane_reads copies equal tda-wasm at ${commit}`);
  } else if (at('--from')) {
    const { commit, files } = upstream(at('--from'), ref);
    for (const f of Object.keys(FILES)) {
      mkdirSync(dirname(local(f)), { recursive: true });
      writeFileSync(local(f), files[f]);
    }
    const record = {
      repository: 'https://github.com/topo-lab/tda-wasm',
      commit,
      note: 'Verbatim copies; their comments name tda-wasm paths (scripts/build_wasm.sh, test/rosetta_lane_reads.test.mjs, scripts/rosetta_check.sh). Here the build step is in scripts/build_wasm.sh, the test is packages/ot-wasm/test/rosetta_lane_reads.test.mjs and the Docker check scripts/rosetta_check.sh.',
      files: Object.fromEntries(Object.keys(FILES).map((f) => [f, { copy: FILES[f], sha256: sha256(files[f]) }])),
    };
    writeFileSync(UPSTREAM, JSON.stringify(record, null, 2) + '\n');
    console.log(`copied ${Object.keys(FILES).length} files of tda-wasm at ${commit}`);
  } else {
    console.error('usage: sync-f64-lane-reads.mjs --check | --compare <tda-wasm checkout> [--ref R] | --from <tda-wasm checkout> [--ref R]');
    process.exit(2);
  }
}
