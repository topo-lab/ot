#!/usr/bin/env node
/**
 * crates/musl-math (musl's exp, log, pow and hypot, ported to Rust) and the
 * check of crates/musl-math-oracle are verbatim copies of @topolab/tda's
 * rust/musl-math and rust/musl-math-oracle, which own them (tda records the
 * oracle's fixtures from musl). ot-core's persistence.rs calls
 * musl_math::pow, as tda's copy of it (rust/ot-diagram) does, so that
 * diagramWasserstein gives the same bits in both packages.
 * crates/musl-math/UPSTREAM.json records the tda commit and the SHA-256 of
 * each copied file.
 *
 *   node scripts/sync-musl-math.mjs --check
 *       exit 1 unless every copy matches its recorded hash (npm test);
 *   node scripts/sync-musl-math.mjs --compare <tda checkout> [--ref <git ref>]
 *       exit 1 unless every copy equals tda's file at <ref> (default
 *       origin/main): the drift check, run where tda is checked out;
 *   node scripts/sync-musl-math.mjs --from <tda checkout> [--ref <git ref>]
 *       copy tda's files at <ref> and record the commit and the hashes.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const UPSTREAM = join(ROOT, 'crates', 'musl-math', 'UPSTREAM.json');
/** The files copied, as paths under tda's rust/ and this repository's crates/. */
export const FILES = [
  'musl-math/Cargo.toml',
  'musl-math/src/lib.rs',
  'musl-math/src/data.rs',
  'musl-math/src/exp.rs',
  'musl-math/src/hypot.rs',
  'musl-math/src/log.rs',
  'musl-math/src/pow.rs',
  'musl-math/README.md',
  'musl-math/LICENSE',
  'musl-math/THIRD_PARTY_LICENSES.md',
  'musl-math-oracle/Cargo.toml',
  'musl-math-oracle/src/lib.rs',
  'musl-math-oracle/tests/oracle.rs',
  'musl-math-oracle/examples/bench.rs',
  'musl-math-oracle/fixtures/exp.edges.bin',
  'musl-math-oracle/fixtures/log.edges.bin',
  'musl-math-oracle/fixtures/pow.edges.bin',
  'musl-math-oracle/fixtures/hypot.edges.bin',
  'musl-math-oracle/fixtures/random.txt',
  'musl-math-oracle/fixtures/sample.txt',
  'musl-math-oracle/fixtures/sensitive.txt',
];

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const local = (file) => join(ROOT, 'crates', file);

/** Each copy's problem against the record, or [] when all match. */
export function check() {
  const record = JSON.parse(readFileSync(UPSTREAM, 'utf8'));
  const problems = [];
  for (const file of FILES) {
    const want = record.files[file];
    const got = sha256(readFileSync(local(file)));
    if (want !== got) problems.push(`crates/${file}: SHA-256 ${got}, recorded ${want}`);
  }
  for (const file of Object.keys(record.files)) {
    if (!FILES.includes(file)) problems.push(`UPSTREAM.json records ${file}, which is not copied`);
  }
  return problems;
}

function upstream(checkout, ref) {
  const git = (args, encoding) => execFileSync('git', ['-C', checkout, ...args], { encoding, maxBuffer: 1 << 26 });
  const commit = git(['rev-parse', `${ref}^{commit}`], 'utf8').trim();
  const files = Object.fromEntries(FILES.map((f) => [f, git(['show', `${commit}:rust/${f}`], 'buffer')]));
  return { commit, files };
}

const args = process.argv.slice(2);
const at = (flag) => {
  const i = args.indexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
};
if (fileURLToPath(import.meta.url) === process.argv[1]) {
  const ref = at('--ref') ?? 'origin/main';
  if (args.includes('--check')) {
    const problems = check();
    for (const p of problems) console.error(p);
    if (problems.length) {
      console.error('crates/musl-math* differ from the recorded tda files; copy them again with --from');
      process.exit(1);
    }
    console.log(`crates/musl-math*: ${FILES.length} files match UPSTREAM.json`);
  } else if (at('--compare')) {
    const { commit, files } = upstream(at('--compare'), ref);
    const differ = FILES.filter((f) => !readFileSync(local(f)).equals(files[f]));
    if (differ.length) {
      console.error(`tda at ${commit} differs in: ${differ.join(', ')}; run --from to copy it`);
      process.exit(1);
    }
    console.log(`crates/musl-math* equal tda at ${commit}`);
  } else if (at('--from')) {
    const { commit, files } = upstream(at('--from'), ref);
    for (const f of FILES) {
      mkdirSync(dirname(local(f)), { recursive: true });
      writeFileSync(local(f), files[f]);
    }
    const record = {
      repository: 'https://github.com/topo-lab/tda',
      commit,
      path: 'rust',
      note: 'Paths in the copied doc comments (archive/cpp:rust/musl-math-oracle/emscripten/gen_tables.sh, run_wasm.mjs) are tda\'s. Here the wasm32 check is crates/ot-wasm/tests/musl_math.rs; the fixtures are recorded in tda and copied with --from.',
      files: Object.fromEntries(FILES.map((f) => [f, sha256(files[f])])),
    };
    writeFileSync(UPSTREAM, JSON.stringify(record, null, 2) + '\n');
    console.log(`copied ${FILES.length} files of tda at ${commit}`);
  } else {
    console.error('usage: sync-musl-math.mjs --check | --compare <tda checkout> [--ref R] | --from <tda checkout> [--ref R]');
    process.exit(2);
  }
}
