#!/usr/bin/env node
/**
 * crates/memory-phase (the phase record, the checked capacity macros and the
 * capacity-overflow panic hook of the wasm module) is a verbatim copy of
 * @topolab/tda's rust/memory-phase, which owns it; copied rather than
 * depended on, like crates/musl-math (scripts/sync-musl-math.mjs).
 * crates/memory-phase/UPSTREAM.json records the tda commit and the SHA-256
 * of each copied file.
 *
 *   node scripts/sync-memory-phase.mjs --check
 *       exit 1 unless every copy matches its recorded hash (npm test);
 *   node scripts/sync-memory-phase.mjs --compare <tda checkout> [--ref <git ref>]
 *       exit 1 unless every copy equals tda's file at <ref> (default
 *       origin/main): the drift check, run where tda is checked out;
 *   node scripts/sync-memory-phase.mjs --from <tda checkout> [--ref <git ref>]
 *       copy tda's files at <ref> and record the commit and the hashes.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, realpathSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const UPSTREAM = join(ROOT, 'crates', 'memory-phase', 'UPSTREAM.json');
/** The files copied: tda's path, and this repository's. */
export const FILES = {
  'rust/memory-phase/Cargo.toml': 'crates/memory-phase/Cargo.toml',
  'rust/memory-phase/src/lib.rs': 'crates/memory-phase/src/lib.rs',
  'rust/memory-phase/README.md': 'crates/memory-phase/README.md',
  'rust/memory-phase/LICENSE': 'crates/memory-phase/LICENSE',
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
    if (!(file in FILES)) problems.push(`memory-phase/UPSTREAM.json records ${file}, which is not copied`);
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
      console.error('crates/memory-phase differs from the recorded tda files; copy it again with --from');
      process.exit(1);
    }
    console.log(`crates/memory-phase: ${Object.keys(FILES).length} files match UPSTREAM.json`);
  } else if (at('--compare')) {
    const { commit, files } = upstream(at('--compare'), ref);
    const differ = Object.keys(FILES).filter((f) => !readFileSync(local(f)).equals(files[f]));
    if (differ.length) {
      console.error(`tda at ${commit} differs in: ${differ.join(', ')}; run --from to copy it`);
      process.exit(1);
    }
    console.log(`crates/memory-phase equals tda at ${commit}`);
  } else if (at('--from')) {
    const { commit, files } = upstream(at('--from'), ref);
    for (const f of Object.keys(FILES)) {
      mkdirSync(dirname(local(f)), { recursive: true });
      writeFileSync(local(f), files[f]);
    }
    const record = {
      repository: 'https://github.com/topo-lab/tda',
      commit,
      note: 'Verbatim copies of rust/memory-phase. tda\'s crates tda-wasm and tda-ladder-wasm call install_capacity_hook from their enter(); here crates/ot-wasm/src/oom.rs does.',
      files: Object.fromEntries(Object.keys(FILES).map((f) => [f, { copy: FILES[f], sha256: sha256(files[f]) }])),
    };
    writeFileSync(UPSTREAM, JSON.stringify(record, null, 2) + '\n');
    console.log(`copied ${Object.keys(FILES).length} files of tda at ${commit}`);
  } else {
    console.error('usage: sync-memory-phase.mjs --check | --compare <tda checkout> [--ref R] | --from <tda checkout> [--ref R]');
    process.exit(2);
  }
}
