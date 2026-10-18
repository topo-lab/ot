#!/usr/bin/env node
/**
 * Runs node:test files, each in a Node process of its own, without
 * `node --test`.
 *
 *   node scripts/run_test_files.mjs [--concurrency N] [--skip-tests FILE PATTERN]... file...
 *
 * --skip-tests runs FILE with node's --test-skip-pattern=PATTERN, so the
 * tests whose names match leave the run; repeatable.
 *
 * Why not `node --test`: its parent process reads each child's results from
 * the child's stdout, as v8-serialized frames (FF 0F, a 4-byte length, the
 * value). In Node 22 (every release so far) and Node 24 before 24.18.0,
 * FileTest.parseMessage mishandles a read that ends right after a frame's
 * 6-byte prefix when the last length byte is 0xFF: it holds that byte back
 * and re-queues it after the next read's bytes, so the frame is deserialized
 * from the wrong offset and the whole file fails with "Unable to deserialize
 * cloned data due to invalid or unsupported version." (or the parent spins
 * forever on a frame that never completes). Where the pipe's reads end
 * depends on how busy the parent is, so the failure is intermittent; it was
 * seen once in ci-local.sh (Node 22.16.0) on 2026-10-16. Upstream fix:
 * nodejs/node#62704 (in 24.18.0; in no 22.x release as of 22.23.3).
 *
 * Here each file runs as `node <file>`: node:test then runs and reports in the
 * file's own process, and this script only passes the output through, so no
 * stream is parsed between processes. Per file, as with `node --test`: a
 * process of its own, at most availableParallelism() - 1 at once, a failure
 * when the process exits non-zero or on a signal. Each file's output is
 * printed whole, in the order the files were given. The last line sums the
 * reporters' own counts (tap "# pass N" or spec "ℹ pass N").
 *
 * Exit status: 0 when every file passed, 1 otherwise, 2 on a usage error.
 */
import { spawn } from 'node:child_process';
import { availableParallelism } from 'node:os';

const args = process.argv.slice(2);
let concurrency = Math.max(availableParallelism() - 1, 1);
/** Per file, the --test-skip-pattern values to run it with. */
const skips = new Map();
let usage = false;
for (;;) {
  if (args[0] === '--concurrency') {
    concurrency = Number(args[1]);
    args.splice(0, 2);
  } else if (args[0] === '--skip-tests') {
    if (args.length < 3) usage = true;
    else skips.set(args[1], [...(skips.get(args[1]) ?? []), args[2]]);
    args.splice(0, 3);
  } else {
    break;
  }
}
if (usage || !Number.isInteger(concurrency) || concurrency < 1 || args.length === 0) {
  console.error('usage: node scripts/run_test_files.mjs [--concurrency N] [--skip-tests FILE PATTERN]... file...');
  process.exit(2);
}

// A child of this script must report in its own process, never as the child
// of a `node --test` parent (which this script may itself run under).
const env = { ...process.env };
delete env.NODE_TEST_CONTEXT;

const COUNTS = ['tests', 'suites', 'pass', 'fail', 'cancelled', 'skipped', 'todo'];
const COUNT_LINE = new RegExp(`^(?:# |ℹ )(${COUNTS.join('|')}) (\\d+)$`);

/** Runs one file; resolves to its output, exit status and the reporter's counts. */
function runFile(file) {
  return new Promise((resolve) => {
    const t0 = process.hrtime.bigint();
    const out = [];
    const options = (skips.get(file) ?? []).map((p) => `--test-skip-pattern=${p}`);
    const child = spawn(process.execPath, [...options, file], { env, stdio: ['ignore', 'pipe', 'pipe'] });
    child.stdout.on('data', (d) => out.push(d));
    child.stderr.on('data', (d) => out.push(d));
    child.on('error', (error) => out.push(Buffer.from(`run_test_files: cannot start ${file}: ${error.message}\n`)));
    child.on('close', (code, signal) => {
      const text = Buffer.concat(out).toString('utf8');
      // The reporter's summary is the last block of its output; take the last
      // line of each count so that a diagnostic earlier in the file cannot
      // stand in for it.
      const counts = {};
      for (const line of text.split('\n')) {
        const m = COUNT_LINE.exec(line);
        if (m) counts[m[1]] = Number(m[2]);
      }
      const seconds = Number(process.hrtime.bigint() - t0) / 1e9;
      resolve({ file, text, code, signal, counts, seconds });
    });
  });
}

const results = new Array(args.length);
const done = new Array(args.length).fill(false);
let printed = 0;
function printReady() {
  while (printed < args.length && done[printed]) {
    const r = results[printed++];
    const status = r.code === 0 ? 'ok' : r.signal ? `FAILED (signal ${r.signal})` : `FAILED (exit ${r.code})`;
    process.stdout.write(`\n=== ${r.file}: ${status}, ${r.seconds.toFixed(1)} s\n${r.text}`);
  }
}

let next = 0;
async function worker() {
  while (next < args.length) {
    const i = next++;
    results[i] = await runFile(args[i]);
    done[i] = true;
    printReady();
  }
}
await Promise.all(Array.from({ length: Math.min(concurrency, args.length) }, worker));

const failed = results.filter((r) => r.code !== 0);
const totals = COUNTS.map((k) => `${k} ${results.reduce((s, r) => s + (r.counts[k] ?? 0), 0)}`).join(', ');
console.log('');
for (const r of failed) console.log(`run_test_files: failed: ${r.file} (${r.signal ? `signal ${r.signal}` : `exit ${r.code}`})`);
console.log(`run_test_files: files ${args.length}, failed ${failed.length}; ${totals}`);
process.exitCode = failed.length === 0 ? 0 : 1;
