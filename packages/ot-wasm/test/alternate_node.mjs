// Run the very same test in the required runtime. A missing test, a skip
// or an unsupported executable must fail the parent test.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

export function runInNode(node, file, name) {
  const env = { ...process.env };
  delete env.NODE_TEST_CONTEXT;
  delete env.OT_NODE24;
  delete env.OT_NODE_X64;
  const pattern = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const tap = execFileSync(node, [
    "--test", "--test-reporter=tap", "--test-name-pattern=^" + pattern + "$", fileURLToPath(file),
  ], { env, encoding: "utf8" });
  assert.match(tap, /^# pass 1$/m);
  assert.match(tap, /^# skipped 0$/m);
}
