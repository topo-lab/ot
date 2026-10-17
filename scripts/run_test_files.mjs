import { run } from "node:test";
import { spec } from "node:test/reporters";
import { globSync } from "node:fs";
import { resolve } from "node:path";

const patterns = process.argv.slice(2);
const files = [...new Set(patterns.flatMap((pattern) => globSync(pattern)))].sort().map((p) => resolve(p));
if (!files.length) throw new Error("No test files matched");
const stream = run({ files });
stream.on("test:fail", () => { process.exitCode = 1; });
stream.compose(spec).pipe(process.stdout);
