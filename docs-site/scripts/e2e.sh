#!/usr/bin/env bash
# Serves the existing dist/ with `astro preview` on a free port, runs the Cypress suite against it, and
# stops the server however Cypress ends. Run `npm run build` first. Astro runs one background preview
# server per project, so a server left from an earlier run is stopped first.
set -uo pipefail
cd "$(dirname "$0")/.."
npx astro preview stop >/dev/null 2>&1 || true
PORT=$(node -e 'const s=require("net").createServer();s.listen(0,()=>{console.log(s.address().port);s.close()})')
npx astro preview --background --port "$PORT" >/dev/null 2>&1
trap 'npx astro preview stop >/dev/null 2>&1 || true' EXIT
for _ in $(seq 1 60); do curl -fs -o /dev/null "http://localhost:$PORT/ot/docs/" && break; sleep 0.5; done
CYPRESS_BASE_URL="http://localhost:$PORT/ot/docs" npx cypress run --e2e "$@"
