# Publication approval artifact

The source manifest remains private. Publication preparation creates a separate
archive with a public-access manifest; no upload, tag, release or visibility
change occurs. Build and test a clean selected commit first, then run
`npm run prepare:publication -- --out <approval-directory>` from the npm package
directory. The script rejects stale/duplicate WASM files, packs the selected
files, installs the archive in a fresh consumer, and checks Node and worker
imports. It records a SHA-256 and the source commit. Preserve that archive.

Review the API docs (`npm run docs`), numerical contracts, licence notices,
benchmark limitations and the archive evidence. Repository CI is distinct from
a fresh independent oracle run or a GPU/browser check; record those separately.

After explicit owner approval only: make the two engine repositories public,
configure branch protection, vulnerability reporting, Dependabot, secret scanning
and outside-contributor workflow approval as supported by the account. Do not
register an exposed self-hosted runner. Publish the approved archive with npm
provenance (`npm publish <archive> --access public --provenance`) from an
authenticated supported CI workflow or an approved configured publisher.
Do not put credentials in the workflow or repository. Create the agreed tags
and release notes only after approval. Check unauthenticated package/source
links and install from npm after publication. Homepage deployment follows.

Until approval, publish to no registry and create no public preview, repository,
release or deployment. Release preparation is repeatable; any source change
requires a new build, archive and hash for review.
