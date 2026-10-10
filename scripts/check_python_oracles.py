#!/usr/bin/env python3
"""Check regenerated POT/SciPy/GUDHI/networkx results through the built WASM package.

Pinned requirements live alongside this script. References are generated in a
temporary directory, and every comparison test reads that directory explicitly.
`emd_far_pair.json` is copied rather than regenerated: it records the plans of
ot-wasm v0.1.1 that `emdVerify` must reject, which no Python library produces.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='ot-live-oracles-') as directory:
    subprocess.run([sys.executable,'scripts/gen_fixtures.py','--out-dir',directory],cwd=root,check=True)
    subprocess.run([sys.executable,'scripts/gen_exact_fixtures.py','--out',str(Path(directory)/'emd_exact.json')],cwd=root,check=True)
    subprocess.run([sys.executable,'scripts/generate_experimental_oracles.py','--output',str(Path(directory)/'experimental.json')],cwd=root,check=True)
    shutil.copy(root/'test/fixtures/emd_far_pair.json',directory)
    subprocess.run(['node','--test','test/fixtures.test.mjs','test/experimental_oracles.test.mjs'],cwd=root/'packages/ot-wasm',env=dict(os.environ,OT_ORACLE_DIR=directory),check=True)
print('Fresh Python oracle comparisons passed; committed fixtures unchanged.')
