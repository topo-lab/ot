#!/usr/bin/env python3
"""Isolated source/dependency installation; never edits global configuration."""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,tarfile,urllib.request
p=argparse.ArgumentParser();p.add_argument('--env',required=True,type=pathlib.Path);a=p.parse_args();E=a.env.resolve();H=pathlib.Path(__file__).resolve().parent;lock=json.loads((H/'versions.json').read_text());E.mkdir(exist_ok=True)
for d in ['src','bin','include/nlohmann','cache','tmp','r-library']:(E/d).mkdir(parents=True,exist_ok=True)
os.environ.update({'MAMBA_ROOT_PREFIX':str(E/'mamba'),'PIP_CACHE_DIR':str(E/'cache/pip'),'npm_config_cache':str(E/'cache/npm'),'TMPDIR':str(E/'tmp'),'JULIA_DEPOT_PATH':str(E/'julia-depot'),'JULIA_NUM_THREADS':'1','JULIA_NUM_PRECOMPILE_TASKS':'1','R_LIBS_USER':str(E/'r-library')})
def run(x):subprocess.run(list(map(str,x)),check=True)
def fetch(url,path):urllib.request.urlretrieve(url,path)
for name,s in lock['sources'].items():
 dest=E/'src'/name
 if not dest.exists():run(['git','clone',s['url'],dest])
 run(['git','-C',dest,'checkout',s['commit']])
for k,c in lock['topolab'].items():
 dest=E/(k+'-build')
 if not dest.exists():run(['git','clone','https://github.com/topo-lab/'+k+'-wasm.git',dest])
 run(['git','-C',dest,'checkout',c])
fetch('https://micro.mamba.pm/api/micromamba/osx-arm64/latest',E/'micromamba.tar.bz2')
with tarfile.open(E/'micromamba.tar.bz2') as t:t.extractall(E,filter='data')
run([E/'bin/micromamba','create','-y','-p',E/'conda','--override-channels','-c','conda-forge','python=3.12','numpy','scipy','r-base=4.5.2','r-rcpp','r-rcppeigen','r-igraph','boost-cpp','cgal-cpp','eigen','gmp','mpfr','nlohmann_json'])
fetch('https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp',E/'include/nlohmann/json.hpp')
fetch('https://github.com/WebAssembly/binaryen/releases/download/version_132/binaryen-version_132-arm64-macos.tar.gz',E/'binaryen.tar.gz')
assert hashlib.sha256((E/'binaryen.tar.gz').read_bytes()).hexdigest()=='98aad827847af7ef990ed7098d885725c8e5b5aae75073403635617ae4e259aa'
with tarfile.open(E/'binaryen.tar.gz') as t:t.extractall(E,filter='data')
fetch('https://lemon.cs.elte.hu/pub/sources/lemon-1.3.1.tar.gz',E/'lemon.tar.gz')
with tarfile.open(E/'lemon.tar.gz') as t:t.extractall(E/'src',filter='data')
run(['cmake','-S',E/'src/lemon-1.3.1','-B',E/'lemon-build','-DCMAKE_INSTALL_PREFIX='+str(E/'lemon'),'-DCMAKE_POLICY_VERSION_MINIMUM=3.5','-DLEMON_ENABLE_GLPK=OFF','-DLEMON_ENABLE_COIN=OFF','-DLEMON_ENABLE_ILOG=OFF'])
run(['cmake','--build',E/'lemon-build','-j','2']);run(['cmake','--install',E/'lemon-build'])
# A venv outside the conda Python avoids torch loading two OpenMP runtimes.
run(['python3','-m','venv',E/'python']);run([E/'python/bin/pip','install','numpy==2.2.6','scipy==1.15.3','gudhi==3.11.0','POT==0.9.7.post1','torch==2.14.1','geomloss==0.3.1','pykeops==2.3'])
fetch('https://julialang-s3.julialang.org/bin/mac/aarch64/1.11/julia-1.11.7-macaarch64.tar.gz',E/'julia.tar.gz')
with tarfile.open(E/'julia.tar.gz') as t:t.extractall(E,filter='data')
(E/'julia-project').mkdir(exist_ok=True)
for src,dst in [('JuliaProject.toml','Project.toml'),('JuliaManifest.toml','Manifest.toml')]:shutil.copyfile(H/src,E/'julia-project'/dst)
run([E/'julia-1.11.7/bin/julia','--project='+str(E/'julia-project'),'-e','using Pkg; Pkg.instantiate(); Pkg.precompile()'])
run([E/'bin/micromamba','run','-p',E/'conda','Rscript','-e','options(repos=c(CRAN="https://cloud.r-project.org")); install.packages(c("jsonlite","TDA","TDAstats","transport"),Ncpus=1)'])
run(['npm','install','--prefix',E/'npm','--ignore-scripts','--no-audit','--no-fund','@manohar_maharshi/topojs@1.2.0','ruvector-math-wasm@0.1.32'])
