#!/usr/bin/env python3
"""Build drivers against isolated, pinned source trees. See README for dependencies."""
import argparse,json,pathlib,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('--env',required=True,type=pathlib.Path);p.add_argument('--tda-harness',required=True,type=pathlib.Path);p.add_argument('--ot-harness',required=True,type=pathlib.Path);a=p.parse_args();E=a.env.resolve();T=a.tda_harness.resolve();O=a.ot_harness.resolve();(E/'bin').mkdir(exist_ok=True)
def run(args):subprocess.run(list(map(str,args)),check=True)
def cpp(name,harness,source,includes=(),extra=()):
 run(['clang++','-std=c++17','-O3','-DNDEBUG','-ffp-contract=off','-I'+str(E/'include'),*['-I'+str(x) for x in includes],harness/source,*extra,'-o',E/'bin'/name])
inc=E/'conda/include';lib=E/'conda/lib'
cpp('gudhi',T,'gudhi.cpp',[inc,inc/'eigen3',*(E/'src/gudhi/src').glob('*/include')],['-L'+str(lib),'-Wl,-rpath,'+str(lib),'-lgmp','-lmpfr'])
cpp('hera',T,'hera.cpp',[inc,E/'src/hera/include'])
cpp('pot',O,'pot.cpp',[E/'src/pot/ot/lp'],[E/'src/pot/ot/lp/EMD_wrapper.cpp'])
cpp('phat',T,'phat.cpp',[E/'src/phat/include'])
cpp('dionysus',T,'dionysus.cpp',[inc,E/'src/dionysus/include'])
cpp('lemon',O,'lemon.cpp',[E/'lemon/include'],[E/'lemon/lib/libemon.a'])
run(['python3',T/'instrument_ripser.py',E/'src/ripser/ripser.cpp',E/'include/ripser_collector.cpp'])
cpp('ripser',T,'ripser.cpp')
cpp('geometry',T,'geometry.cpp',[E/'tda-build/src'],['-DGEO_STATIC_LIBS',E/'tda-build/third_party/geogram_delaunay/Delaunay_psm.cpp'])
S=E/'src/cripser-current/src';common=[S/(f+'.cpp') for f in ['compute_pairs','coboundary_enumerator','joint_pairs','persistence','ph_2d','representatives','zigzag','zigzag_reduction','zigzag_runs']]
for kind,filename in [('T','dense_cubical_grids_T.cpp'),('V','dense_cubical_grids.cpp')]:cpp('cripser'+kind,T,'cripser.cpp',[S],[S/filename,*common])
for name,source,deps in [('native','native.rs','tda-core={path="../tda-build/rust/tda-core"}\not-core={path="../ot-build/crates/ot-core"}'),('lophat','lophat.rs','lophat={path="../src/lophat",default-features=false}')]:
 d=E/(name+'-driver');(d/'src').mkdir(parents=True,exist_ok=True);shutil.copy(T/source,d/'src/main.rs')
 (d/'Cargo.toml').write_text('[package]\nname="cross-'+name+'"\nversion="0.1.0"\nedition="'+('2021' if name=='native' else '2024')+'"\n[dependencies]\nserde_json="1"\n'+deps+'\n[profile.release]\nlto="thin"\ncodegen-units=1\n')
 shutil.copy(T/(name+'-Cargo.lock'),d/'Cargo.lock')
 run(['cargo','build','--release','--locked','--manifest-path',d/'Cargo.toml']);shutil.copy(d/'target/release'/('cross-'+name),E/'bin'/name)
