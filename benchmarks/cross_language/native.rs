use std::{fs,io::{self,BufRead},time::Instant,hint::black_box};
use serde_json::{Value,json};
fn read(s:&Value,k:&str)->Vec<f64>{s[k].as_str().map(|p|fs::read(p).unwrap().chunks_exact(8).map(|b|f64::from_le_bytes(b.try_into().unwrap())).collect()).unwrap_or_default()}
fn main(){let args:Vec<_>=std::env::args().collect();let s:Value=serde_json::from_str(&fs::read_to_string(&args[1]).unwrap()).unwrap();let x=read(&s,"x");let y=read(&s,"y");let a1=read(&s,"a");let b1=read(&s,"b");let n=s["n"].as_u64().unwrap() as usize;let f=s["fn"].as_str().unwrap();let a=vec![1./n as f64;n];
 let verts:Vec<i32>=s["vertices"].as_str().map(|p|fs::read(p).unwrap().chunks_exact(4).map(|b|i32::from_le_bytes(b.try_into().unwrap())).collect()).unwrap_or_default();
 let offsets:Vec<u32>=s["offsets"].as_str().map(|p|fs::read(p).unwrap().chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect()).unwrap_or_default();let filts=read(&s,"filtrations");
 let mut solver=ot_core::emd::EmdSolver::new();
 let mut call=||->Vec<f64>{
 match f{
 "ripsComplex"=>{let mut c=tda_core::complex::Complex::flag_from_points(&x,3,s["threshold"].as_f64().unwrap(),3).unwrap();c.prepare(true,false).unwrap();let mut v=vec![];for i in 0..c.len(){let start=c.offsets()[i] as usize;let end=c.offsets()[i+1] as usize;v.push((end-start) as f64);v.push(c.values()[i]);v.extend(c.vertices()[start..end].iter().map(|&k|k as f64));}v},
 "zigzag"=>{let mut v=tda_core::zigzag::zigzag_persistence(&x,false).unwrap().indices;for p in v.chunks_exact_mut(3){if p[2]<0.{p[2]=f64::INFINITY;}}v},
 "emd"=>{let r=solver.solve(&a,&a,&x,&Default::default()).unwrap();let dense=black_box(ot_core::emd::EmdResult::from(r.clone()));vec![dense.cost]},
 "sinkhorn"=>{let mut o=ot_core::sinkhorn::SinkhornOptions::default();o.reg=0.05;o.tol=1e-9;o.max_iter=100000;let r=ot_core::sinkhorn::sinkhorn(&a,&a,&x,&o).unwrap();black_box(r.plan(&a,&a,&x,0.05));vec![r.transport_cost,r.marginal_error]},
 "wasserstein1d"=>vec![ot_core::one_d::wasserstein_1d(&x,&y,&a1,&b1,1.).unwrap()],
 "bottleneck"=>vec![ot_core::persistence::bottleneck(&x,&y).unwrap().distance],
 "wasserstein"=>vec![ot_core::persistence::wasserstein(&x,&y,2.,f64::INFINITY).unwrap().distance],
 _=>{let pairs=match f{
 "rips"=>{let o=tda_core::rips::RipsOptions{threshold:s["threshold"].as_f64().unwrap(),..Default::default()};tda_core::rips::rips_from_points(&x,3,&o).unwrap()},
 "cubicalT"|"cubicalV"=>tda_core::cubical::cubical_2d(&x,n,n,if f=="cubicalT"{tda_core::cubical::Construction::T}else{tda_core::cubical::Construction::V}).unwrap(),
 "cubical3"=>tda_core::cubical::cubical_3d(&x,n,n,n,2).unwrap(),
 "persistence"=>{let mut c=tda_core::complex::Complex::from_flat(&verts,&offsets,&filts).unwrap();let view=tda_core::persistence::FlatComplex::from_complex(&mut c).unwrap();tda_core::persistence::persistence_diagram_auto(&view,2).unwrap().to_pairs()},
 _=>panic!("unsupported")};tda_core::flatten_pairs(&pairs)}
 }};
 for line in io::stdin().lock().lines(){let k:usize=line.unwrap().parse().unwrap();let start=Instant::now();let mut out=vec![];for _ in 0..k{out=black_box(call());}let ms=start.elapsed().as_secs_f64()*1000./k as f64;let out:Vec<Value>=out.iter().map(|&x|if x.is_finite(){json!(x)}else{json!("inf")}).collect();println!("{}",json!({"ms":ms,"output":out}));}
}
