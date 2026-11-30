use boost::{grow_tree, grow_tree_scratch, TreeNode};
use std::time::Instant;
fn leaves(t:&TreeNode)->usize{match t{TreeNode::Leaf{..}=>1,TreeNode::Split{left,right,..}=>leaves(left)+leaves(right)}}
fn main() {
    let depth: u32 = std::env::args().nth(1).and_then(|a|a.parse().ok()).unwrap_or(8);
    let (n, f, nb) = (400_000usize, 50usize, 64u32);
    let mut s: u64 = 88172645463325252;
    let mut rng = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut cols: Vec<Vec<u32>> = vec![vec![0u32; n]; f];
    let (mut g, mut h) = (vec![0f64; n], vec![1f64; n]);
    for r in 0..n { let mut t=0.0; for c in 0..f { let b=(rng()%nb as u64) as u32; cols[c][r]=b; if c<6 {t+=b as f64;} } g[r] = -(t + ((rng()%100) as f64)/50.0); }
    let rows: Vec<u32> = (0..n as u32).collect();
    let t0=Instant::now(); let a=grow_tree(&cols,&g,&h,&rows,nb,1.0,0.0,depth,20); let ta=t0.elapsed();
    let t1=Instant::now(); let b=grow_tree_scratch(&cols,&g,&h,&rows,nb,1.0,0.0,depth,20); let tb=t1.elapsed();
    println!("subtraction {:.3}s ({} leaves)  |  scratch {:.3}s ({} leaves)  |  speedup {:.2}x",
        ta.as_secs_f64(), leaves(&a), tb.as_secs_f64(), leaves(&b), tb.as_secs_f64()/ta.as_secs_f64());
}
