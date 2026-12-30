//! Minimal Level Zero probe: isolate what wedges the device on the first launch.
//! Run: cargo run --release --example l0_probe [kernel] [iters]
use sdrsc_lib::l0::{ffi, L0};

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    println!("device: {}", l0.name());

    // 1. small device alloc + zero fill + sync
    let z = l0.alloc_zeroed(1024)?;
    println!("alloc_zeroed(1024) ok");

    // 2. upload/download round trip
    let src: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let up = l0.upload(&src)?;
    println!("upload ok");
    let mut dst = vec![0.0f32; 1024];
    l0.download(&up, &mut dst)?;
    println!("download ok, match = {}", dst == src);

    // 3. the kernel launches the pipeline uses, one at a time
    let kernels: &[&str] = if std::env::args().nth(1).is_some() {
        &[std::env::args().nth(1).unwrap().leak() as &str]
    } else {
        &["gemm", "gelu", "silu_k", "silu_mul_k", "norm_rows", "attn", "scale", "lincomb", "add_scaled"]
    };
    let iters: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    for name in kernels {
        // gemm needs 4 pointers + 4 scalars; generic: 3 buffers + a few scalars, sizes tuned per kernel
        let (n_in, scalars, groups): (usize, Vec<u64>, [usize; 3]) = match *name {
            "gemm" => (4, vec![64u64, 64, 64, 1], [8, 1, 1]),
            "gelu" | "silu_k" => (2, vec![1024u64], [4, 1, 1]),
            "silu_mul_k" => (3, vec![1024u64], [4, 1, 1]),
            "norm_rows" => (2, vec![4u64, 256, (1.0f32).to_bits() as u64], [4, 1, 1]),
            "attn" => (4, vec![1u64, 1, 4, 4, 16, (0.25f32).to_bits() as u64], [4, 1, 1]),
            _ => (3, vec![1024u64], [4, 1, 1]),
        };
        let big: usize = std::env::var("L0_PROBE_ELEMS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let elems = if big > 0 { big } else { 1024 * 4 };
        let data: Vec<f32> = (0..elems).map(|i| ((i as f32) * 0.001 - 0.5).sin()).collect();
        let mut bufs: Vec<_> = Vec::new();
        for _ in 0..n_in { bufs.push(l0.upload(&data)?); }
        let mut args: Vec<(u32, u64)> = Vec::new();
        for (i, b) in bufs.iter().enumerate() { args.push((i as u32, b.addr())); }
        for (i, s) in scalars.iter().enumerate() { args.push((n_in as u32 + i as u32, *s)); }
        eprintln!("PROBE: {name} args built");
        eprintln!("PROBE: starting {name}");
        eprintln!("PROBE: {name} uploads done");
        for it in 0..iters {
            match l0.run(name, &args, groups) {
                Ok(()) => {}
                Err(e) => { println!("{name}: iter {it} FAILED: {e:#}"); break; }
            }
        }
        println!("{name}: {iters} launches done");
        drop(bufs);
    }
    Ok(())
}