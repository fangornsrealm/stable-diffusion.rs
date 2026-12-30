//! Coherence check: does a kernel's write to EVERY workgroup's output region reach the host?
//! (The reference docs claim the shared path drops all but the first workgroup's writes.)
use sdrsc_lib::l0::L0;

fn main() -> anyhow::Result<()> {
    let l0 = L0::new(0)?;
    // gemm with m large enough for many workgroups (256 threads, 8 rows each): m=2048 -> 256 groups
    let (m, k, n) = (2048usize, 64usize, 64usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.007).cos()).collect();
    let xb = l0.upload(&x)?; let wb = l0.upload(&w)?;
    let ob = l0.alloc_zeroed(m * n)?;
    let args: Vec<(u32, u64)> = vec![
        (0, xb.addr()), (1, wb.addr()), (2, 0), (3, ob.addr()),
        (4, m as u64), (5, n as u64), (6, k as u64), (7, 0),
    ];
    l0.run("gemm", &args, [(m + 7) / 8, 1, 1])?;
    let mut out = vec![0.0f32; m * n];
    l0.download(&ob, &mut out)?;
    // Check every workgroup's first row got written: count zeros per 8-row block
    let mut zero_blocks = 0; let mut total_blocks = 0;
    for b in 0..m / 8 {
        let row0 = &out[b * 8 * n..(b * 8 + 1) * n];
        total_blocks += 1;
        if row0.iter().all(|&v| v == 0.0) { zero_blocks += 1; }
    }
    println!("workgroup row0 all-zero blocks: {zero_blocks}/{total_blocks} (want 0)");
    // Also verify a few values against a CPU gemm
    let mut bad = 0;
    for r in [0, 7, 8, 100, 1000, 2047] {
        for c in [0, 1, 63] {
            let mut acc = 0.0;
            for kk in 0..k { acc += x[r * k + kk] * w[c * k + kk]; }
            if (out[r * n + c] - acc).abs() > 1e-3 { bad += 1; }
        }
    }
    println!("sampled mismatches: {bad}/18");
    Ok(())
}
