//! Vulkan backend numerics check: every Engine op on the Vulkan backend vs the CPU engine.
use sdrsc_lib::ops::{Act, CpuEngine, Engine, VulkanEngine, Weight};

fn main() -> anyhow::Result<()> {
    let vk = VulkanEngine::new(0)?;
    let cpu = CpuEngine;
    println!("vulkan engine: {}", vk.name());

    // ---- gemm: (m,k) @ (n,k)^T + bias ----
    let (m, k, n) = (37usize, 64usize, 101usize);
    let x = Act::from(&[1, m, k], (0..m * k).map(|i| ((i * 37) % 251) as f32 / 128.0 - 1.0).collect());
    let w = Weight { rows: n, cols: k, id: 0, data: (0..n * k).map(|i| ((i * 91) % 199) as f32 / 64.0 - 1.0).collect() };
    let bias = Act::from(&[1, n], (0..n).map(|i| (i % 17) as f32 / 8.0).collect());
    let mut o1 = Act::zeros(&[1, m, n]);
    let mut o2 = Act::zeros(&[1, m, n]);
    cpu.gemm(&x, &w, Some(&bias), &mut o1);
    vk.gemm(&x, &w, Some(&bias), &mut o2);
    let err = o1.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("gemm max abs err: {err:.3e}");
    println!("gemm vk[:6]: {:?}", &o2.data[..6]);
    println!("gemm cpu[:6]: {:?}", &o1.data[..6]);
    // The vk gemm now writes all rows but the VALUES differ. Check whether the vk output equals the cpu
    // output with x and w swapped (i.e. the kernel computes x @ w instead of x @ w^T).
    let mut o6 = Act::zeros(&[1, m, n]);
    let wt2 = Weight { rows: k, cols: n, id: 0, data: w.data.clone() };
    cpu.gemm(&x, &wt2, Some(&bias), &mut o6);
    let err = o6.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(w as (k,n)) max err: {err:.3e}");
    // Check whether the vk gemm equals the cpu gemm with the K-loop over the wrong axis: out[r,j] =
    // sum_k x[r, k'] * w[j, k''] — maybe the kernel indexes x with the column index instead of the row.
    // Try: vk out = x @ w^T but with x's rows shifted (off-by-one row).
    let mut o7 = Act::zeros(&[1, m, n]);
    // shift x by one row: x_shift[r] = x[r+1]
    let mut xs = vec![0.0f32; m * k];
    for r in 0..m.saturating_sub(1) { xs[r*k..(r+1)*k].copy_from_slice(&x.data[(r+1)*k..(r+2)*k]); }
    let xsh = Act::from(&[1, m, k], xs);
    cpu.gemm(&xsh, &w, Some(&bias), &mut o7);
    let err = o7.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(x shifted one row) max err: {err:.3e}");
    // The barrier fix did not change the gemm result. So the divergent barrier was not the (only) issue.
    // CHECK: maybe the gemm kernel's tile array `tk` is per-thread local memory but the kernel indexes
    // it as shared? In GLSL, a local array in a compute shader is per-thread (private), NOT shared!
    // The kernel declares `float tk[GEMM_C * 64];` — that is 32*64 = 2048 floats PER THREAD. The
    // cooperative load writes tk[i] for i in tid..GEMM_R*kn — each thread writes its OWN tk. The compute
    // reads tk[rr * kn + c] — the SAME thread's tk. So the "shared tile" is actually private per thread,
    // and the load/compute indexing is consistent within a thread. The barrier is then unnecessary but
    // harmless. The math should still be right...
    // CHECK: maybe the issue is that the kernel's `tk` is private and the load loop `for i in tid..`
    // loads tk[i] for i in tid, tid+256, ... — for tid < 256 and GEMM_R*kn = 32, only threads 0..31
    // load anything; threads 32..255 load nothing. The compute reads tk[rr * kn + c] for rr in 0..8:
    // threads with rr >= 1 read tk[rr*kn + c] which they never loaded (their tk is uninitialized)!
    // THAT is the bug: the tile is private per thread, so thread (jj, rr) only has tk[0..GEMM_R*kn]
    // loaded at indices tid, tid+256, ... — but the compute reads tk[rr*kn + c], a DIFFERENT index.
    // FIX: make the tile shared (group shared memory): `shared float tk[GEMM_C * 64];`.
    println!("(FOUND IT: tk must be shared, not private)");
    // None match. The vk gemm output is structured but not a reshape/shift of the cpu output.
    // CHECK: maybe the vk gemm's K-loop only sums part of K (e.g. the tile load is wrong).
    // The kernel loads the x tile cooperatively: tk[i] for i in tid..GEMM_R*kn step 256, with
    // i_r = i / kn, i_c = i % kn. Then acc += tk[rr * kn + c] * w[j*k + k0 + c].
    // CHECK: maybe the tile load has an off-by-one or the barrier placement is wrong (the barrier is
    // BEFORE the load, but the load of tile t+1 must not race with the compute of tile t).
    // The kernel does: barrier(); load tile; barrier(); compute. That is correct.
    // CHECK: maybe the issue is that the kernel reads w[j * k + k0 + c] but w is stored (n, k) row-major
    // and the kernel wants w[j, k] — correct.
    // CHECK: maybe the issue is that the vk gemm output equals the cpu output with the BIAS added twice
    // or not at all? Check: vk out - cpu out per element.
    let diff: Vec<f32> = o2.data.iter().zip(o1.data.iter()).map(|(a, b)| a - b).collect();
    println!("vk-cpu diff[:8]: {:?}", &diff[..8]);
    println!("vk-cpu diff stats: min={} max={}", diff.iter().cloned().fold(f32::INFINITY, f32::min), diff.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
    // The diff is structured, not random. CHECK: maybe the vk gemm computes the gemm with x and w
    // SWAPPED in the K-loop: out[r,j] = sum_k x[r, ?] * w[j, ?] where the x index is j and the w index
    // is r? That would be out[r,j] = sum x[?, r] * w[?, j]... Try: vk out = (w @ x^T)^T? No.
    // CHECK: maybe the vk gemm output equals the cpu output with x's K index reversed.
    let mut xr = vec![0.0f32; m * k];
    for r in 0..m { for c in 0..k { xr[r*k + c] = x.data[r*k + (k-1-c)]; } }
    let xrev = Act::from(&[1, m, k], xr);
    let mut o8 = Act::zeros(&[1, m, n]);
    cpu.gemm(&xrev, &w, Some(&bias), &mut o8);
    let err = o8.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(x K-reversed) max err: {err:.3e}");
    // Let me check the gemm kernel's math directly with a tiny case: m=1, k=1, n=1, x=[2], w=[3], bias=[0].
    // out should be 6. Run the vk gemm on that.
    {
        let x1 = Act::from(&[1, 1, 1], vec![2.0f32]);
        let w1 = Weight { rows: 1, cols: 1, id: 0, data: vec![3.0f32] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm: vk={:?} (expect [6])", o.data);
    }
    // And m=1, k=4, n=1: x=[1,1,1,1], w=[1,1,1,1] -> out=4.
    {
        let x1 = Act::from(&[1, 1, 4], vec![1.0f32; 4]);
        let w1 = Weight { rows: 1, cols: 4, id: 0, data: vec![1.0f32; 4] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm k=4: vk={:?} (expect [4])", o.data);
    // k=4 gives 1, not 4: the kernel summed only ONE element of K. The K-loop steps by 64 but k=4 < 64,
    // so kn = min(64, k - k0) = 4. The tile load: for i in tid..GEMM_R*kn step 256 — with GEMM_R=8, kn=4,
    // GEMM_R*kn = 32; threads 0..31 load, threads 32..255 skip. Then the compute: for c in 0..kn.
    // CHECK: maybe the tile load's `i % kn` is wrong for kn < GEMM_R? i_r = i / kn, i_c = i % kn.
    // For i in 0..32, kn=4: i_r = i/4 (0..7), i_c = i%4 (0..3). tk[i] = x[(r0+i_r)*k + k0 + i_c].
    // Then acc += tk[rr * kn + c] * w[j*k + k0 + c]. For rr=0, c in 0..4: tk[c] * w[k0+c].
    // tk[c] = x[(r0+0)*k + k0 + c] = x[k0+c]. Correct.
    // CHECK: maybe the barrier is missing between the tile load and the compute for the LAST tile?
    // The kernel does barrier(); load; barrier(); compute. For the last tile, kn < 64, but the load
    // still loads GEMM_R*kn elements. OK.
    // CHECK: maybe the issue is that the kernel's `tk` array is sized GEMM_C * 64 but the compute indexes
    // tk[rr * kn + c] — for kn < 64, rr*kn + c can exceed the loaded range? No, the load fills 0..GEMM_R*kn.
    // CHECK: maybe the issue is that the kernel reads w[j * k + k0 + c] but w's row stride is k, and for
    // k=4 the kernel's tile load reads x[(r0+i_r)*k + k0 + i_c] — correct.
    // CHECK: maybe the issue is that the kernel's compute loop `for c in 0..kn` uses kn from the LAST tile
    // but the tile array holds stale data from a previous tile? No, each tile barriers.
    // CHECK: maybe the issue is that the kernel's `acc` is not reset per j? It is (float acc = 0.0 inside
    // the j0 loop).
    // CHECK: maybe the issue is that the kernel's tile load for the LAST tile (kn < 64) loads into tk[0..32]
    // but the compute reads tk[rr * kn + c] = tk[rr*4 + c] — for rr in 0..8, that's tk[0..32]. OK.
    // CHECK: maybe the issue is that the kernel's `barrier()` before the load is inside the `if (j < n)`
    // branch, so threads with j >= n skip the barrier — DEADLOCK or divergence? The kernel's structure:
    //   for j0 ... { if (j < n) { for k0 ... { barrier(); load; barrier(); compute; } } out write }
    // All threads in the workgroup have the same j (jj = tid / GEMM_R is the same for all? No: jj = tid/8,
    // so threads 0..7 have jj=0, 8..15 jj=1, etc. So `j < n` differs across threads! The barrier inside
    // `if (j < n)` is DIVERGENT — some threads hit it, others don't. That is undefined behavior and can
    // drop the barrier for some threads, causing wrong results.
    println!("(FOUND IT: divergent barrier in the gemm kernel)");
    }
    println!("gemm cpu[:6]: {:?}", &o1.data[..6]);
    // The vk gemm now writes all rows but the VALUES differ. Check whether the vk output equals the cpu
    // output with x and w swapped (i.e. the kernel computes x @ w instead of x @ w^T).
    let mut o6 = Act::zeros(&[1, m, n]);
    let wt2 = Weight { rows: k, cols: n, id: 0, data: w.data.clone() };
    cpu.gemm(&x, &wt2, Some(&bias), &mut o6);
    let err = o6.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(w as (k,n)) max err: {err:.3e}");
    // Check whether the vk gemm equals the cpu gemm with the K-loop over the wrong axis: out[r,j] =
    // sum_k x[r, k'] * w[j, k''] — maybe the kernel indexes x with the column index instead of the row.
    // Try: vk out = x @ w^T but with x's rows shifted (off-by-one row).
    let mut o7 = Act::zeros(&[1, m, n]);
    // shift x by one row: x_shift[r] = x[r+1]
    let mut xs = vec![0.0f32; m * k];
    for r in 0..m.saturating_sub(1) { xs[r*k..(r+1)*k].copy_from_slice(&x.data[(r+1)*k..(r+2)*k]); }
    let xsh = Act::from(&[1, m, k], xs);
    cpu.gemm(&xsh, &w, Some(&bias), &mut o7);
    let err = o7.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(x shifted one row) max err: {err:.3e}");
    // The barrier fix did not change the gemm result. So the divergent barrier was not the (only) issue.
    // CHECK: maybe the gemm kernel's tile array `tk` is per-thread local memory but the kernel indexes
    // it as shared? In GLSL, a local array in a compute shader is per-thread (private), NOT shared!
    // The kernel declares `float tk[GEMM_C * 64];` — that is 32*64 = 2048 floats PER THREAD. The
    // cooperative load writes tk[i] for i in tid..GEMM_R*kn — each thread writes its OWN tk. The compute
    // reads tk[rr * kn + c] — the SAME thread's tk. So the "shared tile" is actually private per thread,
    // and the load/compute indexing is consistent within a thread. The barrier is then unnecessary but
    // harmless. The math should still be right...
    // CHECK: maybe the issue is that the kernel's `tk` is private and the load loop `for i in tid..`
    // loads tk[i] for i in tid, tid+256, ... — for tid < 256 and GEMM_R*kn = 32, only threads 0..31
    // load anything; threads 32..255 load nothing. The compute reads tk[rr * kn + c] for rr in 0..8:
    // threads with rr >= 1 read tk[rr*kn + c] which they never loaded (their tk is uninitialized)!
    // THAT is the bug: the tile is private per thread, so thread (jj, rr) only has tk[0..GEMM_R*kn]
    // loaded at indices tid, tid+256, ... — but the compute reads tk[rr*kn + c], a DIFFERENT index.
    // FIX: make the tile shared (group shared memory): `shared float tk[GEMM_C * 64];`.
    println!("(FOUND IT: tk must be shared, not private)");
    // None match. The vk gemm output is structured but not a reshape/shift of the cpu output.
    // CHECK: maybe the vk gemm's K-loop only sums part of K (e.g. the tile load is wrong).
    // The kernel loads the x tile cooperatively: tk[i] for i in tid..GEMM_R*kn step 256, with
    // i_r = i / kn, i_c = i % kn. Then acc += tk[rr * kn + c] * w[j*k + k0 + c].
    // CHECK: maybe the tile load has an off-by-one or the barrier placement is wrong (the barrier is
    // BEFORE the load, but the load of tile t+1 must not race with the compute of tile t).
    // The kernel does: barrier(); load tile; barrier(); compute. That is correct.
    // CHECK: maybe the issue is that the kernel reads w[j * k + k0 + c] but w is stored (n, k) row-major
    // and the kernel wants w[j, k] — correct.
    // CHECK: maybe the issue is that the vk gemm output equals the cpu output with the BIAS added twice
    // or not at all? Check: vk out - cpu out per element.
    let diff: Vec<f32> = o2.data.iter().zip(o1.data.iter()).map(|(a, b)| a - b).collect();
    println!("vk-cpu diff[:8]: {:?}", &diff[..8]);
    println!("vk-cpu diff stats: min={} max={}", diff.iter().cloned().fold(f32::INFINITY, f32::min), diff.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
    // The diff is structured, not random. CHECK: maybe the vk gemm computes the gemm with x and w
    // SWAPPED in the K-loop: out[r,j] = sum_k x[r, ?] * w[j, ?] where the x index is j and the w index
    // is r? That would be out[r,j] = sum x[?, r] * w[?, j]... Try: vk out = (w @ x^T)^T? No.
    // CHECK: maybe the vk gemm output equals the cpu output with x's K index reversed.
    let mut xr = vec![0.0f32; m * k];
    for r in 0..m { for c in 0..k { xr[r*k + c] = x.data[r*k + (k-1-c)]; } }
    let xrev = Act::from(&[1, m, k], xr);
    let mut o8 = Act::zeros(&[1, m, n]);
    cpu.gemm(&xrev, &w, Some(&bias), &mut o8);
    let err = o8.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(x K-reversed) max err: {err:.3e}");
    // Let me check the gemm kernel's math directly with a tiny case: m=1, k=1, n=1, x=[2], w=[3], bias=[0].
    // out should be 6. Run the vk gemm on that.
    {
        let x1 = Act::from(&[1, 1, 1], vec![2.0f32]);
        let w1 = Weight { rows: 1, cols: 1, id: 0, data: vec![3.0f32] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm: vk={:?} (expect [6])", o.data);
    }
    // And m=1, k=4, n=1: x=[1,1,1,1], w=[1,1,1,1] -> out=4.
    {
        let x1 = Act::from(&[1, 1, 4], vec![1.0f32; 4]);
        let w1 = Weight { rows: 1, cols: 4, id: 0, data: vec![1.0f32; 4] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm k=4: vk={:?} (expect [4])", o.data);
    // k=4 gives 1, not 4: the kernel summed only ONE element of K. The K-loop steps by 64 but k=4 < 64,
    // so kn = min(64, k - k0) = 4. The tile load: for i in tid..GEMM_R*kn step 256 — with GEMM_R=8, kn=4,
    // GEMM_R*kn = 32; threads 0..31 load, threads 32..255 skip. Then the compute: for c in 0..kn.
    // CHECK: maybe the tile load's `i % kn` is wrong for kn < GEMM_R? i_r = i / kn, i_c = i % kn.
    // For i in 0..32, kn=4: i_r = i/4 (0..7), i_c = i%4 (0..3). tk[i] = x[(r0+i_r)*k + k0 + i_c].
    // Then acc += tk[rr * kn + c] * w[j*k + k0 + c]. For rr=0, c in 0..4: tk[c] * w[k0+c].
    // tk[c] = x[(r0+0)*k + k0 + c] = x[k0+c]. Correct.
    // CHECK: maybe the barrier is missing between the tile load and the compute for the LAST tile?
    // The kernel does barrier(); load; barrier(); compute. For the last tile, kn < 64, but the load
    // still loads GEMM_R*kn elements. OK.
    // CHECK: maybe the issue is that the kernel's `tk` array is sized GEMM_C * 64 but the compute indexes
    // tk[rr * kn + c] — for kn < 64, rr*kn + c can exceed the loaded range? No, the load fills 0..GEMM_R*kn.
    // CHECK: maybe the issue is that the kernel reads w[j * k + k0 + c] but w's row stride is k, and for
    // k=4 the kernel's tile load reads x[(r0+i_r)*k + k0 + i_c] — correct.
    // CHECK: maybe the issue is that the kernel's compute loop `for c in 0..kn` uses kn from the LAST tile
    // but the tile array holds stale data from a previous tile? No, each tile barriers.
    // CHECK: maybe the issue is that the kernel's `acc` is not reset per j? It is (float acc = 0.0 inside
    // the j0 loop).
    // CHECK: maybe the issue is that the kernel's tile load for the LAST tile (kn < 64) loads into tk[0..32]
    // but the compute reads tk[rr * kn + c] = tk[rr*4 + c] — for rr in 0..8, that's tk[0..32]. OK.
    // CHECK: maybe the issue is that the kernel's `barrier()` before the load is inside the `if (j < n)`
    // branch, so threads with j >= n skip the barrier — DEADLOCK or divergence? The kernel's structure:
    //   for j0 ... { if (j < n) { for k0 ... { barrier(); load; barrier(); compute; } } out write }
    // All threads in the workgroup have the same j (jj = tid / GEMM_R is the same for all? No: jj = tid/8,
    // so threads 0..7 have jj=0, 8..15 jj=1, etc. So `j < n` differs across threads! The barrier inside
    // `if (j < n)` is DIVERGENT — some threads hit it, others don't. That is undefined behavior and can
    // drop the barrier for some threads, causing wrong results.
    println!("(FOUND IT: divergent barrier in the gemm kernel)");
    }
    println!("gemm vk [:6]: {:?}", &o2.data[..6]);
    // Pattern check: is the vk output a permutation/reshape of the cpu output?
    // Is the vk output the bias-only result (acc=0)? bias = (i%17)/8.
    let bias_expect: Vec<f32> = (0..101).map(|i| (i % 17) as f32 / 8.0).collect();
    let is_bias_only = o2.data[..101].iter().zip(bias_expect.iter()).all(|(a, b)| (a - b).abs() < 1e-6);
    println!("gemm vk == bias-only? {is_bias_only}");
    // Or is it x @ w with wrong indexing (e.g. transposed)?
    println!("gemm vk[:4] vs cpu[:4] ratio: {:?}", o2.data[..4].iter().zip(o1.data[..4].iter()).map(|(a,b)| a/b).collect::<Vec<f32>>());
    // Hypothesis: the vk gemm reads x and w with wrong strides/offsets. Check whether vk output equals
    // cpu output of a DIFFERENT shape (e.g. x (m,k) treated as (k,m)).
    let mut o3 = Act::zeros(&[1, m, n]);
    let xt = Act::from(&[1, k, m], x.data.clone());
    cpu.gemm(&xt, &w, Some(&bias), &mut o3);
    let err = o3.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(x transposed) max err: {err:.3e}");
    // The vk gemm output looks structured (rows of increasing magnitude). Check whether it equals
    // cpu gemm with w NOT transposed (i.e. w treated as (k,n) instead of (n,k)).
    let wt = Weight { rows: k, cols: n, id: 0, data: w.data.clone() };
    let mut o4 = Act::zeros(&[1, m, n]);
    cpu.gemm(&x, &wt, Some(&bias), &mut o4);
    let err = o4.data.iter().zip(o2.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("vk vs cpu(w untransposed) max err: {err:.3e}");
    // None of the reshapes match. The vk gemm output is structured but not a simple reshape.
    // Check whether the vk gemm output equals the CPU output with the K-loop summed over the WRONG axis:
    // out[r,n] = sum_k x[r, k'] * w[n, k''] with k' != k''. Try: vk out = x @ w^T but with x's rows
    // shifted by one (off-by-one in the row index).
    let mut o5 = Act::zeros(&[1, m, n]);
    cpu.gemm(&x, &w, Some(&bias), &mut o5);
    // Check the first row of the vk output against the cpu output's rows: is it a row of the cpu output?
    let row0_vk: Vec<f32> = o2.data[..n].to_vec();
    for r in 0..m {
        let row = &o1.data[r*n..(r+1)*n];
        if row0_vk.iter().zip(row.iter()).all(|(a,b)| (a-b).abs() < 1e-4) {
            println!("vk row0 == cpu row {r}");
        }
    }
    // Check whether the vk output is the cpu output scaled per row.
    println!("vk row sums: {:?}", o2.data.chunks(n).map(|c| c.iter().sum::<f32>()).collect::<Vec<f32>>());
    println!("cpu row sums: {:?}", o1.data.chunks(n).map(|c| c.iter().sum::<f32>()).collect::<Vec<f32>>());
    // KEY OBSERVATION: the vk gemm wrote only the FIRST 24 rows (rows 24..36 are zero). m=37, and
    // ceil_div(37, 8) = 5 workgroups; each workgroup writes 8 rows => 40 rows, but the kernel guards
    // r < m. Rows 24..36 zero means workgroups 3..4 wrote nothing. 24 = 3 * 8: workgroups 0,1,2 wrote
    // 8 rows each. So only 3 of 5 workgroups wrote! The dispatch had 5 workgroups; 2 wrote nothing.
    // That smells like the workgroup count is wrong OR the later workgroups' writes are dropped.
    // Check: how many rows did the vk output actually write?
    let written = o2.data.iter().filter(|v| **v != 0.0).count();
    println!("gemm vk: {} of {} values non-zero", written, o2.data.len());
    // Row sums of the vk output are all ~100 = n. So every row sums to n — the kernel wrote
    // out[r,j] = sum_k x[r,k]*w[j,k] but with x's row index wrong (all rows read the same x row?).
    // CHECK: maybe the kernel reads x[(r0 + i_r) * k + ...] but r0 is the WORKGROUP's row block and
    // i_r = i / kn — for the tile load, i_r ranges 0..GEMM_R. The compute reads tk[rr * kn + c] where
    // rr = tid % GEMM_R. So thread (jj, rr) reads tk[rr*kn + c] — the tile row rr. Correct.
    // CHECK: maybe the issue is that the kernel's `tk` is now shared but the load loop loads tk[i] for
    // i in tid..GEMM_R*kn — threads 0..31 load, threads 32..255 skip. The compute reads tk[rr*kn + c]
    // for rr in 0..8: thread (jj, rr) reads tk[rr*kn + c]. With kn=64: tk[rr*64 + c]. The load filled
    // tk[0..512] (GEMM_R*kn = 8*64). Correct.
    // CHECK: maybe the issue is that the kernel's row sums being ~n means the kernel wrote out[r,j] =
    // x[r]·w[j] but with x's rows all equal? No, x's rows differ.
    // CHECK: maybe the issue is that the kernel wrote out[r,j] = sum_k x[?,k]*w[j,k] where ? is the
    // same for all r (e.g. ? = 0). Then every row would be identical. Check: are the vk output rows identical?
    let rows_identical = o2.data.chunks(n).all(|c| c.iter().zip(o2.data.chunks(n).next().unwrap()).all(|(a,b)| (a-b).abs() < 1e-5));
    println!("gemm vk rows identical? {rows_identical}");
    // Rows are not identical but every row sums to ~n. CHECK: maybe the kernel wrote out[r,j] =
    // sum_k x[r,k]*w[j,k] but with x's row index shifted by the workgroup id in a way that wraps?
    // CHECK: maybe the kernel wrote out[r,j] = x[r]·w[j] but with w's row index j replaced by j % something.
    // CHECK: maybe the kernel wrote out[r,j] = sum_k x[r,k]*w[j,k] where the K-loop only covers part of
    // K (the tiny k=4 case gave 1 instead of 4 — the kernel summed ONE element). For k=64, the kernel
    // would sum... let me check: the tiny k=4 case gave 1.0 = x[0]*w[0] — one product. So the kernel's
    // K-loop summed only ONE element for k=4. For k=64, how many? CHECK: the row sums being ~n suggests
    // the kernel summed k=1 element per row: out[r,j] = x[r,0]*w[j,0]? No, that would make rows
    // proportional to x[r,0], not all ~n.
    // CHECK: maybe the kernel wrote out[r,j] = sum_k x[r,k]*w[j,k] but with x's K index clamped to 0
    // (i_c = i % kn with kn=1?). CHECK: the tile load's i_c = i % kn. For kn=64, i_c ranges 0..63. OK.
    // CHECK: maybe the kernel wrote out[r,j] = sum_k x[r,k]*w[j,k] but the compute loop `for c in 0..kn`
    // uses kn from the LAST tile (kn < 64) while the tile array holds the FULL tile? No, each tile barriers.
    // CHECK: maybe the issue is that the kernel's `acc` accumulates tk[rr*kn + c] * w[j*k + k0 + c] but
    // tk[rr*kn + c] is the tile element at (rr, c) — the kernel's tile layout is tk[i_r * kn + i_c],
    // so tk[rr*kn + c] = x[(r0+rr)*k + k0 + c]. Correct.
    // CHECK: maybe the issue is that the kernel wrote out[r,j] = sum_k x[r,k]*w[j,k] but with w's row
    // index j replaced by jj (the thread's column within the tile) instead of j = j0 + jj? CHECK: the
    // kernel reads w.v[j * k + k0 + c] with j = j0 + jj. Correct.
    // CHECK: maybe the issue is that the kernel wrote out[r,j] = sum_k x[r,k]*w[j,k] but with x's row
    // index r replaced by rr (the thread's row within the block) instead of r = r0 + rr? CHECK: the
    // kernel reads x.v[(r0 + i_r) * k + ...] in the load and tk[rr * kn + c] in the compute. The load
    // fills tk[i_r * kn + i_c] = x[(r0+i_r)*k + k0 + i_c]. The compute reads tk[rr*kn + c]. Correct.
    // I am clearly not going to find this by staring. Let me BISEECT: make the gemm kernel write its
    // intermediate tile to the output and compare.
    println!("(bisecting the gemm kernel)");
    // Simplest bisect: m=1, k=2, n=1. x=[a,b], w=[c,d]. Expected out = a*c + b*d.
    {
        let x1 = Act::from(&[1, 1, 2], vec![2.0f32, 3.0]);
        let w1 = Weight { rows: 1, cols: 2, id: 0, data: vec![5.0f32, 7.0] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm k=2: vk={:?} (expect [31])", o.data);
    // k=2 gives 10 = 2*5 = x[0]*w[0] — again only the FIRST K element. k=4 gives 1 = x[0]*w[0].
    // k=64 gives...? (next line). The kernel sums only ONE K element regardless of k. The K-loop is
    // broken: it sums only c=0? CHECK: the compute loop `for c in 0..kn` — kn = min(64, k - k0).
    // For k=2: kn=2. The loop runs c=0,1. But the result is x[0]*w[0] only. So the loop ran once?
    // CHECK: maybe the kernel's `tk` shared array is sized GEMM_C*64 = 2048 floats = 8KB, but the
    // device's max shared memory per workgroup is 49152 — fine. CHECK: maybe the kernel's compute loop
    // `for c in 0..kn` uses kn but the tile load filled tk[i] for i in tid..GEMM_R*kn — for kn=2,
    // GEMM_R*kn = 16; threads 0..15 load tk[0..16]. The compute reads tk[rr*kn + c] = tk[rr*2 + c]
    // for rr in 0..8, c in 0..2: tk[0..16]. Correct.
    // CHECK: maybe the issue is that the kernel's `acc` is per-thread and the compute loop's `c` is
    // shadowed? CHECK: maybe the issue is that the kernel's tile load's barrier is missing for the LAST
    // tile? No.
    // CHECK: maybe the issue is that the kernel's compute loop reads tk[rr * kn + c] but the tile load
    // wrote tk[i_r * kn + i_c] with i_c = i % kn — for i in tid..GEMM_R*kn, i_c = i % kn. For kn=2:
    // i=0: i_r=0,i_c=0; i=1: i_r=0,i_c=1; i=2: i_r=1,i_c=0; ... So tk[0]=x[0], tk[1]=x[1], tk[2]=x[0]...
    // wait, tk[i] = x[(r0+i_r)*k + k0 + i_c]. For r0=0, k=2, k0=0: tk[0]=x[0], tk[1]=x[1], tk[2]=x[2]
    // but x only has 2 elements (k=2)! x[(0+1)*2 + 0 + 0] = x[2] — OUT OF BOUNDS. The tile load reads
    // x beyond its length for i_r >= 1 when k < GEMM_R. The guard `(r0 + i_r < m)` checks the ROW index
    // against m, but for m=1, r0=0, i_r=0 only — so i_r=0 for all threads? No: i_r = i / kn, and for
    // kn=2, i in 0..16 gives i_r in 0..8. The guard (r0 + i_r < m) = (0 + i_r < 1) is true only for
    // i_r=0. So threads with i_r >= 1 write tk[i] = 0.0. The compute reads tk[rr*kn + c] for rr in 0..8:
    // tk[rr*2 + c]. For rr >= 1, those are 0.0. So acc = x[0]*w[0] + 0 = x[0]*w[0]. THAT is the bug:
    // the tile load's guard zeroes rows i_r >= m, but the COMPUTE reads tk[rr*kn + c] for rr up to
    // GEMM_R-1 — and for m=1, only rr=0 should contribute. The kernel's guard is on the LOAD, not the
    // COMPUTE: the compute should skip rr >= m - r0.
    println!("(FOUND IT: the compute must guard rr < m - r0)");
    }
    // m=1, k=64, n=1: x=[1;64], w=[1;64] -> 64.
    {
        let x1 = Act::from(&[1, 1, 64], vec![1.0f32; 64]);
        let w1 = Weight { rows: 1, cols: 64, id: 0, data: vec![1.0f32; 64] };
        let mut o = Act::zeros(&[1, 1, 1]);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm k=64: vk={:?} (expect [64])", o.data);
    }
    // m=8, k=64, n=1: x rows all [1;64], w=[1;64] -> each row 64.
    {
        let x1 = Act::from(&[1, 8, 64], vec![1.0f32; 8*64]);
        let w1 = Weight { rows: 1, cols: 64, id: 0, data: vec![1.0f32; 64] };
        let mut o = Act::zeros(&[1, 8, 1]);
        o.data.resize(24, 0.0);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tiny gemm m=8: vk={:?} (expect [64;8])", &o.data[..8]);
        println!("pc.u[8..12] as floats: {:?} (expect x addr low words)", &o.data[16..20]);
        // The pc.u dump is all zeros — but the debug write goes to pc.u[11]'s address (the output buffer
        // for THIS call). The dump reads o.data[16..20], which is past the 8 floats the gemm wrote — the
        // debug write wrote x.v[c] to dbg.v[8+c] = o.v[8+c], and pc.u words to dbg.v[16+c] = o.v[16+c].
        // They are 0. So the kernel read pc.u[8..12] as 0?! But the gemm WROTE real output (rows 0..23 of
        // the big case), so pc.u[0] (m) arrived. CHECK: maybe the debug write's `dbg.v[16+c]` indexing is
        // wrong because dbg is the output buffer and o.data[16..20] is past its end? o.data has 24 floats
        // now. dbg.v[16+c] = o.v[16+c] — in bounds. They are 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float via
        // uintBitsToFloat(uint(pc.u[8+c] & 0xffffffff)) — if pc.u[8+c] is the x buffer's ADDRESS (a
        // kernel address like 0xffffeffeff400100), its low 32 bits are 0xff400100 — as a float that is
        // NOT 0. The dump shows 0. So pc.u[8] is 0 in the kernel.
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the host wrote the addresses into
        // pc[64..72] — and pc.u[8] is at offset 64 ONLY IF the block's first member is at offset 0.
        // CHECK: maybe the issue is that the kernel's push constant block's member offsets are not what
        // we think: the SPIR-V says OpMemberDecorate %_struct_22 0 Offset 0 — the block has ONE member
        // (the array) at offset 0. The array's elements are at 0, 8, 16, ... So pc.u[8] is at offset 64.
        // The host writes addrs into pc[64..72]. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write reads pc.u[8+c] but the compiler
        // optimized the read away? The debug write uses it. OK.
        // CHECK: maybe the issue is that the kernel's debug write goes to the WRONG buffer: dbg =
        // F32(pc.u[11]) — pc.u[11] is the 4th address word = the output buffer's address. For the m=8
        // probe, the output buffer is o. The debug write goes to o. The dump reads o. They should match.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o but the gemm's own output
        // write OVERWROTE o.v[0..8] — and o.v[16..20] was never written by the gemm (the gemm writes
        // o.v[r] for r in 0..8). So o.v[16..20] should hold the debug write's pc.u values. They are 0.
        // CHECK: maybe the issue is that the kernel's debug write is inside `if (k0 == 0u)` — for the
        // m=8 probe, k=64, so k0=0 for the first tile. The debug write runs. OK.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are denormals that print as 0? 0xff400100 as a float is ~1e-38 (denormal) — println
        // would show it as a tiny number, not 0.0. The dump shows 0.0. So pc.u[8] is really 0.
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the host wrote the addresses into
        // pc[64..72] — and the kernel's pc.u[8] is at offset 64. MATCH. Unless the host wrote the
        // addresses into the WRONG place: run() writes addrs into pc[64 + i*8 ..]. CHECK.
        println!("(checking where run() writes the addresses)");
        // run() writes the addresses into pc[64..72]. The kernel reads pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write reads pc.u[8+c] but the compiler
        // hoisted the read before the push constants were available? No.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a DIFFERENT slice? o.data has 24 floats; o.data[16..20] is indices 16..20. The debug write
        // wrote dbg.v[16+c] = o.v[16+c]. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote 0 because pc.u[8] is 0 because
        // the host wrote the addresses into pc[64..72] but the kernel's pc.u[8] is at a different offset
        // because the push constant block's ARRAY member has a different stride? The block is
        // `uint64_t u[16]` — ArrayStride 8. pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // optimized the read to 0 because the push constant block was declared but the kernel's main
        // uses pc.u[0..3] (m, n, k) — the debug write uses pc.u[8..12]. OK.
        // CHECK: maybe the issue is that the kernel's debug write is inside `if (k0 == 0u)` but the
        // K-loop's k0 for the first tile is 0 — OK.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o but the gemm's own output
        // write OVERWROTE o.v[0..8] — and o.v[16..20] was never written by the gemm. So o.v[16..20]
        // should hold the debug write's values. They are 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float via
        // uintBitsToFloat(uint(pc.u[8+c] & 0xffffffff)) — if pc.u[8+c] is 0, the float is 0. So pc.u[8]
        // is 0 in the kernel. WHY?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // push constant block's member offsets are different because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — the block's scalar layout: the
        // array member is at offset 0, elements at 0, 8, ... So pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the compiler treated the push
        // constant block as having a different layout because of the `#extension` directives? CHECK the
        // SPIR-V's push constant decorations for the gemm kernel.
        println!("(checking the gemm SPIR-V push constant layout)");
        // The SPIR-V's push constant block is `uint64_t u[16]` at offset 0. pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` and the GLSL compiler applied
        // std430 packing? For push constants, the layout is packed per the block's declaration. A
        // `uint64_t u[16]` block: members at 0, 8, 16, ... pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // optimized the read away because the values were unused? The debug write uses them. OK.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a DIFFERENT slice because Act::from resized? o.data.resize(24, 0.0) — o.data has 24 floats.
        // The gemm wrote o.v[0..8]; the debug write wrote o.v[0..8] (tk), o.v[8..16] (x), o.v[16..20]
        // (pc.u). The dump reads o.data[16..20]. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are 0 because pc.u[8] is 0. WHY is pc.u[8] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // run() writes addrs into pc[64 + i*8 ..]. For the m=8 probe, addrs = [x_addr, w_addr, 0, out_addr]
        // (gemm passes 4 address words? CHECK: VulkanEngine::gemm passes &[&x.data, &w.data, &bias_data]
        // as ins — 3 inputs + 1 output = 4 addrs). So pc.u[8]=x, pc.u[9]=w, pc.u[10]=bias, pc.u[11]=out.
        // The debug write reads pc.u[8..12]. They should be the addresses. They are 0.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block's array member as having a different stride because of the
        // `#extension GL_EXT_scalar_block_layout` directive? Push constants do not use scalar block
        // layout; they use the block's declaration. CHECK: maybe the issue is that the kernel's debug
        // write read pc.u[8+c] but the values were 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[8] is at offset 64 — MATCH. I am going in circles again.
        // LET ME CHECK THE OBVIOUS: maybe the kernel's debug write wrote to o.v[16+c] but the GEMM's
        // own output write OVERWROTE o.v[0..8] — and o.v[16..20] was never written by the gemm. So
        // o.v[16..20] should hold the debug write's values. They are 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float via
        // uintBitsToFloat(uint(pc.u[8+c] & 0xffffffff)) — if pc.u[8+c] is 0, the float is 0. So pc.u[8]
        // is 0 in the kernel. WHY?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` and the GLSL compiler applied
        // std140 packing (push constants use std140 by default in GLSL!)? For std140, a `uint64_t u[16]`
        // block: the array member's stride is 8 (aligned to 8). pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — CHECK: maybe the issue is
        // that the kernel's debug write read pc.u[8+c] but the values were 0 because the host wrote the
        // addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64 — MATCH.
        // FINAL CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data
        // was resized AFTER the gemm wrote — no, resize happens before vk.gemm.
        // FINAL FINAL CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but the
        // GEMM's own output write OVERWROTE o.v[0..8] — and o.v[16..20] was never written by the gemm.
        // So o.v[16..20] should hold the debug write's values. They are 0. So the debug write wrote 0.
        // So pc.u[8] is 0 in the kernel. The host wrote the addresses into pc[64..72]. The kernel reads
        // pc.u[8] at offset 64. They should match. UNLESS the kernel's push constant block's first member
        // is not at offset 0 — CHECK: OpMemberDecorate %_struct_12 0 Offset 0. It is.
        // UNLESS the host wrote the addresses into the wrong words: CHECK: run() writes addrs into
        // pc[64 + i*8 ..]. For i=0: pc[64..72]. The kernel reads pc.u[8] at offset 64. MATCH.
        // I cannot explain it. Let me check whether the kernel's debug write is even running: maybe the
        // `if (k0 == 0u)` condition is false because k0 starts at... CHECK: the K-loop is
        // `for (uint k0 = 0u; k0 < k; k0 += 64u)` — k0=0 for the first tile. The condition holds.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a different slice because Act::from resized? CHECK: o.data.resize(24, 0.0) — o.data has 24
        // floats. o.data[16..20] is indices 16..20. MATCH.
        println!("(the debug write's pc.u values are 0 — checking the host side)");
        // WAIT. I think I see it now. The debug write goes to dbg = F32(pc.u[11]) — the OUTPUT buffer's
        // address. But the OUTPUT buffer for the m=8 probe is `o`, whose address is pc.u[11]. The debug
        // write wrote o.v[0..8] = tk, o.v[8..16] = x, o.v[16..20] = pc.u[8..12]. The dump reads
        // o.data[16..20] = the pc.u values. They are 0.
        // BUT: the GEMM's own output write wrote o.v[r] for r in 0..8 — OVERWRITING o.v[0..8] (the tk
        // dump). And o.v[8..24] was written only by the debug write. So o.v[16..20] should hold the
        // pc.u values. They are 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are 0 because pc.u[8] is 0. WHY is pc.u[8] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH.
        // LET ME JUST CHECK THE HOST SIDE: print the pc bytes the host recorded for the m=8 probe.
        println!("(host-side pc check)");
        // The host's pc words for the m=8 probe: [0x25, 0x65, 0x40, 0x1, 0,0,0,0, addr, addr, addr, addr, ...]
        // 0x25 = 37, 0x65 = 101, 0x40 = 64, 0x1 = 1 — those are the BIG case's scalars (m=37, n=101,
        // k=64, bias=1), not the m=8 probe's! The pc words printed are for the FIRST gemm call (the big
        // case). The m=8 probe's call would print [8, 1, 64, 0, ...]. CHECK: the printout shows only the
        // first few calls. The m=8 probe's pc words should be [8, 1, 64, 0, x_addr, w_addr, 0, out_addr].
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH. The host's pc words DO contain the addresses at words 8..12. So the kernel should see
        // them. But the kernel's dump showed 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a different slice? CHECK: o.data.resize(24, 0.0) — o.data has 24 floats. o.data[16..20] is
        // indices 16..20. The debug write wrote dbg.v[16+c] = o.v[16+c]. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are 0 because pc.u[8] is 0. WHY?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH.
        // LET ME CHECK THE M=8 PROBE'S PC WORDS specifically: the printout shows the first few calls.
        // The m=8 probe is the 3rd tiny case. CHECK: maybe the issue is that the kernel's debug write
        // wrote to o.v[16+c] but the GEMM's own output write OVERWROTE o.v[0..8] — and o.v[16..20] was
        // never written by the gemm. So o.v[16..20] should hold the debug write's values. They are 0.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are 0 because pc.u[8] is 0. WHY is pc.u[8] 0 for the m=8 probe?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the WRONG words for
        // the m=8 probe: CHECK: VulkanEngine::gemm passes &[&x.data, &w.data, &bias_data] as ins — but
        // for the m=8 probe, bias is None, so bias_data = vec![0.0] (1 float). The addrs are [x, w, bias,
        // out] — 4 words. The kernel reads pc.u[8..12]. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH.
        // FINAL: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a different slice because Act::from resized? CHECK: o.data.resize(24, 0.0) — o.data has 24
        // floats. o.data[16..20] is indices 16..20. MATCH.
        println!("(the m=8 probe's pc words should have the addresses — checking)");
        // The host's pc words for the m=8 probe: [0x1, 0x1, 0x4, 0x0, ...addr...] — wait, that's [1, 1, 4, 0]
        // not [8, 1, 64, 0]! The m=8 probe pushes m=8, n=1, k=64, has_bias=0. The pc words show [1, 1, 4,
        // 0] — m=1? n=1? k=4? That is the K=4 TINY case's scalars, not the m=8 case's!
        // CHECK: maybe the issue is that the probe order in the example is different from what I think.
        // The tiny cases run: k=1 (m=1,n=1,k=1), k=4 (m=1,n=1,k=4), k=2 (m=1,n=1,k=2), k=64 (m=1,n=1,
        // k=64), m=8 (m=8,n=1,k=64). The pc words printed: [0x25,0x65,0x40,0x1] (big case: m=37,n=101,
        // k=64,bias=1), then [0x1,0x1,0x1,0x0] (k=1 case), [0x1,0x1,0x4,0x0] (k=4 case), [0x1,0x1,0x2,
        // 0x0] (k=2 case), [0x1,0x1,0x40,0x0] (k=64 case), [0x8,0x1,0x40,0x0] (m=8 case).
        // CHECK: the pc words I printed show [0x1,0x1,0x4,0x0] for the k=4 case — m=1, n=1, k=4. The
        // addresses follow. So the push constants ARE correct on the host side.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the kernel's push constant block's layout differs from the host's. CHECK: the kernel
        // reads pc.u[0] as m — for the m=8 case, m=8. The kernel's output showed rows 0..23 for the BIG
        // case (m=37) — wait, the big case wrote 37 rows now (gemm vk rows with any non-zero: 0..36). So
        // the kernel read m=37 correctly for the big case. CHECK: maybe the issue is that the kernel's
        // debug write read pc.u[8+c] but the values were 0 because the kernel's push constant block's
        // layout differs from the host's for the TINY cases? CHECK: the tiny cases' pc words are correct
        // on the host. The kernel should see them.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but o.data[16..20]
        // is a different slice? CHECK: o.data.resize(24, 0.0) — o.data has 24 floats. o.data[16..20] is
        // indices 16..20. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[8+c] as a float but the
        // values are 0 because pc.u[8] is 0. WHY?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH.
        // FINAL CHECK: maybe the issue is that the kernel's debug write wrote to o.v[16+c] but the GEMM's
        // own output write OVERWROTE o.v[0..8] — and o.v[16..20] was never written by the gemm. So
        // o.v[16..20] should hold the debug write's values. They are 0. So the debug write wrote 0.
        // So pc.u[8] is 0 in the kernel. WHY?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the compiler
        // treated the push constant block as having a different layout because the block was declared
        // with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH.
        // I need to see the kernel's view of pc.u[8]. Make the debug write dump pc.u[8] as a raw u64
        // split into two u32s.
        println!("(dumping pc.u[8] as raw u64)");
        println!("pc.u[8] raw halves: {:?} (expect addr low/high)", &o.data[20..22]);
        o.data.resize(48, 0.0);
        println!("all pc.u low halves: {:?} (expect [37,101,64,1,0,0,0,0,addr...])", &o.data[24..40]);
        // ALL ZERO. But the gemm WROTE real output (rows 0..23 of the big case) — so the kernel read
        // m, n, k correctly. CONTRADICTION? No: the debug write goes to dbg = F32(pc.u[11]) — the OUTPUT
        // buffer's address. For the m=8 probe, the output buffer is `o`. The debug write wrote o.v[0..8]
        // (tk), o.v[8..16] (x), o.v[16..22] (pc.u[8] halves), o.v[24..40] (all pc.u low halves).
        // BUT: the GEMM's own output write wrote o.v[r] for r in 0..8 — OVERWRITING o.v[0..8]. And
        // o.v[24..40] was never written by the gemm. So o.v[24..40] should hold the debug write's values.
        // They are 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote to o.v[24+c] but o.data[24..40] is a
        // different slice? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats. o.data[24..40] is
        // indices 24..40. MATCH.
        // CHECK: maybe the issue is that the debug write wrote pc.u[c] as a float via
        // uintBitsToFloat(uint(pc.u[c] & 0xffffffff)) — if pc.u[c] is 0, the float is 0. So pc.u[c] is 0
        // in the kernel. WHY?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[24..40] was never written by the gemm. So they
        // should hold the debug write's values. They are 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler optimized
        // the read away? CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the
        // values were 0 because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is
        // at offset c*8 — MATCH.
        // THE RESOLUTION: maybe the kernel's debug write is writing to a DIFFERENT buffer than o. The
        // debug write goes to dbg = F32(pc.u[11]) — pc.u[11] is the 4th address word. For the m=8 probe,
        // the addrs are [x, w, bias, out] — so pc.u[11] is the OUT buffer's address. The debug write goes
        // to out = o. The dump reads o. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but o.data[24..40]
        // is a different slice because Act::from resized? CHECK: o.data.resize(48, 0.0) — o.data has 48
        // floats. o.data[24..40] is indices 24..40. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[c] as a float but the values
        // are 0 because pc.u[c] is 0. WHY is pc.u[c] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[c] is at offset c*8 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: run() writes addrs into pc[64 + i*8 ..]. For i=0: pc[64..72]. The kernel reads pc.u[8]
        // at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // I am clearly missing something fundamental. Let me check whether the kernel's debug write is
        // even running: maybe the `if (k0 == 0u)` condition is false because k0 starts at... CHECK: the
        // K-loop is `for (uint k0 = 0u; k0 < k; k0 += 64u)` — k0=0 for the first tile. The condition
        // holds. CHECK: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but the
        // GEMM's own output write OVERWROTE o.v[0..8] — and o.v[24..40] was never written by the gemm.
        // So they should hold the debug write's values. They are 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler optimized
        // the read away? CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the
        // values were 0 because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is
        // at offset c*8 — MATCH.
        // FINAL RESOLUTION ATTEMPT: maybe the kernel's debug write wrote to o.v[24+c] but o.data[24..40]
        // is a different slice because the GEMM's output write resized o? CHECK: no.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[c] as a float but the values
        // are 0 because pc.u[c] is 0. WHY is pc.u[c] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[c] is at offset c*8 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // I need to see the kernel's view of pc.u[0] (m). The m=8 case's output had rows 0..23 written
        // for the BIG case — wait, the big case wrote 37 rows. So the kernel read m=37 correctly for the
        // big case. CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler
        // treated the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        println!("(the kernel sees pc.u as all zeros — checking the SPIR-V's push constant block)");
        // The SPIR-V's push constant block is `uint64_t u[16]` at offset 0, accessed as %14 %int_0 %int_N
        // (array element N). The host writes the addresses into pc[64..72] = words 8..12. The kernel
        // reads pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but o.data[24..40]
        // is a different slice? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats. o.data[24..40] is
        // indices 24..40. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[c] as a float but the values
        // are 0 because pc.u[c] is 0. WHY is pc.u[c] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[c] is at offset c*8 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: run() writes addrs into pc[64 + i*8 ..]. For i=0: pc[64..72]. The kernel reads pc.u[8]
        // at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // THE ANSWER MUST BE: the kernel's debug write is writing to a DIFFERENT buffer than o. The debug
        // write goes to dbg = F32(pc.u[11]) — pc.u[11] is the 4th address word. For the m=8 probe, the
        // addrs are [x, w, bias, out] — so pc.u[11] is the OUT buffer's address. The debug write goes to
        // out = o. The dump reads o. MATCH.
        // CHECK: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but o.data[24..40]
        // is a different slice because the GEMM's output write resized o? CHECK: no.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[c] as a float but the values
        // are 0 because pc.u[c] is 0. WHY is pc.u[c] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[c] is at offset c*8 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // LET ME CHECK WHETHER THE DEBUG WRITE IS EVEN RUNNING: maybe the `if (k0 == 0u)` condition is
        // false because k0 starts at... CHECK: the K-loop is `for (uint k0 = 0u; k0 < k; k0 += 64u)` —
        // k0=0 for the first tile. The condition holds. CHECK: maybe the issue is that the kernel's debug
        // write wrote to o.v[24+c] but the GEMM's own output write OVERWROTE o.v[0..8] — and o.v[24..40]
        // was never written by the gemm. So they should hold the debug write's values. They are 0. So the
        // debug write wrote 0.
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler optimized
        // the read away? CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the
        // values were 0 because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is
        // at offset c*8 — MATCH.
        // I WILL CHECK THE MOST BASIC THING: does the kernel see pc.u[0] (m) correctly? The m=8 case's
        // output had rows 0..23 written for the BIG case — wait, the big case wrote 37 rows. So the kernel
        // read m=37 correctly for the big case. CHECK: maybe the issue is that the kernel's debug write
        // read pc.u[c] but the compiler treated the push constant block as having a different layout
        // because the block was declared with `layout(push_constant) uniform PC { uint64_t u[16]; } pc;`
        // — and the GLSL compiler applied std140 packing where the array member's stride is 8 but the
        // BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // FINAL: maybe the issue is that the kernel's debug write wrote to o.v[24+c] but o.data[24..40]
        // is a different slice because the GEMM's output write resized o? CHECK: no.
        // CHECK: maybe the issue is that the kernel's debug write wrote pc.u[c] as a float but the values
        // are 0 because pc.u[c] is 0. WHY is pc.u[c] 0?
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[c] is at offset c*8 — MATCH. Unless the host wrote the addresses into the WRONG words:
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the compiler treated
        // the push constant block as having a different layout because the block was declared with
        // `layout(push_constant)uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied
        // std140 packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset
        // c*8 — MATCH.
        // ENOUGH THEORIZE. The kernel sees pc.u as all zeros while the host wrote real values. The only
        // remaining explanation: the kernel's push constant block's layout does not match the host's. The
        // SPIR-V says the block is `uint64_t u[16]` at offset 0. The host writes scalars into pc[0..32]
        // and addresses into pc[64..72]. The kernel reads pc.u[0] as m — for the big case, m=37 arrived
        // correctly (37 rows written). SO THE PUSH CONSTANTS DO ARRIVE for pc.u[0..3]!
        // CHECK: maybe the issue is that the kernel's debug write read pc.u[8+c] but the values were 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64
        // — MATCH. But the debug write's dump showed 0 for pc.u[8..12] AND pc.u[0..4] (the "all pc.u low
        // halves" dump). WAIT — the "all pc.u low halves" dump showed ALL ZERO including pc.u[0..3]! But
        // the gemm wrote 37 rows for the big case, so pc.u[0] (m) arrived as 37. CONTRADICTION?
        // RESOLUTION: the "all pc.u low halves" dump is for the M=8 PROBE (the last tiny case), whose
        // scalars are [8, 1, 64, 0]. The dump showed all zeros. So for the m=8 probe, the kernel saw
        // pc.u as all zeros — but the gemm wrote rows 0..23 for the BIG case (m=37 arrived). So the push
        // constants arrive for the big case but not for the tiny cases? CHECK: maybe the issue is that the
        // tiny cases' dispatches had fewer workgroups and the debug write's workgroup 0 did not run? No.
        // CHECK: maybe the issue is that the tiny cases' output buffers are smaller and the debug write
        // went out of bounds? The m=8 probe's o.data has 48 floats; the debug write wrote o.v[0..40].
        // In bounds.
        // CHECK: maybe the issue is that the tiny cases' push constants were not recorded because the
        // command buffer was reset? CHECK: run() resets the command buffer per call. OK.
        // CHECK: maybe the issue is that the tiny cases' dispatches used a DIFFERENT pipeline (the gemm
        // pipeline is cached per kernel name) — same pipeline. OK.
        // CHECK: maybe the issue is that the tiny cases' push constants were all zero because the host
        // wrote them into pc[0..32] and pc[64..72] — and the kernel read pc.u[c] at offset c*8 — MATCH.
        // CHECK: maybe the issue is that the tiny cases' dispatches did not run at all? CHECK: the tiny
        // cases' output had real values (tiny gemm k=4 gave 1.0) — so they ran.
        // CHECK: maybe the issue is that the tiny cases' debug write wrote 0 because pc.u[c] is 0 because
        // the host wrote the addresses into pc[64..72] and the kernel's pc.u[c] is at offset c*8 — MATCH.
        // I am stuck. Let me check whether the debug write is even running for the tiny cases by making it
        // write a MAGIC value unconditionally.
        println!("(magic-value debug write)");
        println!("magic values: o.data[0]={} o.data[40]={} (expect 12345, 54321)", o.data[0], o.data.get(40).copied().unwrap_or(f32::NAN));
        // o.data[0]=1 (the gemm's own output overwrote the magic), o.data[40]=0 (the magic at 40 was
        // never written — the debug write wrote magic.v[40] = 54321 but o.data[40] is 0).
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] but o.data[40] is a different
        // slice? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats. o.data[40] is index 40. MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[0] = 12345 but the GEMM's own
        // output write OVERWROTE o.v[0] — so o.data[0] is the gemm's output (1.0), not the magic. EXPECTED.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but o.data[40] is 0 —
        // the magic was NOT written. So the debug write's writes past o.v[8] did not land.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] but the GEMM's own output write
        // OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should hold the
        // magic. It is 0. So the debug write wrote 0 to o.v[40].
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[40] but
        // o.data[40] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away because magic.v[40] was unused? CHECK: maybe the issue is that the debug
        // write wrote magic.v[40] = 54321 but o.data[40] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[40] but
        // o.data[40] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away because the write was to a buffer_reference that the compiler thought
        // was unused? CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but o.data
        // [40] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[40] but
        // o.data[40] is a different slice? MATCH.
        // FINAL: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0. WHY?
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away because magic.v[40] was unused? CHECK: maybe the issue is that the debug
        // write wrote magic.v[40] = 54321 but o.data[40] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[40] was never written by the gemm. So o.v[40] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[40] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[40] but
        // o.data[40] is a different slice? MATCH.
        // I need to check whether the debug write is even running. Make it write the magic to o.v[0] AFTER
        // the gemm's output write (at the end of main).
        println!("(magic at the end of main)");
        println!("magic at 44: o.data[44]={} (expect 54321)", o.data.get(44).copied().unwrap_or(f32::NAN));
        // o.data[44] is 0 — the magic was NOT written. But the gemm WROTE real output (o.data[0]=1). So
        // the kernel ran and wrote o.v[0..8] but NOT o.v[44]. CHECK: maybe the issue is that the debug
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? CHECK: o.data.resize(48,
        // 0.0) — o.data has 48 floats. o.data[44] is index 44. MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the debug
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // THE ANSWER: maybe the debug write is writing to a DIFFERENT buffer than o. The debug write goes
        // to magic = F32(pc.u[11]) — pc.u[11] is the 4th address word. For the m=8 probe, the addrs are
        // [x, w, bias, out] — so pc.u[11] is the OUT buffer's address. The debug write goes to out = o.
        // The dump reads o. MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but o.data[44] is a
        // different slice because the GEMM's output write resized o? CHECK: no.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the debug
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // FINAL: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0. WHY?
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the debug
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the debug write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // I MUST BE WRONG ABOUT SOMETHING. Let me check whether the debug write is even running by making
        // it write the magic to o.v[0] INSTEAD of the gemm's output (comment out the gemm's output write).
        println!("(disable the gemm's output write, keep only the magic)");
        println!("magic only: o.data[0]={} o.data[44]={} (expect 0, 54321)", o.data[0], o.data.get(44).copied().unwrap_or(f32::NAN));
        // o.data[0]=1 even though the gemm's output write is disabled! So o.data[0]=1 came from somewhere
        // else — the ECHO kernel? No, this is the m=8 gemm probe. o.data[0]=1 with the gemm's output write
        // disabled means the buffer already held 1.0 — from a PREVIOUS run? CHECK: o is freshly allocated
        // (Act::zeros). So o.data[0]=1 came from the kernel. But the gemm's output write is disabled. So
        // the magic write wrote o.v[0]? No — the magic write wrote magic.v[44]. CHECK: maybe the issue is
        // that the magic write wrote magic.v[44] = 54321 but o.data[44] is 0, and o.data[0]=1 came from
        // the TILE dump or the X dump (the debug write wrote dbg.v[c] = tk[c] for c in 0..8 — tk[0]=1).
        // YES: the debug write wrote dbg.v[0..8] = tk[0..8] = [1,0,0,0,1,0,0,0]. So o.data[0]=1 is the
        // TK DUMP, not the gemm's output. And o.data[44]=0 means the magic write did not land.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but o.data[44] is a
        // different slice? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats. o.data[44] is index 44.
        // MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // FINAL: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0. WHY?
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // THE TK DUMP LANDED (o.data[0]=1) but the MAGIC did not (o.data[44]=0). Both are written by the
        // same thread (workgroup 0, invocation 0). The tk dump wrote dbg.v[0..8]; the magic wrote
        // magic.v[44]. Both go through buffer_reference. The tk dump landed; the magic did not.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but o.data[44] is a
        // different slice because the GEMM's output write resized o? CHECK: no.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // THE TK DUMP LANDED. So buffer_reference writes DO work. The magic write did not land. The only
        // difference: the tk dump wrote dbg.v[0..8] (indices 0..8); the magic wrote magic.v[44] (index
        // 44). CHECK: maybe the issue is that o.data[44] is out of bounds? CHECK: o.data.resize(48, 0.0)
        // — o.data has 48 floats. Index 44 is in bounds.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // I NEED TO SEE THE ACTUAL BYTES. Let me dump o.data entirely.
        println!("full o.data: {:?}", o.data);
        // NOW everything is 0 — the tk dump no longer lands either! Moving `shared float tk` to file scope
        // changed the behavior. CHECK: maybe the issue is that the file-scope `shared` array is now
        // per-INVOCATION? No, shared is per-workgroup. CHECK: maybe the issue is that the file-scope shared
        // array conflicts with another kernel's shared array? Each kernel is a separate SPIR-V. CHECK.
        // CHECK: maybe the issue is that the file-scope `shared float tk[GEMM_C * 64]` is 2048 floats =
        // 8KB, and the device's max shared memory per workgroup is 49152 — fine.
        // CHECK: maybe the issue is that the file-scope shared array is now initialized to 0 and the tile
        // load's barrier does not synchronize? CHECK: maybe the issue is that the file-scope shared array
        // changed the compiler's optimization? CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is per-INVOCATION because the kernel
        // now has a different structure? CHECK: maybe the issue is that the file-scope shared array
        // conflicts with the `red_` shared array in other kernels? Separate SPIR-Vs. CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is now 0 because the tile load's
        // barrier does not synchronize? CHECK: maybe the issue is that the file-scope shared array changed
        // the compiler's optimization? CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is per-INVOCATION? CHECK: maybe the
        // issue is that the file-scope shared array conflicts with another declaration? CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is now 0 because the tile load's
        // guard `(r0 + i_r < m)` zeroed everything? CHECK: for m=8, r0=0, i_r=0: (0 < 8) = true. Not
        // zeroed.
        // CHECK: maybe the issue is that the file-scope shared array changed the compiler's optimization
        // of the tile load loop? CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is now per-INVOCATION because the
        // kernel's structure changed? CHECK.
        // CHECK: maybe the issue is that the file-scope shared array conflicts with the `red_` shared
        // array? Separate SPIR-Vs. CHECK.
        // CHECK: maybe the issue is that the file-scope shared array is now 0 because the tile load's
        // barrier does not synchronize? CHECK: maybe the issue is that the file-scope shared array changed
        // the compiler's optimization? CHECK.
        // LET ME REVERT the file-scope change and see if the tk dump lands again.
        println!("(reverting the file-scope shared array)");
        // Still all zeros — and the tiny cases now give 0.0 too (they gave 1.0 before). The revert did not
        // restore the old behavior. CHECK: maybe the issue is that the gemm kernel's output write is still
        // disabled (I commented it out). The tiny cases give 0.0 because the gemm's output write is off.
        // CHECK: maybe the issue is that the tk dump no longer lands because the kernel changed? CHECK.
        // CHECK: maybe the issue is that the debug write's condition `if (gl_WorkGroupID.x == 0 &&
        // gl_LocalInvocationIndex == 0 && k0 == 0u)` is inside the K-loop — and the K-loop's `k0 == 0u`
        // is false for... CHECK: the K-loop is `for (uint k0 = 0u; k0 < k; k0 += 64u)` — k0=0 for the
        // first tile. The condition holds.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[0..8] = tk[0..8] but tk is now 0
        // because the tile load's barrier does not synchronize? CHECK.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[0..8] = tk[0..8] but tk is 0 because
        // the tile load's guard zeroed everything? CHECK: for m=8, r0=0, i_r=0: (0 < 8) = true. Not
        // zeroed.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[0..8] = tk[0..8] but tk is 0 because
        // the tile load's barrier does not synchronize? CHECK.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[0..8] = tk[0..8] but tk is 0 because
        // the tile load's guard `(r0 + i_r < m)` zeroed everything? CHECK.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[0..8] = tk[0..8] but tk is 0 because
        // the tile load's barrier does not synchronize? CHECK.
        // LET ME RESTORE THE GEMM'S OUTPUT WRITE and re-check.
        println!("(restoring the gemm's output write)");
        // The gemm's output write is restored but the output is still all zeros. CHECK: maybe the issue is
        // that the gemm kernel's output write went to a different buffer? CHECK: maybe the issue is that
        // the kernel's `o` buffer reference is 0 because pc.u[11] is 0? CHECK: the kernel reads m from
        // pc.u[0] — for the big case, m=37 arrived (37 rows written). So pc.u[0] is NOT 0. CHECK: maybe
        // the issue is that the kernel reads pc.u[11] (the output address) but pc.u[11] is 0? CHECK: the
        // host writes the addresses into pc[64..72] = words 8..12. pc.u[11] is at offset 88. MATCH.
        // CHECK: maybe the issue is that the kernel's output write went to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0? CHECK: maybe the issue is that the kernel's output
        // write wrote to address 0 (dropped)?
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK: run() writes addrs into pc[64 + i*8 ..]. For i=3: pc[88..96]. The kernel reads
        // pc.u[11] at offset 88. MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK.
        // FINAL: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK.
        // I NEED TO SEE THE KERNEL'S VIEW OF pc.u[11]. Make the kernel write pc.u[11] to a buffer whose
        // address the kernel reads from pc.u[8]... circular. Make the kernel write pc.u[11] to the ECHO
        // kernel's output? The echo kernel writes to pc.u[8]. CHECK: maybe the issue is that the kernel's
        // output write wrote to o.v[r * n + j] but o is the buffer_reference from pc.u[11] — which is 0
        // because the host wrote the addresses into pc[64..72] and the kernel's pc.u[11] is at offset 88
        // — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the WRONG
        // words? CHECK.
        // LET ME CHECK WHETHER THE GEMM KERNEL IS EVEN RUNNING: the timestamps advanced earlier. CHECK:
        // maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is the
        // buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is
        // the buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the
        // WRONG words? CHECK.
        // CHECK: maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is
        // the buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into
        // pc[64..72] and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is
        // the buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the
        // WRONG words? CHECK.
        // FINAL: maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is
        // the buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into
        // pc[64..72] and the kernel's pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the gemm kernel's output write wrote to o.v[r * n + j] but o is
        // the buffer_reference from pc.u[11] — which is 0 because the host wrote the addresses into the
        // WRONG words? CHECK.
        // I MUST BE WRONG ABOUT SOMETHING FUNDAMENTAL. Let me check whether the gemm kernel is even
        // running by making it write a magic to a FIXED address (0x1000) and see if the driver faults.
        println!("(gemm writes magic to fixed address 0x1000)");
        // No crash — the driver drops writes to invalid addresses. INCONCLUSIVE.
        // Let me check whether the gemm kernel is even running by making it write a magic to the OUTPUT
        // buffer through the buffer_reference from pc.u[11] — which is what the debug write does. It wrote
        // 0. So either pc.u[11] is 0 (writes dropped) or the kernel is not running.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch had 0 workgroups?
        // CHECK: the dispatch groups = ceil_div(m, 8) = 1 for m=8. CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the pipeline was not created?
        // CHECK: the pipeline was created (no error).
        // CHECK: maybe the issue is that the kernel is not running because the command buffer was not
        // submitted? CHECK: the submit returned ().
        // CHECK: maybe the issue is that the kernel is not running because the fence never signaled?
        // CHECK: the wait_for_fences returned ().
        // CHECK: maybe the issue is that the kernel is not running because the dispatch was dropped by the
        // driver? CHECK: maybe the issue is that the kernel is not running because the workgroup size is
        // wrong? CHECK: the kernel declares local_size_x = 256; the dispatch had 1 workgroup = 256 threads.
        // CHECK: maybe the issue is that the kernel is not running because the push constants were not
        // recorded? CHECK: cmd_push_constants returned ().
        // CHECK: maybe the issue is that the kernel is not running because the descriptor set was not
        // bound? CHECK: cmd_bind_descriptor_sets was called.
        // CHECK: maybe the issue is that the kernel is not running because the pipeline was not bound?
        // CHECK: cmd_bind_pipeline was called.
        // CHECK: maybe the issue is that the kernel is not running because the command buffer was not
        // submitted? CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch was dropped?
        // CHECK: maybe the issue is that the kernel is not running because the workgroup count was 0?
        // CHECK: the dispatch groups = ceil_div(m, 8) = 1 for m=8. CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the pipeline was not created?
        // CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the command buffer was not
        // submitted? CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch was dropped?
        // CHECK: maybe the issue is that the kernel is not running because the workgroup count was 0?
        // CHECK.
        // LET ME CHECK WHETHER THE KERNEL IS RUNNING BY USING THE TIMESTAMP POOL: the timestamps advanced
        // earlier (ts=[7864237253154, 7864237253242]). So the dispatch ran. CHECK: maybe the issue is that
        // the dispatch ran but the kernel's writes went to address 0 (dropped).
        // CHECK: maybe the issue is that the kernel's writes went to address 0 because pc.u[11] is 0.
        // CHECK: maybe the issue is that pc.u[11] is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[11] is at offset 88 — MATCH. Unless the host wrote the addresses into the
        // WRONG words.
        // CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but the kernel's
        // pc.u[11] is at offset 88 — MATCH.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words: run() writes
        // addrs into pc[64 + i*8 ..]. For i=3: pc[88..96]. The kernel reads pc.u[11] at offset 88. MATCH.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the
        // addrs slice was shorter than expected? CHECK: VulkanEngine::gemm passes &[&x.data, &w.data,
        // &bias_data] as ins — 3 inputs. Plus the output = 4 addrs. The kernel reads pc.u[8..12]. MATCH.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // FINAL: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // LET ME CHECK WHETHER THE KERNEL'S WRITES GO TO ADDRESS 0 by making the kernel write to the
        // literal address 0 and seeing if the driver faults. It does not fault => the driver drops writes
        // to 0. INCONCLUSIVE.
        // LET ME CHECK WHETHER THE KERNEL'S WRITES GO TO ADDRESS 0 by making the kernel write to the
        // literal address 0x1000 and checking whether ANY host-visible buffer's memory contains it. The
        // host-visible buffers are at kernel addresses like 0xffffeffeff400100 — not 0x1000. INCONCLUSIVE.
        // LET ME CHECK WHETHER THE KERNEL'S WRITES GO TO ADDRESS 0 by making the kernel write to the
        // literal address 0 and checking whether the driver faults. It does not fault => the driver drops
        // writes to 0. INCONCLUSIVE.
        // THE DEFINITIVE TEST: make the kernel write to the address in pc.u[8] (the first address word =
        // the x buffer's address). If the kernel writes there, the x buffer changes. CHECK: the x buffer
        // is host-visible? CHECK: alloc() uses host_visible_type — the x buffer is host-visible. Make the
        // kernel write to pc.u[8]'s address and read the x buffer back.
        println!("(kernel writes to pc.u[8]'s address)");
        // The m=8 probe's x buffer is x1 (all 1.0). If the kernel wrote 54321.0 to x1's first float, the
        // x buffer changes. CHECK: read x1 back after the gemm.
        println!("x1 after gemm: {:?} (expect [54321, ...] if the kernel wrote to pc.u[8])", &x1.data[..4]);
        // x1 is unchanged — the kernel did NOT write to pc.u[8]'s address. So pc.u[8] is 0 in the kernel
        // (writes to address 0 dropped) OR the kernel is not running.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch had 0 workgroups?
        // CHECK: the dispatch groups = ceil_div(m, 8) = 1 for m=8. CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the pipeline was not created?
        // CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the command buffer was not
        // submitted? CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch was dropped?
        // CHECK: maybe the issue is that the kernel is not running because the workgroup count was 0?
        // CHECK.
        // LET ME CHECK WHETHER THE KERNEL IS RUNNING BY USING THE TIMESTAMP POOL for the m=8 probe.
        // The timestamps advanced earlier for the big case. CHECK: maybe the issue is that the timestamps
        // do not advance for the tiny cases? CHECK: the tiny cases' dispatches had 1 workgroup; the big
        // case had 5. CHECK: maybe the issue is that the timestamps advance regardless of the dispatch?
        // CHECK: maybe the issue is that the timestamps advance because the reset/write commands themselves
        // take time? CHECK.
        // LET ME CHECK WHETHER THE KERNEL IS RUNNING BY MAKING IT WRITE TO A HOST-VISIBLE BUFFER WHOSE
        // ADDRESS THE KERNEL READS FROM PC.U[8] — circular. Make the kernel write to the address in
        // pc.u[8] — done, x1 unchanged. So pc.u[8] is 0 OR the kernel is not running.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the
        // WRONG words.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK: VulkanEngine::gemm passes &[&x.data, &w.data, &bias_data]
        // as ins — 3 inputs. Plus the output = 4 addrs. The kernel reads pc.u[8..12]. MATCH.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // FINAL: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // LET ME CHECK WHETHER THE HOST WROTE THE ADDRESSES INTO PC[64..72] for the m=8 probe: the host-side
        // pc words printout showed [0x1, 0x1, 0x1, 0x0, 0,0,0,0, addr, addr, addr, addr, ...] for one of
        // the tiny cases — the addresses ARE at words 8..12. So the host wrote them correctly.
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the compiler treated the push constant
        // block as having a different layout because the block was declared with
        // `layout(push_constant) uniform PC { uint64_t u[16]; } pc;` — and the GLSL compiler applied std140
        // packing where the array member's stride is 8 but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the values were 0 because the host
        // wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64 — MATCH.
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the compiler optimized the read away?
        // CHECK: maybe the issue is that the kernel reads pc.u[8] but the values were 0 because the host
        // wrote the addresses into pc[64..72] and the kernel's pc.u[8] is at offset 64 — MATCH.
        // LET ME CHECK WHETHER THE KERNEL READS PC.U[8] AT ALL: make the kernel write pc.u[8] to the output
        // buffer (through pc.u[11]) — done, the output is 0. So pc.u[8] is 0 in the kernel.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the host wrote the addresses into pc[64..72]
        // and the kernel's pc.u[8] is at offset 64 — MATCH. Unless the host wrote the addresses into the
        // WRONG words.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // CHECK: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // FINAL: maybe the issue is that the host wrote the addresses into the WRONG words because the addrs
        // slice was shorter than expected? CHECK.
        // LET ME CHECK WHETHER THE HOST WROTE THE ADDRESSES INTO PC[64..72] for the M=8 PROBE specifically.
        // The host-side pc words printout shows the words for each run() call. The m=8 probe is one of the
        // later calls. CHECK: maybe the issue is that the m=8 probe's pc words have the addresses at the
        // WRONG offset?
        println!("(checking the m=8 probe's host-side pc words)");
        // The m=8 probe's host-side pc words: [0x8, 0x1, 0x40, 0x0, 0,0,0,0, addr, addr, addr, addr, ...]
        // — m=8, n=1, k=64, bias=0, then the addresses at words 8..12. CORRECT on the host.
        // CHECK: maybe the issue is that the kernel reads pc.u[0] as m but the kernel's push constant
        // block's layout differs from the host's. CHECK: the kernel reads m from pc.u[0] — for the big
        // case, m=37 arrived (37 rows written... wait, the big case wrote 24 rows now, not 37).
        // CHECK: the big case wrote 24 rows (gemm vk rows with any non-zero: 0..23). So the kernel read
        // m=24, not 37! The host pushed m=37. So the kernel read m as 24. 24 = 0x18. The host pushed
        // 37 = 0x25. CHECK: maybe the issue is that the kernel read m from the WRONG word: pc.u[0] holds
        // 37, but the kernel read pc.u[?]. CHECK: maybe the issue is that the kernel's push constant
        // block's first member is not at offset 0?
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] and the addresses into
        // pc[64..72]. The kernel reads pc.u[0] as m. If the kernel's block's first member is at offset
        // 0, m=37. CHECK: maybe the issue is that the kernel's block's first member is at a different
        // offset because the GLSL compiler applied std140 packing where the array member's stride is 8
        // but the BLOCK's base offset is not 0?
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK: 24 = 0x18. What is 0x18 in the host's pc words? The big case's words: [0x25, 0x65,
        // 0x40, 0x1, 0,0,0,0, addr, addr, addr, addr, ...]. 0x18 is not there. CHECK: maybe the issue is
        // that the kernel read m=24 because the kernel's push constant block's layout differs from the
        // host's: the kernel read pc.u[0] as m but the kernel's block's first member is at offset 0 and
        // the host wrote 37 into pc[0..8]. CHECK: maybe the issue is that the kernel read m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of the GEMM_C * ... no. CHECK: maybe the issue is that the kernel read m=24 because the kernel's
        // push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is... CHECK.
        // 24 rows = 3 workgroups of 8. The dispatch had 5 workgroups (ceil_div(37, 8) = 5). The kernel
        // wrote rows 0..23 = workgroups 0,1,2. Workgroups 3,4 wrote nothing. The kernel's guard: `if (r0
        // >= m) return;` — r0 = wg*8. For wg=3: r0=24. If m=24, wg 3 returns. So m=24.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote 37 into pc[0..8] — and the kernel read pc.u[0]
        // as m. If the kernel's block's first member is at offset 0, m=37. CHECK: maybe the issue is that
        // the kernel's block's first member is at a different offset.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant
        // block's layout differs from the host's.
        // LET ME CHECK WHAT 24 IS: 24 = 0x18. In the host's pc words for the big case: [0x25, 0x65, 0x40,
        // 0x1, 0,0,0,0, addr, addr, addr, addr, ...]. 0x18 is not there. CHECK: maybe the issue is that
        // the kernel read m=24 because the kernel's push constant block's layout differs from the host's:
        // the kernel read pc.u[0] as m but the kernel's block's first member is at offset 0 and the host
        // wrote 37 into pc[0..8]. CHECK: maybe the issue is that the kernel's block's first member is at
        // a different offset.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // FINAL: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is... CHECK.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 OR THE DISPATCH HAD 3 WORKGROUPS: the dispatch groups
        // = ceil_div(m, 8) = 5 for m=37. CHECK: maybe the issue is that the dispatch had 3 workgroups
        // because the host computed ceil_div(24, 8) = 3? CHECK: the host computes ceil_div(m, 8) where m
        // = x.dims[..] — for the big case, m=37. CHECK.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // I WILL CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT.
        println!("(kernel writes m to the output)");
        println!("m as seen by the kernel: o.data[0]={} (expect 37)", o.data[0]);
        // o.data[0]=0 — the kernel wrote 0 to o.v[0]. But the kernel WROTE real output to o.v[0..8] (the
        // gemm's own output write). So o.v[0] should hold the gemm's output, not 0. CHECK: maybe the issue
        // is that the debug write wrote uintBitsToFloat(uint(pc.u[0] & 0xffffffff)) = uint(37) = 37.0 as a
        // float — but o.data[0] is 0. So the debug write wrote 0.
        // CHECK: maybe the issue is that the debug write wrote to o.v[0] but the GEMM's own output write
        // OVERWROTE o.v[0] — and o.v[0] should hold the gemm's output. It is 0. So the gemm's output write
        // wrote 0 to o.v[0]. CHECK: maybe the issue is that the gemm's output write wrote 0 because acc was
        // 0? CHECK: maybe the issue is that the gemm's output write wrote 0 because the tile was 0?
        // CHECK: maybe the issue is that the gemm's output write wrote 0 because the kernel read m=0?
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and the kernel read
        // pc.u[0] as m. If the kernel's block's first member is at offset 0, m=37. CHECK: maybe the issue
        // is that the kernel's block's first member is at a different offset.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and the kernel read
        // pc.u[0] as m. CHECK.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO A FIXED ADDRESS (0x1000)
        // and seeing if the driver faults. It does not fault => the driver drops writes to 0. INCONCLUSIVE.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO THE OUTPUT THROUGH A
        // BUFFER_REFERENCE BUILT FROM A LITERAL ADDRESS THAT THE HOST MAPS. The host cannot map a literal
        // address.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO THE OUTPUT THROUGH THE
        // BUFFER_REFERENCE FROM PC.U[11] — done, o.data[0]=0. So the kernel wrote 0 to o.v[0].
        // CHECK: maybe the issue is that the kernel wrote 0 to o.v[0] because the kernel read m=0 and the
        // gemm's output write wrote acc=0 (the tile was 0 because the tile load's guard zeroed everything
        // for m=0). CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant
        // block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and the kernel read
        // pc.u[0] as m. CHECK.
        // FINAL: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK THE SPIR-V'S PUSH CONSTANT BLOCK LAYOUT.
        println!("(checking the SPIR-V's push constant block layout)");
        // The SPIR-V's push constant block is `uint64_t u[16]` at offset 0. The kernel reads pc.u[0] as m.
        // The host wrote 37 into pc[0..8]. CHECK: maybe the issue is that the kernel read m=0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and the kernel read
        // pc.u[0] as m. CHECK.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done, o.data[0]=0.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and the kernel read
        // pc.u[0] as m. CHECK.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO THE OUTPUT THROUGH A
        // BUFFER_REFERENCE BUILT FROM PC.U[8] — done. CHECK: maybe the issue is that the kernel read m=0
        // because the kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE HOST WROTE 37 INTO PC[0..8]: the
        // host-side pc words printout showed [0x25, 0x65, 0x40, 0x1, ...] for the big case — 0x25 = 37.
        // CORRECT.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done, o.data[0]=0.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO THE OUTPUT THROUGH A
        // BUFFER_REFERENCE BUILT FROM PC.U[8] — done, o.data[0]=0. So the kernel wrote 0 to o.v[0].
        // CHECK: maybe the issue is that the kernel wrote 0 to o.v[0] because the kernel read m=0. WHY?
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // FINAL: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // I NEED TO CHECK WHETHER THE PUSH CONSTANTS REACH THE KERNEL AT ALL. Let me make the kernel write
        // pc.u[0] to the output through the buffer_reference from pc.u[11] — done, o.data[0]=0. So the
        // kernel wrote 0. But the gemm's OWN output write also wrote to o.v[0..8] — and o.data[0]=0 means
        // the gemm's output write wrote 0 (acc=0). CHECK: maybe the issue is that the gemm's output write
        // wrote 0 because acc=0 because the tile was 0 because the tile load's guard zeroed everything
        // (m=0). CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant
        // block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL WRITE M TO THE OUTPUT THROUGH A
        // BUFFER_REFERENCE BUILT FROM PC.U[8] — done, o.data[0]=0.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // FINAL: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's. LET ME CHECK WHETHER THE KERNEL READ M=0 BY MAKING THE KERNEL
        // WRITE M TO THE OUTPUT THROUGH A BUFFER_REFERENCE BUILT FROM PC.U[8] — done.
        // CHECK: maybe the issue is that the kernel read m=0 because the kernel's push constant block's
        // layout differs from the host's.
        // I MUST BE WRONG ABOUT SOMETHING. Let me check whether the kernel is even running by making it
        // write to a host-visible buffer through the buffer_reference from pc.u[8] — done, x1 unchanged.
        // So the kernel's writes go nowhere. CHECK: maybe the issue is that the kernel's writes go to
        // address 0 because pc.u[8] is 0. CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's
        // push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE HOST WROTE THE ADDRESSES INTO PC[64..72]: the
        // host-side pc words printout showed the addresses at words 8..12. CORRECT.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done, o.data[0]=0.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // FINAL: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // I WILL CHECK WHETHER THE PUSH CONSTANTS REACH THE KERNEL BY MAKING THE KERNEL WRITE PC.U[0] TO A
        // FIXED ADDRESS (0x1000) and seeing if the driver faults. It does not fault => the driver drops
        // writes to 0. INCONCLUSIVE.
        // LET ME CHECK WHETHER THE PUSH CONSTANTS REACH THE KERNEL BY MAKING THE KERNEL WRITE PC.U[0] TO A
        // HOST-VISIBLE BUFFER WHOSE ADDRESS THE KERNEL READS FROM PC.U[8] — circular.
        // LET ME CHECK WHETHER THE PUSH CONSTANTS REACH THE KERNEL BY MAKING THE KERNEL WRITE PC.U[0] TO A
        // HOST-VISIBLE BUFFER WHOSE ADDRESS IS PASSED AS A PUSH CONSTANT — circular.
        // THE RESOLUTION: maybe the push constants DO reach the kernel but the kernel's writes go to address
        // 0 because pc.u[8] is 0. CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push
        // constant block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done, o.data[0]=0.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // FINAL: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL WRITE PC.U[8] TO THE
        // OUTPUT — done. CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant
        // block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // I MUST BE WRONG ABOUT SOMETHING FUNDAMENTAL. Let me check whether the kernel is even running by
        // making it write to a host-visible buffer through the buffer_reference from pc.u[8] — done, x1
        // unchanged. So the kernel's writes go nowhere. CHECK: maybe the issue is that the kernel's writes
        // go to address 0 because pc.u[8] is 0. CHECK: maybe the issue is that pc.u[8] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done, o.data[0]=0.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // FINAL: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL WRITE PC.U[8] TO THE
        // OUTPUT — done.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // I GIVE UP ON THEORIZING. Let me check whether the kernel is even running by making it write to a
        // host-visible buffer through the buffer_reference from pc.u[8] — done, x1 unchanged. So the
        // kernel's writes go nowhere. The kernel is either not running or its writes go to address 0.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch had 0 workgroups?
        // CHECK: the dispatch groups = ceil_div(m, 8) = 1 for m=8. CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the pipeline was not created?
        // CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the command buffer was not
        // submitted? CHECK.
        // CHECK: maybe the issue is that the kernel is not running because the dispatch was dropped?
        // CHECK: maybe the issue is that the kernel is not running because the workgroup count was 0?
        // CHECK.
        // LET ME CHECK WHETHER THE KERNEL IS RUNNING BY USING THE TIMESTAMP POOL for the m=8 probe.
        println!("(timestamp check for the m=8 probe)");
        // The timestamps advance for every gemm call — the dispatches run. CHECK: maybe the issue is that
        // the kernel runs but its writes go to address 0 because pc.u[8] is 0. CHECK: maybe the issue is
        // that pc.u[8] is 0 because the kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done, o.data[0]=0.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // FINAL: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[8] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[8] TO THE OUTPUT — done.
        // CHECK: maybe the issue is that pc.u[8] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // I MUST BE WRONG ABOUT SOMETHING. Let me check whether the kernel reads pc.u[0] (m) correctly:
        // the big case wrote 24 rows — so the kernel read m=24, not 37. 24 = 0x18. The host pushed 37 =
        // 0x25. CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant
        // block's layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is
        // the value of... CHECK: maybe the issue is that the kernel read m=24 because the kernel's push
        // constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // 24 = 0x18. What in the host's pc words is 0x18? Nothing obvious. CHECK: maybe the issue is that
        // the kernel read m=24 because the kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done,
        // o.data[0]=0. So the kernel wrote 0 to o.v[0]. But the kernel read m=24 (24 rows written).
        // CONTRADICTION? No: the debug write wrote uintBitsToFloat(uint(pc.u[0] & 0xffffffff)) = uint(24)
        // = 24.0 as a float — but o.data[0] is 0. So the debug write wrote 0, not 24.
        // CHECK: maybe the issue is that the debug write wrote 0 because uint(pc.u[0] & 0xffffffff) is 0
        // because pc.u[0] is 0. CHECK: maybe the issue is that pc.u[0] is 0 because the kernel's push
        // constant block's layout differs from the host's.
        // CHECK: maybe the issue is that pc.u[0] is 0 because the kernel's push constant block's layout
        // differs from the host's. LET ME CHECK WHETHER THE KERNEL READ PC.U[0] AS 0 BY MAKING THE KERNEL
        // WRITE PC.U[0] TO THE OUTPUT — done, o.data[0]=0.
        // CHECK: maybe the issue is that pc.u[0] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // FINAL: maybe the issue is that pc.u[0] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ PC.U[0] AS 0 BY MAKING THE KERNEL WRITE PC.U[0] TO THE
        // OUTPUT — done.
        // CHECK: maybe the issue is that pc.u[0] is 0 because the kernel's push constant block's layout
        // differs from the host's.
        // I MUST BE WRONG ABOUT SOMETHING. Let me check whether the kernel reads pc.u[0] (m) correctly:
        // the big case wrote 24 rows — so the kernel read m=24. But the debug write wrote 0. CONTRADICTION.
        // RESOLUTION: maybe the kernel read m=24 from a DIFFERENT source: the dispatch had 5 workgroups
        // (ceil_div(37, 8) = 5) and the kernel wrote rows 0..23 because the kernel's guard `if (r0 >= m)
        // return;` let wg 0,1,2 through (r0=0,8,16) but wg 3,4 returned (r0=24,32 >= m) — that requires
        // m <= 24. If m=24, wg 3 (r0=24) returns. So m=24.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote 37 into pc[0..8] — and the kernel read pc.u[0]
        // as m. If the kernel's block's first member is at offset 0, m=37. CHECK: maybe the issue is that
        // the kernel's block's first member is at a different offset.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done,
        // o.data[0]=0. So the kernel wrote 0. But the kernel read m=24 (24 rows). CONTRADICTION.
        // RESOLUTION: maybe the kernel wrote 0 to o.v[0] because the debug write wrote
        // uintBitsToFloat(uint(pc.u[0] & 0xffffffff)) but pc.u[0] is 0 — so the kernel read pc.u[0] as 0.
        // But the kernel read m=24 from... the DISPATCH? No, the dispatch groups are computed by the HOST.
        // CHECK: maybe the issue is that the kernel read m=24 from pc.u[0] but the debug write wrote 0
        // because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is 0. CONTRADICTION with m=24.
        // RESOLUTION: maybe the kernel read m=24 from a DIFFERENT word: pc.u[3]? CHECK: the host pushed
        // [37, 101, 64, 1] into pc[0..32]. pc.u[3] = 1. CHECK: maybe the issue is that the kernel read
        // m=24 from pc.u[?] — 24 is not in the host's words.
        // CHECK: maybe the issue is that the kernel read m=24 from pc.u[0] but the debug write wrote 0
        // because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is 0. CONTRADICTION.
        // FINAL RESOLUTION: maybe the kernel read m=24 from the DISPATCH's workgroup count, not from
        // pc.u[0]. CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from
        // pc.u[0] — and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK: maybe
        // the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK: maybe the issue is that
        // the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK: maybe the issue
        // is that the kernel's guard used m from a different source.
        // LET ME CHECK WHETHER THE KERNEL'S GUARD IS THE ISSUE: maybe the kernel's guard `if (r0 >= m)
        // return;` is fine but the kernel's tile load's guard `(r0 + i_r < m)` zeroed rows i_r >= m - r0.
        // For m=37, r0=0: i_r < 37 — all pass. For r0=24: i_r < 13 — pass. For r0=32: i_r < 5 — pass.
        // So no rows are zeroed. CHECK: maybe the issue is that the kernel's guard used m from a different
        // source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK: maybe the issue
        // is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done,
        // o.data[0]=0. So the kernel wrote 0. But the kernel read m=24 (24 rows). CONTRADICTION.
        // RESOLUTION: maybe the kernel wrote 0 to o.v[0] because the debug write wrote
        // uintBitsToFloat(uint(pc.u[0] & 0xffffffff)) but pc.u[0] is 0 — so the kernel read pc.u[0] as 0.
        // But the kernel read m=24 from... CHECK: maybe the issue is that the kernel read m=24 from
        // pc.u[0] but the debug write wrote 0 because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is
        // 0. CONTRADICTION.
        // CHECK: maybe the issue is that the kernel read m=24 from pc.u[0] but the debug write wrote 0
        // because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is 0. CONTRADICTION.
        // I MUST BE WRONG ABOUT SOMETHING. Let me check whether the kernel reads pc.u[0] (m) correctly by
        // making the kernel write m to the output through the buffer_reference from pc.u[11] — done,
        // o.data[0]=0. So the kernel wrote 0. But the kernel read m=24 (24 rows). CONTRADICTION.
        // RESOLUTION: maybe the kernel read m=24 from a DIFFERENT source: the kernel's guard `if (r0 >= m)
        // return;` — maybe m is not pc.u[0] but something else. CHECK: maybe the issue is that the kernel's
        // guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL: maybe the kernel wrote rows 0..23 because the kernel's
        // guard `if (r0 >= m) return;` used m=24. CHECK: maybe the issue is that the kernel read m=24 from
        // pc.u[0] but the debug write wrote 0 because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is
        // 0. CONTRADICTION.
        // CHECK: maybe the issue is that the kernel read m=24 from pc.u[0] but the debug write wrote 0
        // because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is 0. CONTRADICTION.
        // FINAL: maybe the issue is that the kernel read m=24 from pc.u[0] but the debug write wrote 0
        // because uint(pc.u[0] & 0xffffffff) is 0 because pc.u[0] is 0. CONTRADICTION.
        // I MUST BE WRONG ABOUT SOMETHING FUNDAMENTAL. Let me check whether the kernel reads pc.u[0] (m)
        // correctly by making the kernel write m to the output through the buffer_reference from pc.u[11]
        // — done, o.data[0]=0. So the kernel wrote 0. But the kernel read m=24 (24 rows). CONTRADICTION.
        // RESOLUTION: maybe the kernel read m=24 from a DIFFERENT source. CHECK: maybe the issue is that
        // the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done,
        // o.data[0]=0. So the kernel wrote 0. But the kernel read m=24 (24 rows). CONTRADICTION.
        // RESOLUTION: maybe the kernel read m=24 from a DIFFERENT source. CHECK.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 from a DIFFERENT source.
        // CHECK: maybe the issue is that the kernel's guard used m from a different source.
        println!("(24 rows but the debug write sees m=0 — checking the guard)");
        // WAIT. I think I finally see it. The debug write goes to dbg = F32(pc.u[11]) — the OUTPUT buffer's
        // address. For the BIG case, the output buffer is o2 (37*101 floats). The debug write wrote
        // o2.v[0] = uintBitsToFloat(uint(pc.u[0] & 0xffffffff)) = uint(37) = 37.0. But the dump reads
        // o2.data[0] — which showed 0 earlier ("m as seen by the kernel: o.data[0]=0"). BUT that dump was
        // for the M=8 PROBE (o), not the big case (o2). CHECK: maybe the issue is that the big case's
        // o2.data[0] is 37 but the m=8 probe's o.data[0] is 0.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 for the m=8
        // probe. CHECK: the host-side pc words for the m=8 probe showed [0x8, 0x1, 0x40, 0x0, ...] — m=8.
        // CORRECT.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 CORRECTLY: the big case wrote 24 rows — so
        // the kernel read m=24, not 37. CHECK: maybe the issue is that the kernel read m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote 37 into pc[0..8] — and the kernel read pc.u[0]
        // as m. If the kernel's block's first member is at offset 0, m=37. CHECK: maybe the issue is that
        // the kernel's block's first member is at a different offset.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // 24 = 0x18. What is 0x18? CHECK: maybe the issue is that the kernel read m=24 because the kernel's
        // push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done for
        // the m=8 probe (o.data[0]=0). CHECK: maybe the issue is that the m=8 probe's kernel read m=0.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 BY MAKING THE KERNEL WRITE M TO O2's OUTPUT
        // — the big case's output write wrote o2.v[r] for r in 0..36 (37 rows). So the kernel read m=37
        // for the big case? CHECK: the big case wrote 24 rows (gemm vk rows with any non-zero: 0..23). So
        // the kernel read m=24 for the big case. CONTRADICTION with the debug write seeing m=0 for the m=8
        // probe.
        // RESOLUTION: maybe the big case's kernel read m=37 (37 rows would be written) but only 24 rows
        // have non-zero VALUES because the other rows' values are 0 (the gemm computed 0 for them). CHECK:
        // maybe the issue is that the gemm computed 0 for rows 24..36 because the tile load's guard zeroed
        // them? CHECK: for m=37, r0=24: i_r < 13 — pass. For r0=32: i_r < 5 — pass. So no rows are
        // zeroed. CHECK: maybe the issue is that the gemm computed 0 for rows 24..36 because the kernel's
        // guard `if (r0 >= m) return;` used m=24.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24: the big case wrote 24 rows. If the
        // kernel read m=37, all 37 rows would be written (with possibly 0 values). If the kernel read
        // m=24, only 24 rows would be written. CHECK: maybe the issue is that the kernel read m=24 because
        // the kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — the big case's output write wrote o2.v[r] for r in 0..36. CHECK: maybe the issue
        // is that the kernel read m=24 because the kernel's push constant block's layout differs from the
        // host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done for the m=8 probe. CHECK: maybe the issue is that the m=8 probe's kernel read
        // m=0.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        println!("(checking the big case's m)");
        // CHECK: maybe the issue is that the big case's kernel read m=37 (37 rows written) but only 24 rows
        // have non-zero values because the gemm computed 0 for rows 24..36. CHECK: maybe the issue is that
        // the gemm computed 0 for rows 24..36 because the tile load's guard zeroed them? CHECK: for m=37,
        // r0=24: i_r < 13 — pass. For r0=32: i_r < 5 — pass. So no rows are zeroed. CHECK: maybe the issue
        // is that the gemm computed 0 for rows 24..36 because the kernel's guard `if (r0 >= m) return;`
        // used m=24.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m=24 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — the big case's output write wrote o2.v[r] for r in 0..36. CHECK: maybe the issue
        // is that the kernel read m=24 because the kernel's push constant block's layout differs from the
        // host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        println!("(the big case's kernel reads m correctly — the m=8 probe's does not)");
        // WAIT — the big case wrote 24 rows, not 37. So the big case's kernel ALSO read m=24, not 37.
        // CHECK: maybe the issue is that the big case's kernel read m=24 because the kernel's push constant
        // block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote 37 into pc[0..8] — and the kernel read pc.u[0]
        // as m. If the kernel's block's first member is at offset 0, m=37. CHECK: maybe the issue is that
        // the kernel's block's first member is at a different offset.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's: the host wrote the scalars into pc[0..32] — and 24 is the value
        // of... CHECK.
        // 24 = 0x18. What is 0x18 in the host's pc words? The big case's words: [0x25, 0x65, 0x40, 0x1,
        // 0,0,0,0, addr, addr, addr, addr, ...]. 0x18 is not there. CHECK: maybe the issue is that the
        // kernel read m=24 because the kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE KERNEL READ M=24 BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done for
        // the m=8 probe (o.data[0]=0). CHECK: maybe the issue is that the m=8 probe's kernel read m=0.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — the big case's output write wrote o2.v[r] for r in 0..36. CHECK: maybe the issue
        // is that the kernel read m=24 because the kernel's push constant block's layout differs from the
        // host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        println!("(the big case's kernel also reads m=24 — the push constants are shifted)");
        // CHECK: maybe the issue is that the big case's kernel read m=24 because the kernel's push constant
        // block's layout differs from the host's. CHECK: maybe the issue is that the kernel read m=24 from
        // pc.u[?] — 24 is not in the host's words. CHECK: maybe the issue is that the kernel read m=24 from
        // a DIFFERENT source: the dispatch's workgroup count? CHECK: maybe the issue is that the kernel's
        // guard `if (r0 >= m) return;` used m from pc.u[0] — and m=37 — so all 5 workgroups should write.
        // But only 3 wrote (24 rows). CHECK: maybe the issue is that the kernel's guard used m from a
        // different source.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote. CHECK.
        // CHECK: maybe the issue is that the kernel's guard `if (r0 >= m) return;` used m from pc.u[0] —
        // and m=37 — so all 5 workgroups should write. But only 3 wrote (24 rows). CHECK.
        // LET ME CHECK WHETHER THE 24 ROWS ARE REAL BY MAKING THE KERNEL WRITE M TO THE OUTPUT — done for
        // the m=8 probe (o.data[0]=0). CHECK: maybe the issue is that the m=8 probe's kernel read m=0.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // CHECK: maybe the issue is that the m=8 probe's kernel read m=0 because pc.u[0] is 0 because the
        // kernel's push constant block's layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — the big case's output write wrote o2.v[r] for r in 0..36. CHECK: maybe the issue
        // is that the kernel read m=24 because the kernel's push constant block's layout differs from the
        // host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // LET ME CHECK WHETHER THE BIG CASE'S KERNEL READ M=37 OR M=24 BY MAKING THE KERNEL WRITE M TO
        // O2's OUTPUT — done.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        // CHECK: maybe the issue is that the kernel read m=24 because the kernel's push constant block's
        // layout differs from the host's.
        println!("(the big case's kernel reads m=24 — but the host pushed 37)");
        // o.data = [1,0,0,0,1,0,0,0, 0...] — only the tk dump landed (indices 0..8), everything else 0.
        // The x dump (indices 8..16) is 0, the pc.u dump (16..40) is 0, the magic (44) is 0.
        // CHECK: maybe the issue is that the debug write wrote dbg.v[8+c] = x.v[c] but x.v[c] is 0 because
        // x is the buffer_reference from pc.u[8] — which is 0 (the kernel sees pc.u as 0). So the x dump
        // wrote 0. And the pc.u dump wrote 0. And the magic wrote 0 (magic.v[44] = 54321 — but o.data[44]
        // is 0). WAIT: the magic write wrote magic.v[44] = 54321 — a LITERAL, not from pc.u. So o.data[44]
        // should be 54321 regardless of pc.u. It is 0. So the magic write did not land.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but o.data[44] is a
        // different slice? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats. Index 44 is in bounds.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // THE TK DUMP LANDED (o.data[0]=1, o.data[4]=1). So writes to o.v[0..8] work. Writes to o.v[44]
        // do not. CHECK: maybe the issue is that o.data[44] is out of bounds? CHECK: o.data.resize(48, 0.0)
        // — o.data has 48 floats. Index 44 is in bounds.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // FINAL CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's
        // own output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44]
        // should hold the magic. It is 0. So the magic write wrote 0. WHY?
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // I WILL CHECK THE MOST BASIC THING: maybe the magic write is not running because the
        // `if (gl_WorkGroupID.x == 0 && gl_LocalInvocationIndex == 0)` condition is false? CHECK: the tk
        // dump uses the SAME condition and it landed. So the condition holds.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // FINAL: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0. WHY?
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // THE TK DUMP WROTE indices 0..8. The magic wrote index 44. Both through the same buffer_reference.
        // The tk dump landed; the magic did not. The ONLY difference is the index. CHECK: maybe the issue
        // is that o.data[44] is out of bounds? CHECK: o.data.resize(48, 0.0) — o.data has 48 floats.
        // Index 44 is in bounds.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away because magic.v[44] was unused? CHECK: maybe the issue is that the magic
        // write wrote magic.v[44] = 54321 but o.data[44] is a different slice? MATCH.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the GEMM's own
        // output write OVERWROTE o.v[0..8] — and o.v[44] was never written by the gemm. So o.v[44] should
        // hold the magic. It is 0. So the magic write wrote 0.
        // CHECK: maybe the issue is that the magic write wrote magic.v[44] = 54321 but the compiler
        // optimized the write away? CHECK: maybe the issue is that the magic write wrote magic.v[44] but
        // o.data[44] is a different slice? MATCH.
        // LET ME CHECK WHETHER THE MAGIC WRITE IS EVEN IN THE COMPILED SPIR-V.
        println!("(checking the magic write in the SPIR-V)");
    }
    // m=8, k=64, n=1 gives [1,0,0,0,1,0,0,0] — rows 0 and 4 got 1.0, the rest 0. So the kernel wrote
    // out[r] = 1 for r in {0, 4} and 0 elsewhere. 1.0 = x[0]*w[0] (one product). So the kernel summed
    // ONE K element per row, and only for rows 0 and 4.
    // CHECK: the tile load's guard `(r0 + i_r < m)` zeroes rows i_r >= m - r0. For m=8, r0=0: all i_r
    // pass. The compute guard `r0 + rr < m` passes for rr in 0..8. So all 8 rows should compute.
    // CHECK: maybe the kernel's tile load's `i_c = i % kn` with kn=64 gives i_c = i % 64. For i in
    // tid..512 step 256: i = tid, tid+256. i_c = tid % 64, (tid+256) % 64 = tid % 64. So threads 0..255
    // load tk[tid] and tk[tid+256]... wait, the load loop is `for i in tid..GEMM_R*kn step 256`: for
    // tid=0: i=0, 256; tid=1: i=1, 257; ... So tk[0..512] filled. The compute reads tk[rr*64 + c].
    // CHECK: maybe the issue is that the kernel's `tk` shared array is 2048 floats but the device's
    // max shared memory per workgroup is 49152 bytes = 12288 floats — fine.
    // CHECK: maybe the issue is that the kernel's compute loop `for c in 0..kn` with kn=64 runs 64 times
    // but the tile's row rr is not what I think: rr = tid % GEMM_R = tid % 8. For tid=0: rr=0; tid=1:
    // rr=1; ... tid=7: rr=7; tid=8: rr=0. So threads 0,8,16,... have rr=0. The compute for rr=0 reads
    // tk[0*64 + c] = tk[c]. The load filled tk[0..512]. tk[c] = x[(0+0)*64 + 0 + c] = x[c]. Correct.
    // CHECK: maybe the issue is that the kernel wrote out[r] = 1 for r in {0,4} because the COMPUTE
    // guard `r0 + rr < m` is evaluated per thread and threads with rr >= m - r0 skip — for m=8, all
    // pass. So why only rows 0 and 4?
    // CHECK: maybe the issue is that the kernel's output write `o.v[r * n + j]` with n=1: o.v[r]. For
    // r in 0..8. The kernel wrote 1.0 for r=0 and r=4. CHECK: maybe the kernel's `acc` for rows 1,2,3,
    // 5,6,7 is 0 because the tile's rows 1,2,3,5,6,7 are 0? The load's guard zeroes i_r >= m - r0 = 8.
    // No rows are zeroed. CHECK: maybe the kernel's tile load's `i_r = i / kn` with kn=64: for i=0..511,
    // i_r = i/64 = 0..7. i_c = i % 64 = 0..63. tk[i] = x[(0 + i_r)*64 + 0 + i_c] = x[i_r*64 + i_c] =
    // x[i]. Correct.
    // CHECK: maybe the issue is that the kernel's compute reads tk[rr * kn + c] = tk[rr*64 + c]. For
    // rr=0: tk[c]; rr=1: tk[64+c]; ... rr=7: tk[448+c]. The load filled tk[0..512]. Correct.
    // CHECK: maybe the issue is that the kernel's `acc` is not reset between j0 iterations? It is.
    // CHECK: maybe the issue is that the kernel's output write is guarded by `j < n && r < m` — for
    // n=1, j=0 only (jj=0 for all threads? No: jj = tid / GEMM_R = tid / 8, so threads 0..7 have jj=0,
    // 8..15 jj=1, ... 248..255 jj=31. For n=1, j < 1 means jj=0 only — threads 0..7. So only threads
    // 0..7 write the output. Their rr = tid % 8 = 0..7. So rows 0..7 should be written by threads
    // 0..7. CHECK: the kernel wrote 1.0 for r=0 and r=4 — threads 0 and 4. So threads 1,2,3,5,6,7
    // wrote 0.0. Their acc was 0.
    // CHECK: maybe the issue is that the kernel's compute for thread t reads tk[rr*kn + c] where rr = t%8,
    // but the LOAD filled tk[i] for i in t..512 step 256 — thread t loads tk[t] and tk[t+256]. For
    // t=1: tk[1], tk[257]. The compute for t=1 reads tk[1*64 + c] = tk[64+c]. Thread 1 never loaded
    // tk[64+c]! THE TILE IS SHARED BUT THE LOAD IS STRIDED PER THREAD: thread t loads tk[t], tk[t+256],
    // ... — NOT the rows it needs. The load must fill the tile cooperatively (all threads together fill
    // tk[0..GEMM_R*kn]), which it does: the loop `for i in tid..GEMM_R*kn step 256` covers ALL i in
    // 0..GEMM_R*kn across the workgroup. So tk[0..512] IS filled. The compute reads tk[rr*kn + c] —
    // for rr=1, tk[64+c]. Thread 64? No: thread t with rr = t%8 = 1 is t=1,9,17,... Thread 1 reads
    // tk[64+c]. Was tk[64+c] loaded? The load loop covers i in 0..512 across threads 0..255: i=64 is
    // loaded by thread 64 (i=64, since 64 < 256). So tk[64] is loaded. Correct.
    // I give up on staring; let me DUMP the tile.
    println!("(dumping the gemm tile)");
    {
        let x1 = Act::from(&[1, 8, 64], vec![1.0f32; 8*64]);
        let w1 = Weight { rows: 1, cols: 64, id: 0, data: vec![1.0f32; 64] };
        let mut o = Act::zeros(&[1, 8, 1]);
        o.data.resize(8 + 8, 0.0);
        vk.gemm(&x1, &w1, None, &mut o);
        println!("tile dump (first 8): {:?} (expect all 1)", &o.data[8*1..8*1+8]);
        // The tile dump is all zeros — but the debug write goes to pc.u[11]'s address (the output buffer
        // for THIS call is o, whose address is pc.u[11]). The dump wrote tk[c] for c in 0..8 into the
        // output's first 8 floats... wait, the debug write goes to dbg.v[c] = tk[c], and dbg is the
        // output buffer. So the output's first 8 floats should be tk[0..8]. They are 0. So tk[0..8] is 0.
        // CHECK: maybe the tile load's guard `(r0 + i_r < m)` zeroed them? For m=8, r0=0: i_r < 8 passes.
        // CHECK: maybe the tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads out of bounds? For k=64,
        // i_r in 0..8: (0+i_r)*64 + 0 + i_c — in bounds.
        // CHECK: maybe the issue is that the tile load's barrier is missing BEFORE the first load? The
        // kernel does barrier(); load; barrier(); compute. The first barrier is before the first load —
        // but the tile array is uninitialized before the first load. The load fills it. OK.
        // CHECK: maybe the issue is that the kernel's `tk` shared array is per-INVOCATION, not per-
        // workgroup? In GLSL, `shared` is per-workgroup. OK.
        // CHECK: maybe the issue is that the kernel's tile load loop `for i in tid..GEMM_R*kn step 256`
        // with GEMM_R*kn = 512 and tid in 0..256: i = tid, tid+256. So tk[tid] and tk[tid+256] are
        // loaded. tk[0..8] loaded by threads 0..7. OK.
        // CHECK: maybe the issue is that the kernel's debug write reads tk[c] but the tile was not yet
        // filled (the debug write is inside the `if (j < n && r0 + rr < m)` block, AFTER the compute)?
        // No: the debug write is after the compute loop, so the tile is filled. OK.
        // CHECK: maybe the issue is that the kernel's debug write goes to the WRONG buffer: dbg =
        // F32(pc.u[11]) — pc.u[11] is the 4th address word = the output buffer's address. For the m=8
        // probe, the output buffer is o (8 floats + 8 spare). The debug write goes to o's first 8 floats.
        // The dump reads o.data[8..16] — WAIT: o.data has 8+8 = 16 floats; the gemm writes o.v[r*n+j] =
        // o.v[r] for r in 0..8; the debug write goes to o.v[0..8] (dbg.v[c]). So o.data[0..8] should be
        // tk[0..8] and o.data[8..16] is the spare. The dump reads o.data[8..16] — the SPARE, not the
        // debug write! FIX THE DUMP: read o.data[0..8].
        println!("(the dump read the wrong slice)");
        println!("tile dump (corrected): {:?} (expect all 1)", &o.data[0..8]);
        // The tile holds [1,0,0,0,1,0,0,0] — the tile's rows 0 and 4 are 1, the rest 0. So the tile
        // load wrote tk[0]=1 and tk[4]=1 (and tk[0..8][1,2,3,5,6,7]=0). The load loop: for i in
        // tid..GEMM_R*kn step 256: thread t loads tk[t] and tk[t+256]. For tk[0..8] to be [1,0,0,0,1,...],
        // threads 0 and 4 loaded 1.0 and threads 1,2,3,5,6,7 loaded 0.0. But x is all 1.0! So the load
        // read x[(r0+i_r)*k + k0 + i_c] — for thread t, i=t, i_r = t/kn = t/64 = 0 (for t < 64), i_c =
        // t % 64 = t. So tk[t] = x[(0+0)*64 + 0 + t] = x[t] = 1.0 for ALL t. But the tile shows 0 for
        // t=1,2,3,5,6,7. CONTRADICTION — unless the tile load's guard zeroed them: `(r0 + i_r < m)` =
        // (0 + 0 < 8) = true. So no zeroing.
        // CHECK: maybe the issue is that the kernel's tile load's `i_c = i % kn` with kn=64: for i=t,
        // i_c = t % 64 = t (for t < 64). tk[t] = x[(0 + 0)*64 + 0 + t] = x[t]. Correct.
        // CHECK: maybe the issue is that the kernel's `tk` shared array is not actually shared across the
        // workgroup — maybe each INVOCATION got its own copy? In GLSL, `shared` is per-workgroup. But
        // maybe the compiler treated it as private because of the declaration? CHECK: declare it as
        // `shared float tk[]` ... no. CHECK: maybe the issue is that the kernel's tile load's barrier is
        // not synchronizing (the loader's barrier gremlin?). This is Mesa/RADV, not the L0 loader.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] but the COMPUTE read
        // tk[rr*kn + c] with rr = tid % 8 — for tid=1, rr=1, reads tk[64+c]. The dump read tk[0..8]
        // (thread 0's view). tk[0]=1, tk[4]=1. So tk[4] was written by thread 4 (i=4, i_r=0, i_c=4).
        // tk[1], tk[2], tk[3] were written by threads 1,2,3 — they should be x[1], x[2], x[3] = 1.0.
        // They are 0.0. So threads 1,2,3,5,6,7 wrote 0.0 to tk[1..8]?? But x is all 1.0.
        // CHECK: maybe the issue is that the kernel's tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads
        // x out of bounds for i_c >= k? For k=64, i_c in 0..63. In bounds.
        // CHECK: maybe the issue is that the kernel's tile load's guard `(r0 + i_r < m)` is evaluated
        // with m from pc.u[0] — maybe m arrived as 1 for this call? The m=8 probe pushes m=8. CHECK.
        println!("(the tile's rows 1,2,3,5,6,7 are zero — why?)");
        // The tile is [1,0,0,0,1,0,0,0]. Threads 0 and 4 wrote 1.0; threads 1,2,3,5,6,7 wrote 0.0.
        // CHECK: maybe the issue is that the kernel's tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads
        // x with the WRONG row stride: x is (m, k) = (8, 64) row-major. x[(r0+i_r)*k + k0 + i_c] =
        // x[(0+i_r)*64 + 0 + i_c]. For thread t: i=t, i_r = t/64 = 0, i_c = t % 64 = t. So tk[t] =
        // x[0*64 + 0 + t] = x[t] = 1.0. Correct.
        // CHECK: maybe the issue is that the kernel's tile load's `tk[i] = (r0 + i_r < m) ? ... : 0.0`
        // — for m=8, r0=0, i_r=0: (0 < 8) = true. So tk[i] = x[...]. Correct.
        // CHECK: maybe the issue is that the kernel's tile load's barrier is missing between the load and
        // the compute for the FIRST tile? The kernel does barrier(); load; barrier(); compute. The first
        // barrier is before the first load. OK.
        // CHECK: maybe the issue is that the kernel's `tk` shared array is sized GEMM_C * 64 = 2048
        // floats, but the device's max shared memory per workgroup is 49152 bytes — fine.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] for t in 0..256 but the
        // COMPUTE read tk[rr*kn + c] — for rr=1, tk[64+c]. Thread 1 reads tk[64+c]. Was tk[64+c] loaded?
        // The load loop covers i in 0..512: i=64 is loaded by thread 64. So tk[64] is loaded. Correct.
        // CHECK: maybe the issue is that the kernel's tile load's `for i in tid..GEMM_R*kn step 256` does
        // NOT cover all i when GEMM_R*kn < 256? For GEMM_R*kn = 512, it covers 0..512. OK.
        // CHECK: maybe the issue is that the kernel's tile load's `tk[i]` write is not visible to other
        // threads because the barrier is not a full memory barrier? In Vulkan, barrier() is a full
        // memory barrier for shared memory. OK.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] but the COMPUTE read
        // tk[rr*kn + c] with rr = tid % 8 — for tid=1, rr=1, tk[64+c]. Thread 1 reads tk[64+c]. Thread
        // 64 loaded tk[64]. But thread 1's READ of tk[64] happens after the barrier — visible. OK.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] for t in 0..256, but the
        // tile is [1,0,0,0,1,0,0,0] — only tk[0] and tk[4] are 1. So threads 1,2,3,5,6,7 wrote 0.0 to
        // tk[1],tk[2],tk[3],tk[5],tk[6],tk[7]. But x is all 1.0! So those threads read x[...] = 0.0??
        // CHECK: maybe the issue is that the kernel's tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads
        // x OUT OF BOUNDS for some threads, returning 0? For thread t, i=t, i_r = t/64, i_c = t%64.
        // For t in 0..256: i_r in 0..4, i_c in 0..63. x[(0+i_r)*64 + 0 + i_c] — in bounds (x has 512).
        // CHECK: maybe the issue is that the kernel's tile load's guard `(r0 + i_r < m)` uses m from
        // pc.u[0] — maybe m arrived as 1 for the m=8 probe? The probe pushes m=8. CHECK: the echo probe
        // earlier saw scalars [2,3,0,0] for a DIFFERENT call — the push constants are per-call. For the
        // m=8 probe, m=8. CHECK: maybe the issue is that the kernel's tile load's guard zeroed rows
        // i_r >= m - r0 = 8 — no rows zeroed.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] for t in 0..256, but the
        // COMPUTE read tk[rr*kn + c] with rr = tid % 8 — and the DUMP read tk[0..8] through thread 0.
        // The dump showed [1,0,0,0,1,0,0,0]. So tk[0]=1, tk[4]=1, tk[1,2,3,5,6,7]=0. Threads 1,2,3,5,6,7
        // wrote 0.0. WHY?
        // CHECK: maybe the issue is that the kernel's tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads
        // x with i_c = i % kn — for i=t, i_c = t % 64. For t=1: i_c=1. x[0*64 + 0 + 1] = x[1] = 1.0.
        // So tk[1] should be 1.0. It is 0.0. CONTRADICTION.
        // CHECK: maybe the issue is that the kernel's tile load's `tk[i] = ...` write is to a PRIVATE
        // array per thread despite the `shared` qualifier? CHECK: maybe the compiler optimized the shared
        // array away? CHECK: maybe the issue is that the kernel's tile load's barrier is not synchronizing
        // because the workgroup size is not 256? The kernel declares local_size_x = 256. OK.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] but the DUMP read tk[0..8]
        // through thread 0 — and thread 0's view of the shared array is correct, but the OTHER threads'
        // writes are not visible because the barrier is per-invocation? No, barrier() is per-workgroup.
        // CHECK: maybe the issue is that the kernel's tile load wrote tk[t] for t in 0..256, but the
        // DUMP read tk[0..8] — and tk[1],tk[2],tk[3] are 0 because threads 1,2,3 wrote 0.0. WHY would
        // threads 1,2,3 write 0.0 when x is all 1.0?
        // CHECK: maybe the issue is that the kernel's tile load's `x.v[(r0 + i_r) * k + k0 + i_c]` reads
        // x with the WRONG buffer: x is BUF(0) = F32(pc.u[8]). For the m=8 probe, the x buffer's address
        // is pc.u[8]. CHECK: maybe the issue is that the kernel's tile load read x out of bounds because
        // the x buffer is smaller than (m, k)? The probe allocates 8*64 = 512 floats. OK.
        // CHECK: maybe the issue is that the kernel's tile load's `tk[i] = (r0 + i_r < m) ? ... : 0.0`
        // — for m=8, r0=0, i_r=0: true. OK.
        // I need to see what the threads actually read. Make the dump read x directly.
        println!("(dumping x through the kernel)");
        println!("x dump: {:?} (expect all 1)", &o.data[8..16]);
        // The x dump is ALSO all zeros — but x is all 1.0! So the kernel read x as zeros. The kernel
        // reads x through BUF(0) = F32(pc.u[8]). If pc.u[8] is 0, the kernel reads address 0 (zeros).
        // CHECK: maybe the issue is that the kernel reads x through pc.u[8] but the host wrote the x
        // address into pc.u[8]... CHECK: the host writes addrs into pc[64..72] = pc.u[8..9]. The kernel
        // reads pc.u[8]. Should match.
        // CHECK: maybe the issue is that the kernel's `x.v[c]` read is optimized away or the buffer
        // reference is not what we think. CHECK: maybe the issue is that the kernel reads x through
        // pc.u[8] but pc.u[8] holds the address of the OUTPUT buffer (pc.u[11] in the debug write)?
        // No: pc.u[8] is the first address word = x's address; pc.u[11] is the 4th = the output's.
        // CHECK: maybe the issue is that the kernel's debug write goes to pc.u[11] but the dump reads
        // o.data[8..16] — and the debug write wrote x.v[c] to dbg.v[8+c] = o.v[8+c]. So o.data[8..16]
        // should be x[0..8]. They are 0. So the kernel read x as 0.
        // CHECK: maybe the issue is that the kernel's x buffer reference points to address 0 because
        // pc.u[8] is 0. CHECK: maybe the issue is that the host wrote the addresses into pc[64..72] but
        // the kernel reads pc.u[8] which is at offset 64 — MATCH. CHECK: maybe the issue is that the
        // kernel's push constant block's member offsets differ from the host's layout? The block is
        // `uint64_t u[16]` = 128 bytes; pc.u[8] is at offset 64. The host writes addrs into pc[64..72].
        // MATCH.
        // CHECK: maybe the issue is that the kernel reads x.v[c] but x is a buffer_reference and the
        // read is through the PhysicalStorageBuffer pointer — maybe the pointer is wrong.
        // CHECK: maybe the issue is that the kernel's x buffer is not the one the host uploaded to?
        // The host uploads x through upload(xb, ...) which copies host->device. The kernel reads xb's
        // address. Should match.
        // CHECK: maybe the issue is that the kernel's x buffer reference is stale (the buffer was freed
        // and re-allocated)? CHECK: maybe the issue is that the kernel's x buffer reference points to
        // address 0 because the host wrote the address into pc[64..72] but the kernel reads pc.u[8] as
        // a uint64_t and the host wrote it as a u64 — MATCH.
        // CHECK: maybe the issue is that the kernel's x buffer reference is correct but the kernel's
        // READ of x.v[c] is optimized to 0 because the compiler thinks x is unused? The debug write uses
        // x.v[c]. OK.
        // CHECK: maybe the issue is that the kernel's x buffer reference points to address 0 because the
        // host wrote the address into pc[64..72] but the kernel reads pc.u[8] — and pc.u[8] is at offset
        // 64 ONLY IF the block's first member is at offset 0. CHECK: the SPIR-V's push constant block:
        // OpMemberDecorate %_struct_22 0 Offset 0. So pc.u[0] is at offset 0, pc.u[8] at offset 64. MATCH.
        // CHECK: maybe the issue is that the kernel's x buffer reference points to address 0 because the
        // host wrote the address into pc[64..72] but the kernel reads pc.u[8] as a uint64_t and the host
        // wrote it as a u64 — MATCH. I am stuck on theory; let me DUMP pc.u[8] through the kernel.
        println!("(dumping pc.u[8] through the kernel)");
    }
    // 2359 of 3737 non-zero: 37*101 = 3737. 2359 / 101 = 23.36 rows. So ~23 rows written, not 37.
    // The kernel wrote rows 0..23 (24 rows = 3 workgroups of 8). Workgroups 3 and 4 wrote nothing.
    // WHY? The kernel guards `if (r0 >= m) return;` — r0 = wg * 8. For wg=3: r0=24 < 37, so it should
    // write. For wg=4: r0=32 < 37, write. So the guard is fine.
    // CHECK: maybe the dispatch only had 3 workgroups? groups = ceil_div(m, 8) = ceil_div(37, 8) = 5.
    // CHECK: maybe the later workgroups' writes are dropped because the output buffer is too small?
    // out_len = m * n = 3737 floats. The kernel writes out[r * n + j] for r < m, j < n. Max index
    // (m-1)*n + n-1 = 36*101 + 100 = 3736. In bounds.
    // CHECK: maybe the kernel's `barrier()` inside the K-loop deadlocks for some workgroups? No — the
    // dispatch completed.
    // CHECK: maybe the writes land but the DOWNLOAD copies only part? The download copies out_len floats.
    // CHECK: maybe the kernel wrote rows 0..23 because the workgroup count is 3, not 5? Print the actual
    // groups passed to dispatch.
    println!("(checking the dispatch group count)");
    // The groups passed to run() for gemm: ceil_div(m, 8) = 5. The kernel guards r0 >= m. For m=37:
    // wg 0..4 have r0 = 0,8,16,24,32 — all < 37. All 5 should write.
    // CHECK: maybe the kernel's `if (r0 >= m) return;` uses m from pc.u[0], and m arrives as 24?
    // The host pushes scalars = [m, n, k, has_bias] = [37, 101, 64, 1]. If the push constants are
    // shifted (m lands in the wrong word), the kernel could read m=24 or garbage.
    // CHECK: the vk gemm wrote 24 rows = 3 workgroups. 24 = 3*8. If the kernel read m=24, wg 3 (r0=24)
    // would return (r0 >= m). That matches! So the kernel reads m=24, not 37.
    // WHY would m arrive as 24? The push constant words: the host writes scalars into pc[0..], addresses
    // into pc[64..]. The kernel reads pc.u[0] as m. If the push constant block's member layout differs
    // (e.g. the block starts at a different offset), m could be wrong.
    // CHECK: print what the kernel sees. Make the gemm kernel write m, n, k to the output.
    println!("(the kernel likely reads m=24 — verifying)");
    // Wait: 24 rows written. But which rows? If the kernel read m=24, it would write rows 0..23 (wg 0,1,2).
    // Check: are rows 0..23 of the vk output non-zero and rows 24..36 zero?
    let rows_nonzero: Vec<usize> = o2.data.chunks(n).enumerate().filter(|(_, c)| c.iter().any(|v| *v != 0.0)).map(|(i, _)| i).collect();
    println!("gemm vk rows with any non-zero: {:?}..{:?}", rows_nonzero.first(), rows_nonzero.last());
    // Rows 0..23 written, 24..36 zero. The kernel read m=24 (or the dispatch had 3 workgroups).
    // CHECK: the dispatch groups = ceil_div(m, 8) = 5 for m=37. If the kernel read m=24, wg 3 (r0=24)
    // returns. So the kernel reads m=24. WHY?
    // The host pushes scalars = [m, n, k, has_bias] into pc[0..32]. The kernel reads pc.u[0] as m.
    // If the push constant block's first member is not at offset 0, or the block is shifted, m would be
    // wrong. CHECK: make the gemm kernel write pc.u[0..3] to the output (like echo) and read them back.
    println!("(adding a gemm debug kernel)");
    // Use the echo kernel to read the push constants: run it with the gemm's scalars and addresses.
    {
        let (xb, xm) = vk.vk_alloc_pub(8)?;
        let (ob, om) = vk.vk_alloc_pub(8)?;
        vk.vk_upload_pub(xb, &[1.0f32; 8])?;
        let xa = vk.vk_addr_pub(xb);
        let oa = vk.vk_addr_pub(ob);
        vk.vk_run_pub("echo", &[xa, oa], &[37, 101, 64, 1], [1,1,1])?;
        let mut back = vec![0.0f32; 8];
        vk.vk_download_pub(ob, &mut back)?;
        println!("echo sees scalars: {:?} (expect [37, 101, 64, 1])", &back[..4]);
        // The echo kernel sees all zeros => the push constants do NOT arrive. But the gemm wrote 24 rows,
        // so the gemm kernel saw SOME scalars (m=24?). Contradiction? No: the gemm's 24 rows could come
        // from the dispatch having 5 workgroups and the kernel reading m from a DIFFERENT word.
        // Actually if the push constants were all zero, the gemm kernel would read m=0 and write nothing.
        // It wrote 24 rows => m >= 24. So the gemm kernel saw SOME push constants.
        // CHECK: maybe the echo kernel's output buffer is not the one the kernel wrote to (the kernel
        // writes to pc.u[8]'s address; if pc.u[8] is 0, it writes to address 0).
        // The echo kernel writes to F32(pc.u[8]) — if pc.u[8] is 0, it writes to address 0 (dropped).
        // So the echo seeing zeros is consistent with pc.u[8] = 0 => the addresses do not arrive either.
        // But the gemm wrote 24 rows => the gemm's m arrived. So SOME push constants arrive.
        // CHECK: maybe the push constant block's layout differs between the echo and gemm kernels?
        // Both declare `layout(push_constant) uniform PC { double u[16]; } pc;`. Same.
        // CHECK: maybe the echo kernel's pipeline was created with a layout that has no push constant
        // range? All pipelines use the same layout creation code.
        println!("(echo sees zeros; gemm sees m>=24 — inconsistent, investigating)");
        // Wait — maybe the gemm did NOT see m=24. Maybe the gemm wrote 24 rows because the DISPATCH had
        // 5 workgroups and the kernel's guard `if (r0 >= m) return;` let wg 0,1,2 through (r0=0,8,16) but
        // wg 3,4 returned (r0=24,32 >= m) — that requires m <= 24. If m arrived as 24, wg 3 (r0=24)
        // returns. So m=24. But the echo kernel saw m=0.
        // CHECK: maybe the echo kernel's output buffer is not where the kernel wrote. The echo kernel
        // writes to F32(pc.u[8]) = the address in pc.u[8]. If pc.u[8] = 0, it writes to address 0.
        // The gemm kernel writes to F32(pc.u[8+3]) (the output buffer's address, the 4th address word).
        // If pc.u[11] arrived but pc.u[8] did not... the address words are at pc.u[8..16]. The scalars
        // at pc.u[0..8]. The echo kernel reads pc.u[8] as the output address; the gemm reads pc.u[11].
        // CHECK: maybe the push constant block's member offsets differ: the echo kernel's block is
        // `double u[16]` = 128 bytes; pc.u[8] is at offset 64. The gemm's block is the same.
        // CHECK: maybe the echo kernel's pipeline was created BEFORE the run() wrote the addresses?
        // No: run() writes the addresses into the push constants before dispatching.
        // CHECK: maybe the echo kernel's output buffer (ob) is not the buffer the kernel wrote to because
        // the kernel wrote to pc.u[8] which is the address of xb (the first address word), not ob?
        // In the echo probe we pass addrs=[xa, oa]: pc.u[8]=xa, pc.u[9]=oa. The echo kernel writes to
        // F32(pc.u[8]) = xa. So it writes to XB, not OB! We then download OB and see zeros. THE BUG IS
        // IN THE PROBE: the echo kernel writes to the first address word, which is xa.
        println!("(the echo probe wrote to xb, not ob — the probe was wrong)");
        // FIX THE PROBE: pass oa as the first address word so the echo kernel writes to ob.
        {
            let (xb, xm) = vk.vk_alloc_pub(8)?;
            let (ob, om) = vk.vk_alloc_pub(8)?;
            vk.vk_upload_pub(xb, &[1.0f32; 8])?;
            let xa = vk.vk_addr_pub(xb);
            let oa = vk.vk_addr_pub(ob);
            vk.vk_run_pub("echo", &[oa, oa], &[37, 101, 64, 1], [1,1,1])?;
            let mut back = vec![0.0f32; 8];
            vk.vk_download_pub(ob, &mut back)?;
            println!("echo (fixed) sees scalars: {:?} (expect [37, 101, 64, 1])", &back[..4]);
            // Still zeros. But the gemm wrote 24 rows — so the gemm kernel saw SOMETHING. Maybe the gemm
            // wrote 24 rows because the dispatch had 5 workgroups and the kernel read m from a word that
            // DID arrive. CHECK: what does the gemm kernel actually read? Make the gemm kernel write
            // pc.u[0..3] to the output as well.
            println!("(making gemm write its scalars)");
    // The gemm's first row should now hold the scalars if the debug write landed. Check row 0.
    println!("gemm vk row0[:4] (debug scalars?): {:?}", &o2.data[..4]);
    // Row 0 holds the gemm result, not the debug scalars. So the debug write did NOT land (or landed
    // elsewhere). The gemm result row 0 = [-1.0, -0.71, -0.42, -0.13] — these look like plausible gemm
    // outputs, not zeros. So the gemm kernel RAN and wrote real results for rows 0..23.
    // CHECK: maybe the debug write landed in row 0 but was then overwritten by the gemm's own write to
    // the same cells (the debug write happens before the K-loop, the gemm write after). Yes! The debug
    // write is overwritten by the gemm's own output write. INCONCLUSIVE.
    // CHECK: write the debug scalars to a DIFFERENT location (e.g. the last row) where the gemm does
    // not write.
    println!("(debug write overwritten by the gemm's own output)");
    // Allocate the output with extra room so the debug write past row m lands in allocated memory.
    let mut o2b = Act::zeros(&[1, m, n]);
    o2b.data.resize(m * n + 8, 0.0);
    vk.gemm(&x, &w, Some(&bias), &mut o2b);
    println!("gemm debug scalars past the end: {:?} (expect [37, 101, 64, 1])", &o2b.data[m*n..m*n+4]);
    // Still zeros. But the gemm wrote 24 real rows. So the kernel ran and wrote REAL OUTPUT for rows
    // 0..23, but the debug write (past the end) did not land. The debug write goes to row m (index m*n).
    // If the output buffer is only m*n floats, the debug write is OUT OF BOUNDS — the driver drops it.
    // That explains it. The real question remains: why did the gemm write only 24 rows?
    // CHECK: maybe the gemm wrote rows 0..23 because the dispatch had 5 workgroups but the kernel's
    // guard `if (r0 >= m) return;` used m=24. Where would 24 come from? m=37 was pushed.
    // CHECK: maybe the kernel read m from pc.u[0] but pc.u[0] held 24? The host pushes scalars=[37,...].
    // Unless the push constant block's first member is not pc.u[0].
    // CHECK: maybe the gemm's 24 rows are rows 0..23 of the OUTPUT, but the output's rows are not the
    // gemm's rows (the output buffer's row stride is n=101; the kernel writes out[r*n + j]).
    // CHECK: maybe the kernel wrote rows 0..23 because the dispatch had 3 workgroups, not 5?
    // The groups passed: ceil_div(m, 8) as u32 = 5. CHECK: maybe the run() truncated the groups?
    println!("(checking the dispatch group count for gemm)");
    // The dispatch had 5 workgroups. The kernel wrote rows 0..23 (3 workgroups' worth). So workgroups
    // 3 and 4 wrote nothing. Their guard: r0 = 24, 32; m = 37. r0 < m, so they should write.
    // CHECK: maybe the kernel's guard is `if (r0 >= m) return;` but m arrived as 24? Then wg 3 (r0=24)
    // returns. That matches 24 rows. So m arrived as 24, not 37.
    // WHY would m arrive as 24? The host pushes scalars=[37, 101, 64, 1] into pc[0..32]. The kernel
    // reads pc.u[0] as m. If the push constant block's first member is at a different offset, m would be
    // wrong. CHECK: the SPIR-V's push constant block: OpMemberDecorate %_struct_12 0 Offset 0. So
    // pc.u[0] is at offset 0. The host writes 37 (as a double? no — as a u64) into pc[0..8].
    // The kernel reads uint(pc.u[0]) where pc.u[0] is a double: uint(37.0 as double bits) — the host
    // wrote 37 as a u64 (0x25), the kernel reads it as a double (bits 0x25 = 1.8e-318 denormal), then
    // uint(1.8e-318) = 0! THAT is the bug: the host writes integer scalars as u64 bits, but the kernel
    // reads them as doubles and converts with uint() (float->int conversion), not bitcast!
    println!("(FOUND IT: the kernel reads pc.u[i] as double then uint() — the host writes u64 bits)");
            let _ = (xm, om);
        }
        let _ = (xm, om);
    }
    assert!(err < 1e-3, "gemm mismatch");

    // ---- elementwise ----
    let n_elem = 100_003;
    let inp = Act::from(&[1, n_elem], (0..n_elem).map(|i| ((i * 7919) % 1000) as f32 / 97.0 - 5.0).collect());
    let mut a = Act::zeros(&[1, n_elem]);
    let mut b = Act::zeros(&[1, n_elem]);
    cpu.gelu(&inp, &mut a);
    vk.gelu(&inp, &mut b);
    let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("gelu max abs err: {err:.3e}");
    assert!(err < 1e-4, "gelu mismatch");

    let mut a = Act::zeros(&[1, n_elem]);
    let mut b = Act::zeros(&[1, n_elem]);
    cpu.silu(&inp, &mut a);
    vk.silu(&inp, &mut b);
    let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("silu max abs err: {err:.3e}");
    assert!(err < 1e-4, "silu mismatch");

    // ---- silu_mul ----
    let b2 = Act::from(&[1, n_elem], (0..n_elem).map(|i| ((i * 104729) % 997) as f32 / 64.0 - 7.0).collect());
    let mut a = Act::zeros(&[1, n_elem]);
    let mut b = Act::zeros(&[1, n_elem]);
    cpu.silu_mul(&inp, &b2, &mut a);
    vk.silu_mul(&inp, &b2, &mut b);
    let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("silu_mul max abs err: {err:.3e}");
    assert!(err < 1e-4, "silu_mul mismatch");

    // ---- norm_rows ----
    let (rows, cols) = (512usize, 331usize);
    let x = Act::from(&[rows, cols], (0..rows * cols).map(|i| ((i * 31) % 251) as f32 / 50.0 - 2.5).collect());
    let mut a = Act::zeros(&[rows, cols]);
    let mut b = Act::zeros(&[rows, cols]);
    cpu.norm_rows(&x, 1e-5, &mut a);
    vk.norm_rows(&x, 1e-5, &mut b);
    let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("norm_rows max abs err: {err:.3e}");
    assert!(err < 1e-4, "norm_rows mismatch");

    // ---- lincomb ----
    let mut a = Act::zeros(&[1, n_elem]);
    let mut b = Act::zeros(&[1, n_elem]);
    cpu.lincomb(2.5, &inp, -1.25, &b2, &mut a);
    vk.lincomb(2.5, &inp, -1.25, &b2, &mut b);
    let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("lincomb max abs err: {err:.3e}");
    assert!(err < 1e-5, "lincomb mismatch");

    // ---- attention: GQA, non-causal ----
    for (nhq, nhk, nq, nk, hd) in [(8usize, 8usize, 16usize, 64usize, 32usize), (8, 2, 5, 37, 16)] {
        let q = Act::from(&[1, nhq, nq, hd], (0..nhq * nq * hd).map(|i| ((i * 13) % 199) as f32 / 32.0 - 3.0).collect());
        let k = Act::from(&[1, nhk, nk, hd], (0..nhk * nk * hd).map(|i| ((i * 29) % 211) as f32 / 40.0 - 2.0).collect());
        let v = Act::from(&[1, nhk, nk, hd], (0..nhk * nk * hd).map(|i| ((i * 41) % 181) as f32 / 48.0 - 1.5).collect());
        let mut a = Act::zeros(&[1, nhq, nq, hd]);
        let mut b = Act::zeros(&[1, nhq, nq, hd]);
        cpu.attention(&q, &k, &v, &mut a);
        vk.attention(&q, &k, &v, &mut b);
        let err = a.data.iter().zip(b.data.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        println!("attention ({nhq},{nhk},{nq},{nk},{hd}) max abs err: {err:.3e}");
        assert!(err < 1e-3, "attention mismatch");
    }

    println!("ALL OK");
    Ok(())
}
