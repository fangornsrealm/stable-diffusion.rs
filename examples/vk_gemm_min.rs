//! Minimal gemm kernel repro on the real Vulkan engine: (m=8, k=64, n=32), step announcements.
use sdrsc_lib::vulkan::Vk;

fn main() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    println!("device: {}", vk.name());
    let (m, k, n) = (8usize, 64usize, 32usize);
    let (bx, mx) = vk.alloc(m * k)?;
    let (bw, mw) = vk.alloc(n * k)?;
    let (bb, mb) = vk.alloc(n)?;
    let (bo, mo) = vk.alloc(m * n)?;
    println!("allocs ok");
    let x: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.001).collect();
    let w: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.0005).collect();
    let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
    vk.upload(bx, &x)?;
    println!("upload x");
    vk.upload(bw, &w)?;
    println!("upload w");
    vk.upload(bb, &bias)?;
    println!("upload bias");
    let addrs = [vk.addr(bx), vk.addr(bw), vk.addr(bb), vk.addr(bo)];
    println!("addrs {addrs:#x?}");
    let scalars = [m as u64, n as u64, k as u64, 1u64];
    println!("scalars {scalars:?}");
    vk.run_dbg("gemm", &addrs, &scalars, [ceil_div(m, 8), 1, 1])?;
    println!("gemm run ok");
    let mut out = vec![0.0f32; m * n];
    vk.download(bo, &mut out)?;
    println!("download ok: out[0..8]={:?}", &out[..8]);
    // CPU reference for the first row:
    let mut ref0 = vec![0.0f32; n];
    for j in 0..n {
        let mut s = 0.0f32;
        for kk in 0..k {
            s += x[kk] * w[j * k + kk];
        }
        ref0[j] = s + bias[j];
    }
    let maxerr = out[..n].iter().zip(ref0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("row0 max err vs cpu: {maxerr:.3e}");
    vk.free(bx, mx);
    vk.free(bw, mw);
    vk.free(bb, mb);
    vk.free(bo, mo);
    println!("DONE");
    Ok(())
}

fn ceil_div(a: usize, b: usize) -> u32 { a.div_ceil(b) as u32 }
