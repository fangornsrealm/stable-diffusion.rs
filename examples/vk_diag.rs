//! Vulkan diag: validate each kernel SPIR-V, create pipelines one at a time, dispatch trivially.
use sdrsc_lib::vulkan::Vk;

fn main() -> anyhow::Result<()> {
    let which: Vec<&'static str> = std::env::args()
        .skip(1)
        .map(|s| s.into_boxed_str())
        .map(|b| Box::leak(b) as &'static str)
        .collect();
    let vk = Vk::new(0)?;
    eprintln!("device: {}", vk.name());
    // Use the library's embedded SPIR-V via a tiny kernel dispatch loop: names from argv.
    for k in &which {
        eprintln!("--- kernel {k}");
        let n = 256usize;
        let (b, m) = vk.alloc(n)?;
        let (o, om) = vk.alloc(n)?;
        let data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        vk.upload(b, &data)?;
        let addrs = [vk.addr(b), vk.addr(o)];
        // scalars: n in word 0 (most kernels take n first)
        let r = vk.run(k as &'static str, &addrs, &[], [2, 1, 1]);
        eprintln!("{k}: run returned");
        match &r {
            Ok(()) => {
                let mut out = vec![0.0f32; n];
                vk.download(o, &mut out)?;
                eprintln!("{k}: OK out[0..2]={:?}", &out[..2]);
            }
            Err(e) => eprintln!("{k}: ERR {e:#}"),
        }
        eprintln!("{k}: freeing");
        vk.free(b, m);
        vk.free(o, om);
        eprintln!("{k}: freed");
    }
    eprintln!("all done");
    Ok(())
}