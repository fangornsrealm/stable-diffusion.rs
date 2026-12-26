//! Run sdrsc's UNet on a FIXED latent + FIXED text context, dump the raw network output
//! (pre-scaling) to a .npy. usage: unet_check <model.gguf> <prompt> <timestep> <latent.npy> <out.npy>
//! The latent.npy is the exact input (B,4,H,W) — feed the C++ start_latent to compare apples to apples.
use std::io::Write;
use clap::Parser;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, prompt, t, in_latent, out) =
        (&args[1], &args[2], args[3].parse::<f32>().unwrap(), &args[4], &args[5]);
    let file = sdrsc_lib::model_io::ModelFile::open(std::path::Path::new(model)).expect("open model");
    let opt = sdrsc_lib::args::Args::parse_from([
        "unet_check", model, "--prompt", "x",
        "--backend", "cpu", "--w", "256", "--h", "256", "--steps", "4",
    ]);
    let mut ctx = sdrsc_lib::model_io::RunContext::new(opt).expect("run ctx");
    let te = sdrsc_lib::text_encoder::TextEncoder::load(&file).expect("load te");
    ctx.set_clip_dim(te.dim());
    let emb = te.encode(&ctx, prompt).expect("encode");
    let (b, c, h, w) = (1usize, 4usize, 32usize, 32usize);
    // load the latent .npy (npy v1 reader)
    let bytes = std::fs::read(in_latent).expect("read latent");
    let mut i = 6usize; // magic
    i += 2; // version
    let header_len = u16::from_le_bytes([bytes[i], bytes[i+1]]) as usize; i += 2;
    i += header_len;
    let data = &bytes[i..];
    let mut lat: Vec<f32> = Vec::with_capacity(c*h*w);
    for chunk in data.chunks(4) { lat.push(f32::from_le_bytes([chunk[0],chunk[1],chunk[2],chunk[3]])); }
    assert_eq!(lat.len(), c*h*w, "latent size {}", lat.len());
    let mut x = sdrsc_lib::ops::Act::from(&[b,c,h,w], lat);
    let eng = ctx.engine.as_ref();
    let unet = sdrsc_lib::unet::Unet::load(&file, &ctx).expect("load unet");
    // optional: use a provided context .npy (e.g. C++'s c_vec) instead of sdrsc's own embedding,
    // to isolate the UNet from the text encoder.
    let ctx_act: sdrsc_lib::ops::Act = if let Ok(cpath) = std::env::var("SDRSC_CTX_NPY") {
        let bytes = std::fs::read(&cpath).expect("read ctx");
        let mut i = 6usize; i += 2;
        let header_len = u16::from_le_bytes([bytes[i], bytes[i+1]]) as usize; i += 2; i += header_len;
        let data = &bytes[i..];
        let mut cv: Vec<f32> = Vec::with_capacity(data.len()/4);
        for chunk in data.chunks(4) { cv.push(f32::from_le_bytes([chunk[0],chunk[1],chunk[2],chunk[3]])); }
        let (seq, dim) = (77usize, 1024usize);
        assert_eq!(cv.len(), seq*dim, "ctx len {}", cv.len());
        eprintln!("using provided context npy len={}", cv.len());
        sdrsc_lib::ops::Act::from(&[1, seq, dim], cv)
    } else {
        sdrsc_lib::ops::Act::from(&[1, emb.seq, emb.dim], emb.data)
    };
    // match the generator's c_in scaling: input = x * 1/sqrt(sigma^2+1)
    let sched = sdrsc_lib::scheduler::make_schedule("discrete", 0.0, 4, ctx.clip_dim());
    let sigma = sched.sigmas.iter().find(|s| {
        (t - 999.0).abs() < 1e-6 || (*s - sched.sigmas[0]).abs() < 1e-3
    }).copied().unwrap_or(sched.sigmas[0]);
    let c_in = 1.0f32 / ((sigma*sigma + 1.0).sqrt());
    let x_in = sdrsc_lib::ops::Act::from(&[b,c,h,w], x.data.iter().map(|v| v*c_in).collect());
    let mut eps = sdrsc_lib::ops::Act::zeros(&[b,c,h,w]);
    unet.forward(eng, &x_in, t as f32, &ctx_act, &mut eps);
    // write raw eps (network output, NOT x0) to npy
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, {}, {}), }}", b,c,h,w);
    let total = 6 + 2 + 2 + dict.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    let mut bytes2 = Vec::new();
    bytes2.extend_from_slice(b"\x93NUMPY"); bytes2.push(1); bytes2.push(0);
    bytes2.extend_from_slice(&((dict.len()+1+pad) as u16).to_le_bytes());
    bytes2.extend_from_slice(dict.as_bytes());
    bytes2.extend(std::iter::repeat(b' ').take(pad)); bytes2.push(b'\n');
    for v in &eps.data { bytes2.extend_from_slice(&v.to_le_bytes()); }
    std::fs::write(out, &bytes2).unwrap();
    let rms: f32 = eps.data.iter().map(|v| v*v).sum::<f32>().sqrt() / (eps.data.len() as f32).sqrt();
    println!("wrote {} t={} sigma={:.4} c_in={:.4} raw_eps rms={:.4}", out, t, sigma, c_in, rms);
}
