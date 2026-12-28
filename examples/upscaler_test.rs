use sdrsc_lib::model_io::ModelFile;
use sdrsc_lib::ops::CpuEngine;
use sdrsc_lib::tensor::RgbImage;
use sdrsc_lib::upscaler::{list_upscalers, resolve_upscaler, Upscaler};
use std::time::Instant;

fn main() {
    let dirs = vec![
        std::path::PathBuf::from("models/upscalers"),
        std::path::PathBuf::from("models/ESRGAN"),
    ];
    let list = list_upscalers(&dirs);
    println!("found {} upscalers:", list.len());
    for p in &list {
        println!("  {}", p.display());
    }
    let path = resolve_upscaler("ESRGAN-Box-4x", &dirs);
    println!("resolve -> {} exists={}", path.display(), path.exists());
    let file = ModelFile::open(&path).unwrap();
    let up = Upscaler::load(&file, &path).unwrap();
    println!(
        "net_scale={s} target_scale={ts} first=({fic}->{fec} k={fk}) groups={g} rdbs/group={r} chain={c} up_convs={u} body=({bic}->{bec}) hr=({hic}->{hec}) last=({lic}->{lec}) last_k={lk}",
        s = up.scale,
        ts = up.target_scale,
        fic = up.first.in_c,
        fec = up.first.out_c,
        fk = up.first.k,
        g = up.rpdb.len(),
        r = up.rpdb.first().map(|g| g.len()).unwrap_or(0),
        c = up.rpdb.first().and_then(|g| g.first()).map(|d| d.convs.len()).unwrap_or(0),
        u = up.up.len(),
        bic = up.body.in_c,
        bec = up.body.out_c,
        hic = up.hr.in_c,
        hec = up.hr.out_c,
        lic = up.last.in_c,
        lec = up.last.out_c,
        lk = up.last.k,
    );
    // Synthetic test image: gradient + checkerboard + hard edge.
    let (w, h) = (64usize, 64usize);
    let mut img = RgbImage { w: w as u32, h: h as u32, data: vec![0u8; 3 * w * h] };
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let checker = ((x / 4) + (y / 4)) % 2;
            img.data[i] = ((x as f32 / w as f32) * 255.0) as u8;
            img.data[i + 1] = ((y as f32 / h as f32) * 255.0) as u8;
            img.data[i + 2] = if checker == 0 { 200 } else { 40 };
        }
    }
    let eng = CpuEngine;
    let t = Instant::now();
    let out = up.upscale(&eng, &img, 64).unwrap();
    println!("upscaled {}x{} -> {}x{} in {:?}", w, h, out.w, out.h, t.elapsed());
    assert_eq!(out.w as usize, w * up.target_scale);
    assert_eq!(out.h as usize, h * up.target_scale);
    let p = "/tmp/alter-zero-1028/18f5217d1ba4bbc4-3b3ac4/scratchpad/upscale_out.ppm";
    let mut buf = format!("P6\n{} {}\n255\n", out.w, out.h).into_bytes();
    buf.extend_from_slice(&out.data);
    std::fs::write(p, &buf).unwrap();
    println!("wrote {p}");
}