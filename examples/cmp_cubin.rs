fn main() {
    let src = std::fs::read_to_string("src/cuda/kernels.cu").unwrap();
    let b = sdrsc_lib::cuda::nvrtc::nvrtc_compile_for_test(&src, "sm_86").unwrap();
    std::fs::write("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/fresh.cubin", &b).unwrap();
    println!("compiled {} bytes", b.len());
}
