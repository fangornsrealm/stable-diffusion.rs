fn main() {
    let old = std::fs::read_to_string("/tmp/old_kernels.cu").unwrap();
    let b = sdrsc_lib::cuda::nvrtc::nvrtc_compile_for_test(&old, "sm_86").unwrap();
    std::fs::write("/tmp/alter-zero-1028/18f562b46c06011b-784/scratchpad/old.cubin", &b).unwrap();
    println!("old compiled {} bytes", b.len());
}
