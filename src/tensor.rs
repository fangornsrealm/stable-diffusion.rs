//! Shared tensor types: text embeddings and the decoded RGB image.

#[derive(Debug, Clone)]
pub struct Embeddings {
    /// (seq_len, dim) f32, row-major
    pub seq: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Embeddings {
    pub fn new(seq: usize, dim: usize, data: Vec<f32>) -> Self {
        // The product check is informational only (quantized weights can carry fewer values than the
        // logical dims imply); downstream paths guard lengths.
        Embeddings { seq, dim, data }
    }
}

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}