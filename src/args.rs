//! CLI flags — a compatible subset of stable-diffusion.cpp's (`txt2img`, `--model`, `--prompt`, …).
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone)]
pub struct Args {
    /// GGUF diffusion model (SD1.x/SD2.x UNet, SD-Turbo, SDXL, …)
    pub model: PathBuf,
    /// Text-to-image prompt
    #[arg(long, default_value = "")]
    pub prompt: String,
    /// Negative prompt (used for CFG when both are set)
    #[arg(long, default_value = "")]
    pub negative_prompt: String,
    /// Output image path (.png / .jpg). The sentinel "-" makes the pipeline generate an
    /// automatic name (`<number>-<ISO date>-<model>.jpg`) in the configured output dir.
    #[arg(short = 'o', long, default_value = "out.png")]
    pub output: PathBuf,
    /// Width in pixels (multiple of 8)
    #[arg(long, default_value_t = 512)]
    pub w: u32,
    /// Height in pixels (multiple of 8)
    #[arg(long, default_value_t = 512)]
    pub h: u32,
    /// Sampling steps
    #[arg(long, default_value_t = 20)]
    pub steps: u32,
    /// Classifier-free-guidance scale (0 disables CFG)
    #[arg(long, default_value_t = 7.0)]
    pub cfg_scale: f32,
    /// RNG seed (0 = random)
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Scheduler: euler, euler_a, heun, dpm2 (DPM++ 2M), dpm_fast, lcm
    #[arg(long, default_value = "dpm2")]
    pub schedule: String,
    /// Clip skip (SDXL)
    #[arg(long, default_value_t = 1)]
    pub clip_skip: i32,
    /// Text encoder (clip_l / t5) for DiT-style models; empty = auto
    #[arg(long, default_value = "")]
    pub text_encoder2: String,
    /// Backend: l0 (Level Zero / Intel Arc), vulkan (Vulkan, via ash), cuda (NVIDIA, via cudarc),
    /// hip (AMD/ROCm, via the HIP runtime), cpu, or auto (probe the available backends, benchmark
    /// them for speed + stability and persist the winner in the config). Omit to let the config's
    /// persisted default decide.
    #[arg(long)]
    pub backend: Option<String>,
    /// Batch size
    #[arg(long, default_value_t = 1)]
    pub batch: u32,
    /// Input image for image-to-image (optional)
    #[arg(long)]
    pub init_image: Option<PathBuf>,
    /// Strength for img2img / init-image denoise amount (1.0 = full denoise)
    #[arg(long, default_value_t = 1.0)]
    pub strength: f32,
    /// Keep sampled latents to <path>.gguf
    #[arg(long)]
    pub save_latents: Option<PathBuf>,
    /// Verbose progress per step
    #[arg(long, default_value_t = false)]
    pub verbose: bool,
    /// LoRA files to apply (repeatable). Names are resolved against the configured
    /// model directories; `<lora:name:weight>` entries in the prompt are applied too.
    #[arg(long = "lora")]
    pub loras: Vec<PathBuf>,
    /// LoRA specs from the WebUI LORA picker, as `<name>@<strength>` (repeatable).
    /// Names resolve against the typed lora directories; strength scales the merge.
    #[arg(long = "lora-spec", hide = true)]
    pub lora_specs: Vec<String>,
    /// Upscale the output with this model (path or bare name resolved against the
    /// model directories). Empty = no upscaling.
    #[arg(long, default_value = "")]
    pub upscale: String,
    /// Upscale factor (the upscaler model's own scale wins when it defines one)
    #[arg(long, default_value_t = 4)]
    pub upscale_scale: u32,
}

impl Args {
    /// The effective backend string, resolving an omitted `--backend` to `auto`.
    pub fn backend_name(&self) -> &str {
        self.backend.as_deref().unwrap_or("auto")
    }
    /// Whether the user asked for automatic backend selection (`--backend auto` or omitted).
    pub fn is_auto_backend(&self) -> bool {
        self.backend_name() == "auto"
    }
    pub fn negative_prompt(&self) -> Option<String> {
        if self.negative_prompt.is_empty() {
            None
        } else {
            Some(self.negative_prompt.clone())
        }
    }
    pub fn out_path(&self) -> &std::path::Path {
        &self.output
    }
    /// The output image extension for auto-named files (from the config's
    /// `defaults.output_ext`; empty falls back to "jpg").
    pub fn output_ext(&self, configured: String) -> String {
        let e = configured.trim().trim_start_matches('.').to_string();
        if e.is_empty() { "jpg".to_string() } else { e }
    }
    pub fn tokenizer_path(&self) -> Option<&std::path::Path> {
        None // BPE vocab lives inside the GGUF; no external file needed
    }
    pub fn use_gpu(&self) -> bool {
        matches!(self.backend_name(), "l0" | "vulkan" | "cuda" | "hip")
    }
    pub fn use_vulkan(&self) -> bool {
        self.backend_name() == "vulkan"
    }
    pub fn use_cuda(&self) -> bool {
        self.backend_name() == "cuda"
    }
    pub fn use_hip(&self) -> bool {
        self.backend_name() == "hip"
    }
}

/// A model reference: an explicit path or a bare name resolved against the configured
/// typed model directories (sd-next style: directory per model type).
#[derive(Debug, Clone, Default)]
pub struct ModelRef {
    pub path: Option<PathBuf>,
    pub name: String,
}

impl ModelRef {
    /// Parse a request string: absolute paths and anything containing `/` (or `~`) are
    /// paths; everything else is a bare name.
    pub fn parse(s: &str) -> Self {
        let s = s.trim();
        let p = PathBuf::from(s);
        if s.is_empty() {
            return ModelRef::default();
        }
        if p.is_absolute() || s.starts_with('~') || s.contains('/') {
            ModelRef { path: Some(crate::config::expand_tilde(&p)), name: String::new() }
        } else {
            ModelRef { path: None, name: s.to_string() }
        }
    }
    pub fn is_empty(&self) -> bool {
        self.path.is_none() && self.name.is_empty()
    }
    /// Resolve to a real path. `ty` is the canonical model type ("checkpoints",
    /// "loras", "upscalers", ...); a bare name is looked up in the directories of
    /// that type (and only those), so the wrong model type is never picked.
    pub fn resolve(&self, cfg: &crate::config::Config, ty: &str) -> Option<PathBuf> {
        if let Some(p) = &self.path {
            return Some(p.clone());
        }
        if self.name.is_empty() {
            return None;
        }
        if let Some(p) = cfg.find_model_of_type(ty, &self.name) {
            return Some(p);
        }
        // bare name but nothing found: first candidate of that type for the error message
        let dirs: Vec<PathBuf> = cfg.model_search_dirs();
        dirs.first().map(|d| d.join(&self.name))
    }
}