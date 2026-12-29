//! Persistent configuration: `~/.config/stable-diffusion.rs/config.yml`.
//!
//! Holds the WebUI setup (host, port, proxy, ...) and the model directories. Model
//! directories default to `~/.local/share/stable-diffusion.rs/models/` with one
//! subdirectory per model type (checkpoints, loras, vae, ...); any additional paths
//! listed in `model_dirs` are scanned too.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Conventional model-type subdirectories under the data dir. Each entry is a
/// (type id, aliases) pair in the style of sd-next / stable-diffusion.cpp's
/// `get_default_model_dir`: the first alias is the canonical directory name, the
/// rest are matched case-insensitively against a directory's name so both the
/// lowercase convention (checkpoints/, loras/, ...) and the sd-webui convention
/// (Stable-diffusion/, Lora/, VAE-approx/, ...) resolve to the same type.
pub const MODEL_TYPES: &[(&str, &[&str])] = &[
    ("checkpoints", &["checkpoints", "stable-diffusion", "stable diffusion", "sd", "checkpoints_sdxl"]),
    ("unet", &["unet", "diffusion_models", "diffusion-models", "unets"]),
    ("text_encoder", &["text_encoder", "text_encoders", "text-encoder", "clip", "textualinversionembeddings"]),
    ("loras", &["loras", "lora", "lycoris"]),
    ("vae", &["vae", "vae-approx"]),
    ("upscalers", &["upscalers", "upscaler", "esrgan", "realesrgan", "swinir", "scunet", "upscale"]),
    ("embeddings", &["embeddings", "embedding", "hypernetworks"]),
    ("controlnet", &["controlnet", "control"]),
    ("other", &["other"]),
];

/// The canonical type name for a directory name (case-insensitive); None for
/// unrecognised directories (they are still scanned as `other`).
pub fn model_type_for_dir(dir_name: &str) -> Option<&'static str> {
    let n = dir_name.to_lowercase();
    MODEL_TYPES
        .iter()
        .find(|(_, aliases)| aliases.contains(&n.as_str()))
        .map(|(ty, _)| *ty)
}

/// The type name to use for a search dir: its own name mapped to a canonical
/// type, falling back to the directory name itself.
fn dir_type(dir: &Path) -> String {
    dir.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .map(|n| model_type_for_dir(&n).unwrap_or(&n).to_string())
        .unwrap_or_else(|| "other".into())
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// `~/.config/stable-diffusion.rs` (override the config root with $XDG_CONFIG_HOME).
pub fn config_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".config"));
    base.join("stable-diffusion.rs")
}

/// `~/.local/share/stable-diffusion.rs/models` (override with $XDG_DATA_HOME).
pub fn default_models_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local/share"));
    base.join("stable-diffusion.rs/models")
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.yml")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    /// Bind address for the WebUI.
    pub host: String,
    /// Bind port for the WebUI.
    pub port: u16,
    /// Optional HTTP(S) proxy for outbound requests (stored; not used by the pipeline).
    pub proxy: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 7860,
            proxy: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DefaultsConfig {
    /// Default sampling steps for new jobs.
    pub steps: u32,
    /// Default CFG scale for new jobs.
    pub cfg_scale: f32,
    /// Default width.
    pub w: u32,
    /// Default height.
    pub h: u32,
    /// Default scheduler name.
    pub schedule: String,
    /// Default backend: l0 / vulkan / cuda / cpu.
    pub backend: String,
    /// Default seed (-1/0 = random per job).
    pub seed: i64,
    /// Default batch size per job.
    pub batch: u32,
    /// Output image extension for auto-named files (jpg default per the naming scheme).
    pub output_ext: String,
}

impl Default for DefaultsConfig {
    fn default() -> Self {
        Self {
            steps: 20,
            cfg_scale: 7.0,
            w: 512,
            h: 512,
            schedule: "dpm2".into(),
            backend: "l0".into(),
            seed: -1,
            batch: 1,
            output_ext: "jpg".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub server: ServerConfig,
    /// Extra model directories (in addition to the typed subdirs of `models_dir`).
    pub model_dirs: Vec<PathBuf>,
    /// Root of the typed model tree; each child directory is a model type.
    pub models_dir: PathBuf,
    /// Directory generated images are written to (default `~/Pictures/stable-diffusion.rs/`).
    pub output_dir: PathBuf,
    /// Generation defaults offered to the WebUI.
    pub defaults: DefaultsConfig,
    /// Backends that wedged during a real run and should not be auto-selected again.
    /// Maintained by the auto backend selection (`src/backend.rs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backend_blacklist: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            model_dirs: Vec::new(),
            models_dir: default_models_dir(),
            output_dir: default_output_dir(),
            defaults: DefaultsConfig::default(),
            backend_blacklist: Vec::new(),
        }
    }
}

impl Config {
    /// Load the config, creating a documented default file on first run.
    pub fn load() -> Result<Self> {
        let path = config_path();
        if path.exists() {
            let text = fs::read_to_string(&path)?;
            let cfg: Config = serde_yaml_ng::from_str(&text)?;
            return Ok(cfg);
        }
        let cfg = Config::default();
        cfg.save()?;
        Ok(cfg)
    }

    /// Write the config back as YAML.
    pub fn save(&self) -> Result<()> {
        let dir = config_dir();
        fs::create_dir_all(&dir)?;
        let text = serde_yaml_ng::to_string(self)?;
        let header = "# stable-diffusion.rs configuration\n# model_dirs are scanned in addition to the\n# typed subdirs of models_dir\n# output_dir receives the generated images\n";
        fs::write(config_path(), format!("{header}{text}"))?;
        Ok(())
    }

    /// All directories to scan for models: the typed subdirs of `models_dir`, the well-known
    /// typed subdirs of the project-local `models/` tree (sd-webui convention), plus `model_dirs`.
    pub fn model_search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = self.typed_dirs(&self.models_dir);
        let proj_models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        if let Ok(rd) = fs::read_dir(&proj_models) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                }
            }
        }
        for d in &self.model_dirs {
            let p = expand_tilde(d);
            if p.is_dir() {
                dirs.push(p);
            }
        }
        dirs
    }

    /// The typed subdirectories of a model root: one per canonical model type present
    /// (matched case-insensitively against the sd-next style aliases).
    fn typed_dirs(&self, root: &Path) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(rd) = fs::read_dir(root) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() && model_type_for_dir(&p.file_name().map(|s| s.to_string_lossy()).unwrap_or_default()).is_some() {
                    dirs.push(p);
                }
            }
        }
        dirs
    }

    /// Look up a model of a specific type (sd-next style): a bare name is searched in the
    /// search dirs whose directory maps to that type — first directly inside, then in any
    /// nested subdirectory (the sd-next `--embeddings_dir`-style layout allows one level
    /// of nesting). Paths containing `/` resolve as-is.
    pub fn find_model_of_type(&self, ty: &str, name: &str) -> Option<PathBuf> {
        let p = Path::new(name);
        if p.is_absolute() || name.contains('/') {
            let q = expand_tilde(p);
            return q.exists().then_some(q);
        }
        let mut type_dirs: Vec<PathBuf> = self
            .model_search_dirs()
            .into_iter()
            .filter(|d| dir_type(d) == ty)
            .collect();
        // unrecognised dirs are always scanned as `other`
        if ty == "other" {
            type_dirs = self.model_search_dirs();
        }
        let exts = ["", ".gguf", ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx"];
        for dir in &type_dirs {
            if let Ok(rd) = fs::read_dir(dir) {
                let entries: Vec<_> = rd.flatten().collect();
                // direct hits first
                for e in &entries {
                    let f = e.path();
                    if f.is_file() && exts.iter().any(|x| f == dir.join(format!("{name}{x}"))) {
                        return Some(f);
                    }
                }
                // then one level of subdirectories
                for sub in entries.into_iter().filter(|e| e.path().is_dir()) {
                    let f = sub.path().join(name);
                    if f.is_file() {
                        return Some(f);
                    }
                }
            }
        }
        None
    }
}

/// `~/Pictures/stable-diffusion.rs` — the default output directory for generated images.
pub fn default_output_dir() -> PathBuf {
    home().join("Pictures/stable-diffusion.rs")
}

/// Expand a leading `~` in a configured path.
pub fn expand_tilde(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if s == "~" {
        return home();
    }
    if let Some(rest) = s.strip_prefix("~/") {
        return home().join(rest);
    }
    p.to_path_buf()
}