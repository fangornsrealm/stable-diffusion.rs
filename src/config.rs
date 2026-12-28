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

/// Conventional model-type subdirectories under the data dir.
pub const MODEL_TYPES: &[&str] = &[
    "checkpoints",
    "diffusion_models",
    "unet",
    "text_encoder",
    "text_encoders",
    "clip",
    "loras",
    "lycoris",
    "embeddings",
    "vae",
    "upscalers",
    "controlnet",
    "embeddings_extra",
    "other",
];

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
        let header = "# stable-diffusion.rs configuration\n# model_dirs are scanned in addition to the\n# typed subdirs of models_dir\n";
        fs::write(config_path(), format!("{header}{text}"))?;
        Ok(())
    }

    /// All directories to scan for models: the typed subdirs of `models_dir` plus `model_dirs`.
    pub fn model_search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.models_dir) {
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