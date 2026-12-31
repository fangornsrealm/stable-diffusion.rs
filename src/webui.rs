//! sdrsc WebUI — a classic (A1111-style) dark theme web front-end for stable-diffusion.rs.
//!
//! Run with `sdrsc --webui` or `sdrsc-web`. Serves:
//!   GET  /                the txt2img tab (classic layout: settings | prompt | output)
//!   GET  /api/models      models from all configured model directories (typed subdirs)
//!   GET  /api/config       current configuration (~/.config/stable-diffusion.rs/config.yml)
//!   POST /api/config       update server/defaults settings; persisted to the config file
//!   GET  /api/schedules   available schedulers
//!   POST /txt2img          enqueue a generation job (JSON, form or query encoded)
//!   GET  /api/queue        full queue state: jobs, running job, paused flag
//!   POST /api/queue/pause  pause the worker after the current job
//!   POST /api/queue/resume resume the worker
//!   GET  /api/progress     {progress, eta, state} for the progress bar
//!   GET  /api/log          recent log-monitor lines
//!   GET  /outputs/:file    serve generated images from the outputs dir

use anyhow::Result;
use axum::extract::State;
use axum::extract::Path as AxumPath;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use rand::{Rng, SeedableRng};
use crate::args::Args;
use crate::config::{self, Config};
use std::collections::VecDeque;
use std::future::IntoFuture as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const ASSETS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/webui");

/// Maximum per-job batch size (TODO: "a useful batch size limit would be 100 or 256").
pub const MAX_BATCH: u32 = 256;



/// Server-wide state shared with all handlers.
#[derive(Clone)]
struct AppState {
    cfg: Arc<Mutex<Config>>,
    inner: Arc<Mutex<Inner>>,
    /// Full paths written by finished jobs (the Gallery lists these).
    wrote: Arc<Mutex<Vec<String>>>,
}

/// The cooperative-abort cancellation slot handed to
/// [`crate::generate_from_args_with_abort`]: holds the running generator's abort
/// flag while a job is sampling. The Stop endpoint sets it, the worker clears it.
type AbortSlot = crate::AbortSlot;

impl AppState {
    /// The configured output directory (created on demand).
    fn outputs(&self) -> PathBuf {
        let dir = config::expand_tilde(&self.cfg.lock().unwrap().output_dir);
        let _ = std::fs::create_dir_all(&dir);
        dir
    }
}

/// Queue/job bookkeeping. Guarded by `Inner`'s mutex.
struct Inner {
    queue: VecDeque<Job>,
    /// The job currently being sampled, if any.
    current: Option<Job>,
    /// Worker paused: finish the current job, then idle.
    paused: bool,
    progress: u32,
    progress_total: u32,
    eta_secs: f64,
    started: Option<Instant>,
    log: VecDeque<String>,
    job_count: u64,
    /// Total steps across all queued+current jobs, for the progress bar.
    queued_steps: u64,
    /// Cooperative cancellation: set while a job runs, cleared by the Stop endpoint.
    abort: AbortSlot,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            current: None,
            paused: false,
            progress: 0,
            progress_total: 0,
            eta_secs: 0.0,
            started: None,
            log: VecDeque::new(),
            job_count: 0,
            queued_steps: 0,
            abort: Arc::new(Mutex::new(None)),
        }
    }
}

#[derive(Clone)]
struct Job {
    args: Args,
    /// Output file name(s) this job will produce (batch -> <stem>-<i><ext>).
    outputs: Vec<String>,
    submitted: Instant,
}

impl Job {
    fn primary_output(&self) -> String {
        self.outputs.first().cloned().unwrap_or_default()
    }
}

/// Parse generation parameters out of whatever the browser sent (JSON or form/query).
fn parse_txt2img(app: &AppState, body: &str, content_type: Option<&str>) -> Result<Job, String> {
    let cfg = app.cfg.lock().unwrap().clone();
    let d = &cfg.defaults;
    let mut model: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut negative_prompt = String::new();
    let mut w: u32 = d.w;
    let mut h: u32 = d.h;
    let mut steps: u32 = d.steps;
    let mut cfg_scale: f32 = d.cfg_scale;
    let mut seed: i64 = d.seed;
    let mut schedule = d.schedule.clone();
    let mut backend = d.backend.clone();
    let mut batch: u32 = d.batch.max(1);

    let ct = content_type.unwrap_or("");
    let mut json: Option<serde_json::Value> = None;
    if ct.contains("application/json") || body.trim_start().starts_with('{') {
        json = Some(
            serde_json::from_str(body)
                .map_err(|e| format!("invalid JSON body: {e}"))?,
        );
    }
    let get = |k: &str| -> Option<String> {
        if let Some(v) = json.as_ref().and_then(|j| j.get(k)).filter(|v| !v.is_null()) {
            return Some(if v.is_string() {
                v.as_str().unwrap_or("").to_string()
            } else {
                v.to_string()
            });
        }
        None
    };
    // form / query encoded fallback
    let mut form: Vec<(String, String)> = Vec::new();
    if json.is_none() {
        for pair in body.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            form.push((urldecode(k), urldecode(v)));
        }
    }
    let fget = |k: &str| -> Option<String> {
        get(k).or_else(|| {
            form.iter()
                .find(|(fk, _)| fk == k)
                .map(|(_, v)| v.clone())
        })
    };

    // Model resolution is typed (sd-next style): the picker sends the model type
    // alongside the name, so a bare name is only looked up in dirs of that type.
    let model_ty = fget("model_type").unwrap_or_else(|| "checkpoints".into());
    let upscale = fget("upscale").unwrap_or_default();
    let lora_entries = fget("loras").unwrap_or_default();
    let lora_strength = fget("lora_strength")
        .map(|s| s.trim().parse::<f32>().map_err(|_| "lora_strength must be a number".to_string()))
        .transpose()?
        .unwrap_or(1.0);
    if !(lora_strength.is_finite() && lora_strength >= 0.0) {
        return Err("lora_strength must be a non-negative number".into());
    }
    let output_dir_override = fget("output_dir");

    if let Some(m) = fget("model") {
        if !m.is_empty() && m != "random" {
            model = Some(resolve_typed_model(&cfg, &model_ty, &m));
        }
    }
    if let Some(s) = fget("prompt") { prompt = s; }
    if let Some(s) = fget("negative_prompt") { negative_prompt = s; }
    if let Some(s) = fget("schedule") { schedule = s; }
    if let Some(s) = fget("backend") { backend = s; }
    if let Some(s) = fget("w") { w = s.trim().parse().map_err(|_| "w must be a number")?; }
    if let Some(s) = fget("h") { h = s.trim().parse().map_err(|_| "h must be a number")?; }
    if let Some(s) = fget("steps") { steps = s.trim().parse().map_err(|_| "steps must be a number")?; }
    if let Some(s) = fget("cfg_scale") { cfg_scale = s.trim().parse().map_err(|_| "cfg_scale must be a number")?; }
    if let Some(s) = fget("seed") {
        let s = s.trim();
        // -1 / empty / "random" => random seed per job
        seed = if s.is_empty() || s == "random" || s == "-1" {
            -1
        } else {
            s.parse::<i64>().map_err(|_| "seed must be a number or -1")?
        };
    }
    if let Some(s) = fget("batch") { batch = s.trim().parse().map_err(|_| "batch must be a number")?; }
    if batch == 0 {
        batch = 1;
    }
    // generous per-job batch cap (a job is one prompt; the queue spreads the load)
    if batch > MAX_BATCH {
        return Err(format!("batch size capped at {MAX_BATCH}"));
    }

    if w == 0 || h == 0 || w % 8 != 0 || h % 8 != 0 {
        return Err("width/height must be non-zero multiples of 8".into());
    }
    if !matches!(backend.as_str(), "auto" | "l0" | "vulkan" | "cuda" | "hip" | "cpu") {
        return Err("backend must be one of auto, l0, vulkan, cuda, hip, cpu".into());
    }
    // "auto" stays as-is: backend::resolve (per job) picks the real backend.
    let backend_name = backend.clone();
    let model = model.unwrap_or_else(|| random_model(&cfg));
    if !model.exists() {
        return Err(format!("model not found: {}", model.display()));
    }
    if let Some(d) = &output_dir_override {
        if !d.trim().is_empty() {
            let dir = config::expand_tilde(Path::new(d.trim()));
            let _ = std::fs::create_dir_all(&dir);
            app.cfg.lock().unwrap().output_dir = dir;
        }
    }

    let seed_final: u64 = if seed < 0 {
        let mut rng = rand::rngs::StdRng::from_entropy();
        rng.gen()
    } else {
        seed as u64
    };

    // Output naming: the pipeline auto-names `<000001>-<ISO date>-<model>.<ext>` when it
    // receives the "-" sentinel; the WebUI resolves the real name from the log + gallery.
    let out = PathBuf::from("-");
    let args = Args {
        model,
        prompt,
        negative_prompt,
        output: out,
        w,
        h,
        steps,
        cfg_scale,
        seed: seed_final,
        schedule,
        clip_skip: 1,
        text_encoder2: String::new(),
        backend: Some(backend_name),
        batch,
        init_image: None,
        strength: 1.0,
        save_latents: None,
        verbose: false,
        loras: Vec::new(),
        lora_specs: parse_lora_list(&lora_entries, lora_strength),
        upscale,
        upscale_scale: 4,
    };
    Ok(Job {
        args,
        outputs: Vec::new(),
        submitted: Instant::now(),
    })
}

/// Resolve a model request of a specific type (sd-next style): a bare name is looked
/// up in the configured directories of that model type only.
fn resolve_typed_model(cfg: &Config, ty: &str, name: &str) -> PathBuf {
    if let Some(p) = cfg.find_model_of_type(ty, name) {
        return p;
    }
    // not found: fall back to the untyped lookup for a good error message
    let p = Path::new(name);
    if p.is_absolute() || name.contains('/') {
        return config::expand_tilde(p);
    }
    cfg.model_search_dirs()
        .first()
        .map(|d| d.join(p))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// Pick a random model from the configured dirs (empty path if none exist).
fn random_model(cfg: &Config) -> PathBuf {
    let mut files: Vec<PathBuf> = Vec::new();
    for dir in cfg.model_search_dirs() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() {
                    let l = p.to_string_lossy().to_lowercase();
                    if l.ends_with(".gguf") || l.ends_with(".ckpt") || l.ends_with(".safetensors") {
                        files.push(p);
                    }
                }
            }
        }
    }
    if files.is_empty() {
        return PathBuf::new();
    }
    let mut rng = rand::rngs::StdRng::from_entropy();
    files.swap_remove(rng.gen_range(0..files.len()))
}

/// Parse the LORA picker payload into `<name>@<strength>` specs (the wire format the
/// pipeline understands): a JSON array of `{name, strength}` (or plain names), or a
/// comma-separated list of names. `default_strength` applies to entries without one.
fn parse_lora_list(entries: &str, default_strength: f32) -> Vec<String> {
    let mut out = Vec::new();
    let s = entries.trim();
    if s.is_empty() {
        return out;
    }
    let items: Vec<(String, Option<f32>)> = if s.starts_with('[') {
        serde_json::from_str::<Vec<serde_json::Value>>(s)
            .map(|v| {
                v.into_iter()
                    .filter_map(|e| match e {
                        serde_json::Value::String(name) => Some((name, None)),
                        serde_json::Value::Object(_) => {
                            let name = e.get("name").and_then(|n| n.as_str()).map(str::to_string)?;
                            let strength = e.get("strength").and_then(|x| x.as_f64()).map(|x| x as f32);
                            Some((name, strength))
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_else(|_| vec![(s.to_string(), None)])
    } else {
        s.split(',').filter_map(|n| {
            let n = n.trim();
            (!n.is_empty()).then(|| (n.to_string(), None))
        }).collect()
    };
    for (name, strength) in items {
        let w = strength.unwrap_or(default_strength);
        out.push(format!("{name}@{w}"));
    }
    out
}

fn urldecode(s: &str) -> String {
    let mut out: Vec<u8> = Vec::with_capacity(s.len());
    let mut it = s.bytes();
    loop {
        let b = match it.next() { Some(b) => b, None => break };
        match b {
            b'+' => out.push(b' '),
            b'%' => {
                let h: Vec<u8> = it.by_ref().take(2).collect();
                if h.len() == 2 {
                    if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&h).unwrap_or("00"), 16) {
                        out.push(v);
                    }
                }
            }
            _ => out.push(b),
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// WebUI entry point. CLI flags override the config file; the config file is the
/// persistent store for everything else (host, port, proxy, model dirs, defaults).
pub fn serve(cli_args: &[String]) -> Result<()> {
    let mut cfg = Config::load()?;
    let mut cli_model: Option<String> = None;
    let mut i = 0;
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                if let Some(a) = cli_args.get(i) {
                    cli_model = Some(a.clone());
                }
            }
            "--host" => {
                i += 1;
                if let Some(a) = cli_args.get(i) {
                    cfg.server.host = a.clone();
                }
            }
            // --listen: bind all interfaces (0.0.0.0), same as `--host 0.0.0.0`.
            "--listen" => {
                cfg.server.host = "0.0.0.0".into();
            }
            "--port" => {
                i += 1;
                if let Some(a) = cli_args.get(i) {
                    cfg.server.port = a.parse().expect("--port must be a number");
                }
            }
            other if other.starts_with("--port=") => {
                cfg.server.port = other["--port=".len()..].parse().expect("--port= must be a number");
            }
            other if other.starts_with("--host=") => {
                cfg.server.host = other["--host=".len()..].to_string();
            }
            other if !other.starts_with("--") => {
                cli_model = Some(other.to_string());
            }
            _ => {}
        }
        i += 1;
    }
    // a bare CLI model path becomes an extra search dir
    if let Some(m) = &cli_model {
        let p = config::expand_tilde(Path::new(m));
        if p.is_dir() && !cfg.model_dirs.contains(&p) {
            cfg.model_dirs.push(p);
        }
    }
    cfg.save()?;

    let wrote: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let state = AppState {
        cfg: Arc::new(Mutex::new(cfg)),
        inner: Arc::new(Mutex::new(Inner::default())),
        wrote: wrote.clone(),
    };
    {
        let dir = state.outputs();
        println!("sdrsc-web: output dir {}", dir.display());
    }
    let worker_state = state.clone();
    std::thread::spawn(move || generation_worker(worker_state));

    let rt = tokio::runtime::Runtime::new()?;
    let host = state.cfg.lock().unwrap().server.host.clone();
    let port = state.cfg.lock().unwrap().server.port;
    let cfg_path = config::config_path();
    let app = Router::new()
        .route("/", get(index))
        .route("/webui/{*file}", get(static_asset))
        .route("/api/config", get(api_config).post(api_config_put))
        .route("/api/models", get(api_models))
        .route("/api/schedules", get(api_schedules))
        .route("/api/progress", get(api_progress))
        .route("/api/queue", get(api_queue))
        .route("/api/queue/pause", post(api_queue_pause))
        .route("/api/queue/resume", post(api_queue_resume))
        .route("/api/queue/stop", post(api_queue_stop))
        .route("/api/outputs", get(api_outputs))
        .route("/api/log", get(api_log))
        .route("/txt2img", post(txt2img))
        .route("/outputs/{file}", get(serve_output))
        .with_state(state);

    let addr = format!("{host}:{port}");
    println!("sdrsc-web: classic WebUI on http://{addr} (config: {})", cfg_path.display());
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(&addr))
        .map_err(|e| anyhow::anyhow!("bind {addr}: {e}"))?;
    rt.block_on(axum::serve(listener, app.into_make_service()).into_future())
        .map_err(|e| anyhow::anyhow!("server error: {e}"))?;
    Ok(())
}

async fn index() -> impl IntoResponse {
    let html = std::fs::read_to_string(format!("{ASSETS_DIR}/index.html"))
        .unwrap_or_else(|_| "<h1>sdrsc-web</h1><p>webui/index.html missing</p>".into());
    Html(html)
}

/// Serve files from the webui/ assets dir (style.css, app.js, ...). No path traversal.
async fn static_asset(AxumPath(file): AxumPath<String>) -> axum::response::Response {
    if file.contains("..") || file.starts_with('.') || file.contains("//") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let path = Path::new(ASSETS_DIR).join(std::path::Path::new(&file));
    match std::fs::canonicalize(&path) {
        Ok(p) if p.starts_with(ASSETS_DIR) => match std::fs::read(&p) {
            Ok(bytes) => {
                let mime = match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
                    "css" => "text/css; charset=utf-8",
                    "js" | "mjs" => "text/javascript; charset=utf-8",
                    "html" => "text/html; charset=utf-8",
                    "png" => "image/png",
                    "svg" => "image/svg+xml",
                    "ico" => "image/x-icon",
                    "ttf" => "font/ttf",
                    _ => "application/octet-stream",
                };
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")],
                    bytes,
                )
                    .into_response()
            }
            Err(_) => StatusCode::NOT_FOUND.into_response(),
        },
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Current configuration (for the UI: defaults, model dirs, host/port/proxy).
async fn api_config(State(app): State<AppState>) -> Json<serde_json::Value> {
    let cfg = app.cfg.lock().unwrap().clone();
    Json(config_json(&cfg))
}

fn config_json(cfg: &Config) -> serde_json::Value {
    serde_json::json!({
        "server": { "host": cfg.server.host, "port": cfg.server.port, "proxy": cfg.server.proxy },
        "output_dir": cfg.output_dir.to_string_lossy(),
        "model_dirs": cfg.model_dirs.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
        "models_dir": cfg.models_dir.to_string_lossy(),
        "model_search_dirs": cfg.model_search_dirs().iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
        "model_types": config::MODEL_TYPES.iter().map(|(t, _)| *t).collect::<Vec<_>>(),
        "defaults": {
            "steps": cfg.defaults.steps,
            "cfg_scale": cfg.defaults.cfg_scale,
            "w": cfg.defaults.w,
            "h": cfg.defaults.h,
            "schedule": cfg.defaults.schedule,
            "backend": cfg.defaults.backend,
            "seed": cfg.defaults.seed,
            "batch": cfg.defaults.batch,
            "output_ext": cfg.defaults.output_ext,
        },
        "max_batch": MAX_BATCH,
        "config_path": config::config_path().to_string_lossy(),
    })
}

/// Update persisted settings: server (host/port/proxy) and/or generation defaults.
async fn api_config_put(
    State(app): State<AppState>,
    body: String,
) -> axum::response::Response {
    let v: serde_json::Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("invalid JSON: {e}") })),
            )
                .into_response()
        }
    };
    {
        let mut cfg = app.cfg.lock().unwrap();
        if let Some(server) = v.get("server") {
            if let Some(h) = server.get("host").and_then(|v| v.as_str()) {
                cfg.server.host = h.to_string();
            }
            if let Some(p) = server.get("port").and_then(|v| v.as_u64()) {
                cfg.server.port = p as u16;
            }
            if let Some(p) = server.get("proxy").and_then(|v| v.as_str()) {
                cfg.server.proxy = p.to_string();
            }
        }
        if let Some(d) = v.get("defaults") {
            let dd = &mut cfg.defaults;
            if let Some(x) = d.get("steps").and_then(|v| v.as_u64()) { dd.steps = x as u32; }
            if let Some(x) = d.get("cfg_scale").and_then(|v| v.as_f64()) { dd.cfg_scale = x as f32; }
            if let Some(x) = d.get("w").and_then(|v| v.as_u64()) { dd.w = x as u32; }
            if let Some(x) = d.get("h").and_then(|v| v.as_u64()) { dd.h = x as u32; }
            if let Some(x) = d.get("schedule").and_then(|v| v.as_str()) { dd.schedule = x.into(); }
            if let Some(x) = d.get("backend").and_then(|v| v.as_str()) { dd.backend = x.into(); }
            if let Some(x) = d.get("seed").and_then(|v| v.as_i64()) { dd.seed = x; }
            if let Some(x) = d.get("batch").and_then(|v| v.as_u64()) { dd.batch = (x as u32).max(1); }
        }
        if let Some(dirs) = v.get("model_dirs").and_then(|v| v.as_array()) {
            cfg.model_dirs = dirs
                .iter()
                .filter_map(|v| v.as_str())
                .map(|s| config::expand_tilde(Path::new(s)))
                .collect();
        }
        if let Some(md) = v.get("models_dir").and_then(|v| v.as_str()) {
            cfg.models_dir = config::expand_tilde(Path::new(md));
        }
        if let Some(od) = v.get("output_dir").and_then(|v| v.as_str()) {
            if !od.trim().is_empty() {
                cfg.output_dir = config::expand_tilde(Path::new(od.trim()));
            }
        }
        let save = cfg.save();
        let snapshot = config_json(&cfg);
        drop(cfg);
        return match save {
            Ok(()) => Json(serde_json::json!({ "ok": true, "config": snapshot })).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": format!("save failed: {e}") })),
            )
                .into_response(),
        };
    }
}

/// Models from every configured search dir, grouped by canonical model type
/// (sd-next style: the directory name maps onto the type, nested subdirectories are
/// scanned too).
async fn api_models(State(app): State<AppState>) -> Json<serde_json::Value> {
    let cfg = app.cfg.lock().unwrap().clone();
    // canonical type -> merged file names (deduped)
    let mut by_type: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    let mut dirs_of_type: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    for dir in cfg.model_search_dirs() {
        let dir_name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let ty = config::model_type_for_dir(&dir_name).unwrap_or("other").to_string();
        let mut files: Vec<String> = Vec::new();
        let mut stack = vec![dir.clone()];
        while let Some(d) = stack.pop() {
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if let Some(name) = p.file_name().as_ref().and_then(|s| s.to_str()) {
                        let l = name.to_lowercase();
                        if l.ends_with(".gguf")
                            || l.ends_with(".ckpt")
                            || l.ends_with(".safetensors")
                            || l.ends_with(".pt")
                            || l.ends_with(".pth")
                            || l.ends_with(".bin")
                            || l.ends_with(".onnx")
                        {
                            files.push(name.to_string());
                        }
                    }
                }
            }
        }
        files.sort();
        files.dedup();
        by_type.entry(ty.clone()).or_default().extend(files);
        dirs_of_type.entry(ty).or_default().push(dir.to_string_lossy().into_owned());
    }
    let groups: Vec<serde_json::Value> = by_type
        .into_iter()
        .map(|(ty, mut files)| {
            files.sort();
            files.dedup();
            serde_json::json!({
                "type": ty,
                "dir": dirs_of_type.get(&ty).map(|d| d.join(", ")).unwrap_or_default(),
                "models": files,
            })
        })
        .collect();
    Json(serde_json::json!({ "groups": groups }))
}

const SCHEDULES: &[&str] = &["euler", "euler_a", "heun", "dpm2", "dpm_fast", "lcm"];

async fn api_schedules() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "schedules": SCHEDULES }))
}

/// Full queue view for the UI.
async fn api_queue(State(app): State<AppState>) -> Json<serde_json::Value> {
    let inner = app.inner.lock().unwrap();
    Json(serde_json::json!({
        "paused": inner.paused,
        "running": inner.current.is_some(),
        "jobs": inner.queue.iter().map(job_json).collect::<Vec<_>>(),
        "current": inner.current.as_ref().map(job_json),
        "progress": inner.progress,
        "progress_total": inner.progress_total,
        "queued_steps": inner.queued_steps,
        "jobs_done": inner.job_count,
    }))
}

fn job_json(j: &Job) -> serde_json::Value {
    serde_json::json!({
        "model": j.args.model.to_string_lossy(),
        "prompt": j.args.prompt,
        "negative_prompt": j.args.negative_prompt,
        "seed": j.args.seed,
        "steps": j.args.steps,
        "cfg_scale": j.args.cfg_scale,
        "w": j.args.w,
        "h": j.args.h,
        "schedule": j.args.schedule,
        "backend": j.args.backend_name(),
        "batch": j.args.batch,
        "outputs": j.outputs,
        "waiting_secs": j.submitted.elapsed().as_secs(),
    })
}

async fn api_progress(State(app): State<AppState>) -> Json<serde_json::Value> {
    let inner = app.inner.lock().unwrap();
    Json(serde_json::json!({
        "state": if inner.paused { "paused" } else if inner.current.is_some() { "running" } else if !inner.queue.is_empty() { "pending" } else { "idle" },
        "paused": inner.paused,
        "progress": inner.progress,
        "progress_total": inner.progress_total,
        "queued": inner.queue.len(),
        "queued_steps": inner.queued_steps,
        "jobs_done": inner.job_count,
        "pending_file": inner.current.as_ref().map(|j| j.primary_output()).unwrap_or_default(),
    }))
}

async fn api_log(State(app): State<AppState>) -> Json<serde_json::Value> {
    let inner = app.inner.lock().unwrap();
    Json(serde_json::json!({ "log": inner.log }))
}

/// Files the finished jobs wrote, oldest first — the Gallery lists them.
async fn api_outputs(State(app): State<AppState>) -> Json<serde_json::Value> {
    let wrote = app.wrote.lock().unwrap();
    Json(serde_json::json!({ "files": *wrote, "dir": app.outputs().to_string_lossy() }))
}

fn push_log(inner: &mut Inner, line: String) {
    inner.log.push_back(line);
    while inner.log.len() > 500 {
        inner.log.pop_front();
    }
}

async fn txt2img(
    State(app): State<AppState>,
    headers: HeaderMap,
    body: String,
) -> axum::response::Response {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let job = match parse_txt2img(&app, &body, content_type.as_deref()) {
        Ok(j) => j,
        Err(e) => {
            let mut inner = app.inner.lock().unwrap();
            push_log(&mut inner, format!("sdrsc-web: rejected request: {e}"));
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": e })),
            )
                .into_response();
        }
    };
    {
        let mut inner = app.inner.lock().unwrap();
        inner.queued_steps += job.args.steps as u64 * job.args.batch as u64;
        let desc = job.primary_output();
        inner.queue.push_back(job);
        push_log(&mut inner, format!("sdrsc-web: queued ({desc})"));
    }
    (StatusCode::OK, Json(serde_json::json!({ "queued": true }))).into_response()
}

async fn api_queue_pause(State(app): State<AppState>) -> impl IntoResponse {
    let mut inner = app.inner.lock().unwrap();
    inner.paused = true;
    push_log(&mut inner, "sdrsc-web: queue paused (current job finishes)".into());
    Json(serde_json::json!({ "paused": true }))
}

/// Stop button: abort the current render INCLUDING the rest of its batch (the
/// generator stops mid-denoise) and drop every still-queued job; the queue keeps
/// running (idle) afterwards.
async fn api_queue_stop(State(app): State<AppState>) -> impl IntoResponse {
    let mut inner = app.inner.lock().unwrap();
    let running = inner.current.is_some();
    let mut stopped = false;
    if running {
        if let Ok(guard) = inner.abort.lock() {
            if let Some(flag) = guard.as_ref() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                stopped = true;
            }
        }
    }
    let dropped = inner.queue.len();
    inner.queued_steps = 0;
    inner.queue.clear();
    push_log(
        &mut inner,
        if stopped {
            format!("sdrsc-web: STOP — aborting the current render and its batch ({dropped} queued job(s) dropped)")
        } else {
            format!("sdrsc-web: queue cleared ({dropped} job(s) dropped)")
        },
    );
    Json(serde_json::json!({ "stopped": stopped, "queue_cleared": dropped }))
}

async fn api_queue_resume(State(app): State<AppState>) -> impl IntoResponse {
    let mut inner = app.inner.lock().unwrap();
    inner.paused = false;
    push_log(&mut inner, "sdrsc-web: queue resumed".into());
    Json(serde_json::json!({ "paused": false }))
}

async fn serve_output(
    State(app): State<AppState>,
    AxumPath(file): AxumPath<String>,
) -> axum::response::Response {
    // no path traversal
    if file.contains("..") || file.contains('/') || file.starts_with('.') {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let path = app.outputs().join(std::path::Path::new(&file));
    match std::fs::canonicalize(&path) {
        Ok(p) if p.starts_with(app.outputs()) => match std::fs::read(&path) {
            Ok(bytes) => {
                let mime = if file.ends_with(".png") { "image/png" } else { "image/jpeg" };
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")],
                    bytes,
                )
                    .into_response()
            }
            Err(_) => StatusCode::NOT_FOUND.into_response(),
        },
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Background worker: one generation at a time, FIFO, honoring the pause flag.
fn generation_worker(app: AppState) {
    loop {
        // decide what to run this tick
        let job = {
            let mut inner = app.inner.lock().unwrap();
            if inner.paused {
                None
            } else {
                match inner.queue.pop_front() {
                    Some(j) => {
                        inner.current = Some(j.clone());
                        inner.progress = 0;
                        inner.progress_total = j.args.steps;
                        inner.eta_secs = 0.0;
                        inner.started = Some(Instant::now());
                        inner.queued_steps = inner.queued_steps.saturating_sub(
                            j.args.steps as u64 * j.args.batch as u64,
                        );
                        Some(j)
                    }
                    None => {
                        inner.current = None;
                        None
                    }
                }
            }
        };
        let Some(job) = job else {
            std::thread::sleep(Duration::from_millis(250));
            continue;
        };

        {
            let mut inner = app.inner.lock().unwrap();
            inner.log.push_back(format!(
                "sdrsc-web: generating {} ({}x{}, steps={}, cfg={}, seed={}, batch={})",
                job.primary_output(),
                job.args.w,
                job.args.h,
                job.args.steps,
                job.args.cfg_scale,
                job.args.seed,
                job.args.batch
            ));
            while inner.log.len() > 500 {
                inner.log.pop_front();
            }
        }

        // The log sink also harvests the pipeline's `sdrsc: wrote <path>` lines into
        // the shared `wrote` list, so the Gallery/Output panel can show the files
        // wherever the pipeline actually stored them.
        let worker = app.clone();
        let wrote: Arc<Mutex<Vec<String>>> = app.wrote.clone();
        let mut log_sink = move |line: String| {
            if let Some(rest) = line.strip_prefix("sdrsc: wrote ") {
                let path = rest.split(" (").next().unwrap_or(rest).trim().to_string();
                if let Ok(mut w) = wrote.lock() {
                    if !w.contains(&path) {
                        w.push(path);
                        if w.len() > 512 {
                            w.remove(0);
                        }
                    }
                }
            }
            let mut inner = worker.inner.lock().unwrap();
            inner.log.push_back(line);
            while inner.log.len() > 500 {
                inner.log.pop_front();
            }
        };
        // The abort slot is an Arc clone: the generation thread registers its abort
        // flag in it, the Stop endpoint looks it up and sets it.
        let abort_slot = app.inner.lock().unwrap().abort.clone();
        let outcome = crate::generate_from_args_with_abort(
            job.args.clone(),
            &mut log_sink,
            &abort_slot,
        );

        {
            let mut inner = app.inner.lock().unwrap();
            // release the abort flag for the next job
            if let Ok(mut g) = inner.abort.lock() {
                *g = None;
            }
            inner.progress = inner.progress_total;
            inner.current = None;
            match outcome {
                Ok(()) => {
                    inner.job_count += 1;
                    inner.started = None;
                }
                Err(e) => {
                    let aborted = format!("{e:#}").contains("aborted by user");
                    if aborted {
                        inner.log.push_back(
                            "sdrsc-web: STOPPED: current render (and the rest of its batch) \
aborted; continuing with the next queued job".to_string(),
                        );
                    } else {
                        inner.log.push_back(format!("sdrsc-web: FAILED: {e:#}"));
                    }
                    inner.started = None;
                }
            }
        }
    }
}