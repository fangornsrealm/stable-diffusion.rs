//! Automatic backend selection.
//!
//! The backends that can even be *used* on this machine vary (no Intel Arc here means the l0
//! backend wedges; Mesa ANV wedges on the Arc; NVIDIA's Vulkan ICD wedges the first real gemm; ...),
//! so instead of trusting a hardcoded default we probe what is available and let the first real
//! generation decide: every backend the user might reach is benchmarked once (speed + a numerical
//! stability check against the CPU reference), and the winner is persisted in
//! `~/.config/stable-diffusion.rs/config.yml` (`defaults.backend`) so later runs start on it
//! immediately.
//!
//! Escape hatches, all taking precedence over the probe:
//!   * an explicit `--backend <name>` (anything but `auto`) is honored and persisted,
//!   * `SDRSC_BACKEND` forces a backend,
//!   * the persisted `defaults.backend` is used as-is once the probe has run.

use crate::args::Args;
use crate::config::Config;
use crate::ops::{Act, CpuEngine, Engine};
use anyhow::Result;
use std::time::Instant;

/// All backends known to the pipeline. Order: preference if everything ties.
pub const ALL: &[&str] = &["l0", "vulkan", "cuda", "hip", "cpu"];

/// Construct one backend engine by name. Errors mean "not usable on this machine".
pub fn make_engine(name: &str) -> Result<Box<dyn Engine>> {
    match name {
        "cpu" => Ok(Box::new(CpuEngine)),
        "l0" => Ok(Box::new(crate::ops::L0Engine::new()?)),
        "vulkan" => Ok(Box::new(crate::ops::VulkanEngine::new(0)?)),
        "cuda" => Ok(Box::new(crate::ops::CudaEngine::new(0)?)),
        "hip" => Ok(Box::new(crate::ops::HipEngine::new(0)?)),
        other => anyhow::bail!("unknown backend {other:?} (expected l0, vulkan, cuda, hip or cpu)"),
    }
}

/// One benchmarked backend.
pub struct Probe {
    pub name: String,
    pub device: String,
    /// Best gemm time (it/s) across rounds; None = never completed a round.
    pub best_iters_per_s: Option<f64>,
    /// Whether the output matched the CPU reference within tolerance.
    pub numerically_ok: bool,
    /// Whether any op fell back to the CPU engine mid-run (wedged). A backend that only
    /// completes via fallback is not actually using the GPU — rank it below real GPU results.
    pub wedged: bool,
}

fn is_wedged(e: &dyn Engine) -> bool {
    // The Vulkan/L0/CUDA engines report their state through the name once they fall back
    // ("cpu (vulkan wedged)" & co); CpuEngine is named "cpu".
    let n = e.name();
    n != "cpu" && (n.contains("wedged") || n.contains("fallback"))
}

/// Probe one backend with a fixed gemm benchmark: 1024x1024 @ 2048x2048 weights, `rounds` times,
/// checking every round's output against the CPU reference.
pub fn probe_backend(name: &str, rounds: u32) -> Probe {
    let (m, k, n) = (1024usize, 1024usize, 2048usize);
    let mut p = Probe { name: name.into(), device: String::new(), best_iters_per_s: None, numerically_ok: false, wedged: false };
    let eng = match make_engine(name) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("sdrsc: backend {name}: unavailable ({err})");
            return p;
        }
    };
    let mut first = format!("{:?}", eng.name());
    first.truncate(60);
    p.device = first;

    // Deterministic inputs: same seed on every probe, both engines.
    let mut xs: Vec<f32> = Vec::with_capacity(m * k);
    for i in 0..m * k {
        xs.push(((i as f32 * 0.001).sin() * 0.5) + 0.01);
    }
    let mut ws: Vec<f32> = Vec::with_capacity(n * k);
    for i in 0..n * k {
        ws.push((((i as f32 % 97.0) - 48.0) / 97.0) * 0.2);
    }
    let x = Act::from(&[m, k], xs);
    let w = crate::ops::Weight { rows: n, cols: k, data: ws, id: 0 };
    let mut out_gpu = Act::zeros(&[m, n]);
    let mut out_cpu = Act::zeros(&[m, n]);
    CpuEngine.gemm(&x, &w, None, &mut out_cpu);

    let mut best = f64::INFINITY;
    for round in 0..rounds {
        if is_wedged(eng.as_ref()) {
            eprintln!("sdrsc: backend {name}: device lost at round {round}");
            p.wedged = true;
            break;
        }
        let t = Instant::now();
        eng.gemm(&x, &w, None, &mut out_gpu);
        let dt = t.elapsed().as_secs_f64();
        if dt <= 0.0 {
            continue;
        }
        let its = (2.0 * m as f64 * k as f64 * n as f64) / dt / 1e12;
        best = best.min(its);
        // Numerical stability: compare the first 4096 outputs against the CPU reference.
        let cmp = out_gpu.data.len().min(out_cpu.data.len()).min(4096);
        let mut ok = cmp > 0;
        for i in 0..cmp {
            let (a, b) = (out_gpu.data[i], out_cpu.data[i]);
            if !((a - b).abs() <= 1e-2 + 1e-2 * b.abs()) {
                ok = false;
                break;
            }
        }
        if !ok {
            eprintln!("sdrsc: backend {name}: wrong results at round {round}");
            p.numerically_ok = false;
            break;
        }
        p.numerically_ok = true;
    }
    if best.is_finite() {
        p.best_iters_per_s = Some(best);
    }
    // The engine reports its own state through the name once ops start falling back.
    if is_wedged(eng.as_ref()) {
        p.wedged = true;
    }
    p
}

/// Probe every candidate backend (skipping blacklisted ones) and print a table.
/// The fastest numerically-OK backend wins.
pub fn benchmark_all(rounds: u32) -> Vec<Probe> {
    let blacklist = Config::load().map(|c| c.backend_blacklist).unwrap_or_default();
    let mut probes = Vec::new();
    for &name in ALL {
        if blacklist.iter().any(|b| b == name) && name != "cpu" {
            eprintln!("sdrsc: backend {name}: blacklisted (wedged in a previous run); skipping");
            continue;
        }
        probes.push(probe_backend(name, rounds));
    }
    eprintln!("sdrsc: backend benchmark (gemm 1024x2048x1024, best of {rounds} rounds):");
    for p in &probes {
        let (speed, ok) = match p.best_iters_per_s {
            Some(t) if p.numerically_ok && !p.wedged => (format!("{t:8.2} TFLOP/s"), "ok".to_string()),
            Some(_) => ("      --".to_string(), "unstable (wedged/wrong)".to_string()),
            None => ("      --".to_string(), "unusable".to_string()),
        };
        eprintln!("sdrsc:   {:>7}: {speed}  [{ok}]  {}", p.name, p.device);
    }
    probes
}

/// Pick the winner from the probe table: fastest numerically-OK, non-wedged backend; if every GPU
/// wedged, cpu (which is always stable).
pub fn pick_winner(probes: &[Probe]) -> String {
    let mut best: Option<(&Probe, f64)> = None;
    for p in probes {
        if let (Some(t), true) = (p.best_iters_per_s, p.numerically_ok && !p.wedged) {
            match best {
                None => best = Some((p, t)),
                Some((_, bt)) if t > bt => best = Some((p, t)),
                _ => {}
            }
        }
    }
    match best {
        Some((p, _)) => p.name.clone(),
        None => "cpu".into(),
    }
}

/// Record a wedged backend so the next `auto` run skips it. Called from the engine fallback path.
///
/// NOTE: a backend that wedges on EVERY run (NVIDIA's Vulkan ICD, Xid 109 — see README) is still
/// blacklisted, because `auto` would otherwise re-probe it on every run and burn minutes on a
/// device that cannot work. The user can always force it with `--backend vulkan`; the wedge then
/// falls back to CPU mid-run and the image is still correct.
pub fn blacklist(name: &str) {
    if name.is_empty() || name == "cpu" || !ALL.contains(&name) {
        return;
    }
    let mut cfg = match Config::load() {
        Ok(c) => c,
        Err(_) => return,
    };
    if !cfg.backend_blacklist.iter().any(|b| b == name) {
        cfg.backend_blacklist.push(name.to_string());
        // A blacklisted backend must not stay the persisted default either.
        if cfg.defaults.backend == name {
            cfg.defaults.backend = "cpu".into();
        }
        eprintln!("sdrsc: backend {name} blacklisted after a wedged run (auto will re-benchmark)");
        let _ = cfg.save();
    }
}

/// Resolve the backend for a run.
///
/// * `SDRSC_BACKEND` (explicit, never persisted) wins.
/// * An explicit `--backend <name>` is persisted and used.
/// * `--backend auto`: use the persisted `defaults.backend` when it is still usable on this
///   machine; otherwise run the benchmark (skipping blacklisted backends) and persist the winner.
/// * The built-in default ("l0") behaves like `auto` when no config exists yet.
pub fn resolve(args: &mut Args) {
    // Environment override: hard force, not persisted.
    if let Ok(b) = std::env::var("SDRSC_BACKEND") {
        if !b.is_empty() && b != "auto" {
            args.backend = Some(b);
            return;
        }
    }
    // The untouched clap default ("l0") is treated as `auto` on a first run: if no config
    // exists yet, benchmark; once one does, the persisted default rules.
    let auto = args.backend_name() == "auto";
    if !auto {
        // User pinned a backend: honor it and remember it as the default.
        let mut cfg = Config::load().unwrap_or_default();
        if cfg.defaults.backend != args.backend_name() {
            cfg.defaults.backend = args.backend_name().to_string();
            let _ = cfg.save();
        }
        return;
    }
    let mut cfg = match Config::load() {
        Ok(c) => c,
        Err(_) => {
            // First run ever: benchmark and persist.
            let winner = pick_winner(&benchmark_all(2));
            eprintln!("sdrsc: auto backend selection -> {winner}");
            let mut cfg = Config::default();
            cfg.defaults.backend = winner.clone();
            let _ = cfg.save();
            args.backend = Some(winner);
            return;
        }
    };
    // auto: trust the persisted default when it passes a quick sanity check; else re-benchmark.
    let mut fail_this_run: Option<String> = None;
    let persisted = cfg.defaults.backend.clone();
    if !persisted.is_empty() && persisted != "auto" && !cfg.backend_blacklist.contains(&persisted) {
        let probe = probe_backend(&persisted, 1);
        if probe.best_iters_per_s.is_some() && probe.numerically_ok && !probe.wedged {
            args.backend = Some(persisted);
            return;
        }
        eprintln!("sdrsc: persisted backend '{persisted}' fails its sanity check; re-benchmarking");
        fail_this_run = Some(persisted);
    }
    let winner = pick_winner(&benchmark_all(2));
    eprintln!("sdrsc: auto backend selection -> {winner}");
    cfg.defaults.backend = winner.clone();
    // A backend that failed its sanity check stays blacklisted, but only once the benchmark
    // proved something else works (a wedge can be transient, e.g. under GPU contention).
    if let Some(failed) = &fail_this_run {
        if winner != *failed && !cfg.backend_blacklist.contains(failed) {
            cfg.backend_blacklist.push(failed.clone());
        }
    }
    let _ = cfg.save();
    args.backend = Some(winner);
}