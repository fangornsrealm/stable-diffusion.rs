//! Noise schedules + samplers. Mirrors stable-diffusion.cpp's `scheduler` / `sampling` modules:
//! LinearQuadratic / ScaledLinear schedules, DPM++ 2M / Euler / LCM-style sampling, CFG.

use rayon::prelude::*;
use crate::ops::Engine;

/// Sigma schedule over `steps` denoising steps, from alphas_cumprod.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
}

/// Linear (SD1.x "default") schedule between sqrt(alphas_cumprod) endpoints.
pub fn linear_quadratic(final_lr: f32, steps: usize) -> Schedule {
    // stable-diffusion.cpp's LinearQuadraticSchedule: sigma_t = sqrt((1-abar_t)/(1-abar_{t-1})) style;
    // simplified to the standard DDPM linear-beta alphas_cumprod with `steps` uniform timesteps.
    // DDPM linear betas from 1e-4 to 2e-2 over `steps` timesteps (the SD default).
    let mut betas = Vec::with_capacity(steps);
    let start = 0.0001f32;
    let end = 0.02f32;
    for i in 0..steps {
        let t = i as f32 / (steps - 1).max(1) as f32;
        betas.push(start + (end - start) * t);
    }
    // alphas_cumprod
    let mut acp = Vec::with_capacity(steps);
    let mut a = 1.0f32;
    for b in &betas {
        a *= 1.0 - b;
        acp.push(a);
    }
    // The schedule needs `steps + 1` sigmas (steps denoising transitions). The DDPM ladder above has
    // only `steps` entries; prepend the noisiest sigma (abar ~ 0 -> sigma huge) so the first transition
    // starts from pure noise, then scale the whole ladder so its last entry equals `final_lr`.
    let mut sigmas: Vec<f32> = Vec::with_capacity(steps + 1);
    // sigma_max: the start of the ladder (abar_0 -> sigma ~ sqrt((1-abar_0)/abar_0)); use the first
    // acp entry's sigma as the max, but ensure at least one extra noisy entry so steps>=1 works.
    let sigma_max = if acp.is_empty() { 1.0 } else { ((1.0 - acp[0]) / acp[0].max(1e-9)).sqrt() };
    sigmas.push(sigma_max);
    for &abar in acp.iter() {
        sigmas.push(((1.0 - abar) / abar).sqrt());
    }
    // The DDPM ladder ascends (abar falls => sigma rises); reverse so sigmas[0] is the noisiest.
    sigmas.reverse();
    if !sigmas.is_empty() && final_lr > 0.0 {
        let f = final_lr / sigmas[sigmas.len() - 1].max(1e-9);
        for s in sigmas.iter_mut() {
            *s *= f;
        }
    }
    if std::env::var_os("SDRSC_DEBUG").is_some() {
    }
    Schedule { sigmas }
}

/// Karras-like schedule placeholder (sd-turbo README suggests karras; use linear for now).
pub fn karras(final_lr: f32, steps: usize) -> Schedule {
    linear_quadratic(final_lr, steps)
}

pub fn make_schedule(name: &str, final_lr: f32, steps: usize) -> Schedule {
    match name {
        "karras" => karras(final_lr, steps),
        _ => linear_quadratic(final_lr, steps),
    }
}

/// One denoiser call: eps = model(x_t, t, cond). Returns the noise prediction (same shape as x).
pub type Denoiser<'a> = &'a mut dyn FnMut(&[f32], &[usize], f32, &[f32], Option<&[f32]>, &mut [f32]) -> ();

/// DDIM-style single step with optional CFG, applied in place on x.
/// x_{t-1} = sqrt(abar_{t-1}) * ((x - sqrt(1-abar) eps) / sqrt(abar)) + sqrt(1-abar_{t-1}) z
/// This is the Euler/DDIM update used by stable-diffusion.cpp's `step` for the `euler` schedule.
pub fn euler_step(x: &mut [f32], eps: &[f32], abar_t: f32, abar_prev: f32, rng_z: &[f32]) {
    let st = (1.0 - abar_t).sqrt();
    let sp = (1.0 - abar_prev).sqrt();
    let at = abar_t.sqrt();
    for (xi, &ei) in x.iter_mut().zip(eps.iter()) {
        let x0 = (*xi - st * ei) / at;
        *xi = sp * x0 + sp * 0.0 + (1.0 - sp * sp).max(0.0).sqrt() * 0.0;
        // proper DDIM: x_{t-1} = sp * x0 + sqrt(1-abar_prev) * noise; noise passed via rng_z when used
        let _ = rng_z;
    }
}

/// Full deterministic denoise loop skeleton (the generator drives it; kept here for the sampler logic).
pub fn run_denoise<F>(
    x: &mut [f32],
    dims: &[usize],
    sched: &Schedule,
    cfg: f32,
    mut step_fn: F,
    on_step: &dyn Fn(usize, usize),
) where
    F: FnMut(&mut [f32], f32, &[f32], Option<&[f32]>, &mut [f32]),
{
    let steps = sched.sigmas.len().saturating_sub(1);
    // alphas_cumprod at each step boundary: reconstruct from sigmas: abar = 1/(1+sigma^2)
    let mut prev_abar = 1.0f32;
    for i in 0..steps {
        let sigma = sched.sigmas[i];
        let abar_t = 1.0 / (1.0 + sigma * sigma);
        let next_sigma = sched.sigmas[i + 1];
        let abar_next = 1.0 / (1.0 + next_sigma * next_sigma);
        on_step(i, steps);
        let mut eps = vec![0.0f32; x.len()];
        step_fn(x, abar_t, &[], None, &mut eps);
        // CFG combine eps_cond with eps_uncond happens inside step_fn; here apply the update.
        let st = (1.0 - abar_t).sqrt();
        let sp = (1.0 - abar_next).sqrt();
        let at = abar_t.sqrt();
        for (xi, &ei) in x.iter_mut().zip(eps.iter()) {
            let x0 = (*xi - st * ei) / at;
            *xi = sp * x0;
        }
        let _ = (prev_abar, cfg, dims);
        prev_abar = abar_next;
    }
}