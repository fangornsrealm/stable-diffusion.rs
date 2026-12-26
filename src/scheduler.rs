//! Noise schedules + samplers. Matches stable-diffusion.cpp's discrete scheduler:
//! a table of `steps + 1` sigmas (last = 0) sampled from the DDPM alphas_cumprod at
//! uniformly spaced integer timesteps, plus the per-step integer timestep to feed the
//! UNet's time embedding. The denoiser update is the eps-prediction Euler step
//! (stable-diffusion.cpp `sample_euler_ancestral` with eta = 0):
//!   x0     = x - sigma * eps            (c_skip = 1, c_out = -sigma)
//!   x_next = (sigma_to / sigma) * x + (1 - sigma_to / sigma) * x0

/// Discrete schedule over `steps` denoising steps.
#[derive(Debug, Clone)]
pub struct Schedule {
    /// `steps + 1` sigmas, noisiest first, last is 0.
    pub sigmas: Vec<f32>,
    /// The integer timestep (0..=999) for each of the `steps` transitions — the value
    /// the reference feeds the UNet's sinusoidal time embedding.
    pub timesteps: Vec<u32>,
    /// sigma at the noisiest step; initial latents are `sigma_max * N(0,1)`.
    pub sigma_max: f32,
}

/// DDPM linear-in-sqrt-space betas: beta_j = (sb0 + j*(sb1-sb0)/(N-1))^2.
/// Two families, matching stable-diffusion.cpp `CompVisDenoiser` (denoiser.hpp ~line 2680):
///   * SD1.x : beta_start=0.0001, beta_end=0.02   (CLIP hidden 768)
///   * SD2.x : beta_start=0.00085, beta_end=0.012 (CLIP hidden 1024)
/// sdrsc picks the family from the model's CLIP embedding dim (768 vs 1024) — the same
/// discriminator stable-diffusion.cpp uses for `VERSION_SD1` vs `VERSION_SD2`.
fn ddpm_alphas_cumprod(n: usize, beta_start: f32, beta_end: f32) -> Vec<f32> {
    let sb0 = beta_start.sqrt();
    let sb1 = beta_end.sqrt();
    let mut acp = Vec::with_capacity(n);
    let mut a = 1.0f32;
    for j in 0..n {
        let sb = sb0 + j as f32 * ((sb1 - sb0) / (n - 1).max(1) as f32);
        let b = sb * sb;
        a *= 1.0 - b;
        acp.push(a);
    }
    acp
}

/// Whether the model is an SD2-family (CLIP hidden 1024) vs SD1 (768). sdrsc loads the CLIP
/// text encoder early; `clip_dim` is its embedding dim. Fall back to SD1 if unknown.
#[inline]
fn is_sd2(clip_dim: Option<usize>) -> bool {
    clip_dim.map(|d| d >= 1024).unwrap_or(false)
}

/// sigma(t) = sqrt((1 - abar_t) / abar_t).
fn sigma_of_abar(abar: f32) -> f32 {
    ((1.0 - abar) / abar.max(1e-9)).sqrt()
}

/// The discrete schedule stable-diffusion.cpp uses (denoiser.hpp `DiscreteScheduler`):
/// `step = t_max / (n-1)`; `t_i = t_max - step*i` (i.e. t = [t_max, t_max-step, ..., 0]);
/// each mapped through the model's sigma table (DDPM alphas_cumprod) to a sigma, ending at 0.
/// The beta family is chosen from the model's CLIP hidden dim (SD1 = 768, SD2 = 1024).
pub fn discrete(steps: usize, clip_dim: Option<usize>) -> Schedule {
    const T_MAX: u32 = 999;
    let (bs, be) = if is_sd2(clip_dim) {
        (0.00085f32, 0.012f32)
    } else {
        (0.0001f32, 0.02f32)
    };
    let acp = ddpm_alphas_cumprod(1000, bs, be);
    let steps = steps.max(1);
    let mut sigmas = Vec::with_capacity(steps + 1);
    let mut timesteps = Vec::with_capacity(steps);
    if steps == 1 {
        let s = sigma_of_abar(acp[T_MAX as usize]);
        timesteps.push(T_MAX);
        sigmas.push(s);
        sigmas.push(0.0);
        return Schedule { sigmas, timesteps, sigma_max: s };
    }
    let step = T_MAX as f32 / (steps as f32 - 1.0);
    for i in 0..steps {
        let t = (T_MAX as f32 - step * i as f32).round().clamp(0.0, T_MAX as f32) as u32;
        timesteps.push(t);
        sigmas.push(sigma_of_abar(acp[t as usize]));
    }
    sigmas.push(0.0);
    let sigma_max = sigmas[0];
    Schedule { sigmas, timesteps, sigma_max }
}

pub fn make_schedule(_name: &str, _final_lr: f32, steps: usize, clip_dim: Option<usize>) -> Schedule {
    discrete(steps, clip_dim)
}
