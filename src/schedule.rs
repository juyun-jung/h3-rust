//! Sigma schedules and samplers: exact port of minimax_h3_mlx/scheduler.py and the schedule
//! helpers of pipeline.py (float32 host arithmetic where Python uses np.float32).
use anyhow::{bail, ensure, Result};

/// scheduler._linspace_1_to_0
pub fn linspace_1_to_0(n: usize) -> Vec<f32> {
    // float(np.float32((end - start) / np.float32(n - 1))): float32 division
    let step = ((-1.0f32) / ((n - 1) as f32)) as f64;
    let half = n / 2;
    (0..n).map(|i| {
        let v = if i < half { 1.0 + step * i as f64 } else { 0.0 - step * (n - 1 - i) as f64 };
        v as f32
    }).collect()
}

#[derive(Debug, Clone)]
pub struct Schedule { pub shift: f64, pub sigmas: Vec<f32>, pub timesteps: Vec<f32> }

impl Schedule {
    fn from_values(shift: f64, values: Vec<f32>) -> Self {
        let timesteps = values[..values.len() - 1].iter().map(|s| (1.0 - *s as f64) as f32).collect();
        Self { shift, sigmas: values, timesteps }
    }
    /// MiniMaxH3Scheduler.set_timesteps(N) ("simple")
    pub fn simple(shift: f64, n: usize) -> Result<Self> {
        ensure!(n >= 2, "steps must be >= 2");
        let base = linspace_1_to_0(n);
        let s32 = shift as f32;
        let sm1 = (shift - 1.0) as f32;
        let mut values: Vec<f32> = vec![];
        for b in base {
            let v = (s32 * b) / (1.0f32 + sm1 * b);
            if values.last() != Some(&v) { values.push(v); }
        }
        Ok(Self::from_values(shift, values))
    }
    /// set_timesteps(sigmas=...) with validation
    pub fn explicit(shift: f64, values: Vec<f32>) -> Result<Self> {
        let dec = values.windows(2).all(|w| w[1] < w[0]);
        if values.len() < 2 || !dec || *values.last().unwrap() != 0.0 {
            bail!("sigmas must hold >= 2 strictly decreasing values ending at 0.0");
        }
        Ok(Self::from_values(shift, values))
    }
}

/// scheduler.linear_quadratic_schedule (float64)
pub fn linear_quadratic_schedule(steps: usize, threshold_noise: f64) -> Vec<f64> {
    if steps == 1 { return vec![1.0, 0.0]; }
    let ls = steps / 2;
    let mut sched: Vec<f64> = (0..ls).map(|i| i as f64 * threshold_noise / ls as f64).collect();
    let diff = ls as f64 - threshold_noise * steps as f64;
    let qs = steps - ls;
    let qc = diff / (ls * qs * qs) as f64;
    let lc = threshold_noise / ls as f64 - 2.0 * diff / (qs * qs) as f64;
    let c = qc * (ls * ls) as f64;
    for i in ls..steps { sched.push(qc * ((i * i) as f64) + lc * i as f64 + c); }
    sched.push(1.0);
    sched.into_iter().map(|x| (1.0 - x) * 1.0).collect()
}

pub fn time_shift_sigma(s: &[f64], from: f64, to: f64) -> Vec<f64> {
    s.iter().map(|&x| {
        if x <= 0.0 { return 0.0; }
        let base = x / (from + x * (1.0 - from));
        to * base / (1.0 + (to - 1.0) * base)
    }).collect()
}

fn sigma_list(s: &[f64]) -> Vec<f32> {
    let mut v: Vec<f32> = s.iter().map(|x| *x as f32).collect();
    if let Some(l) = v.last_mut() { *l = 0.0; }
    v
}

/// pipeline._build_schedules
pub fn build_schedules(steps: usize, scheduler: &str, shift_v: f64, shift_a: f64) -> Result<(Schedule, Schedule)> {
    match scheduler {
        "simple" => Ok((Schedule::simple(shift_v, steps)?, Schedule::simple(shift_a, steps)?)),
        "linear_quadratic" => {
            ensure!(steps >= 2, "linear_quadratic needs steps >= 2");
            let sv = linear_quadratic_schedule(steps - 1, 0.025);
            let sa = time_shift_sigma(&sv, shift_v, shift_a);
            Ok((Schedule::explicit(shift_v, sigma_list(&sv))?, Schedule::explicit(shift_a, sigma_list(&sa))?))
        }
        _ => bail!("unknown scheduler {scheduler}; expected simple or linear_quadratic"),
    }
}

/// pipeline._build_partial_schedules (two-pass refine): Comfy BasicScheduler(steps, denoise=strength).
/// The full grid has max(int(steps/strength), steps) intervals on the base axis; the last steps+1 points
/// are kept (np.linspace in float64, shifted in float64, then float32).
pub fn build_partial_schedules(steps: usize, strength: f64, scheduler: &str, shift_v: f64, shift_a: f64) -> Result<(Schedule, Schedule)> {
    ensure!(strength > 0.0 && strength <= 1.0 && steps >= 1, "need 0 < strength <= 1 and steps >= 1, got {strength}, {steps}");
    let total = ((steps as f64 / strength) as usize).max(steps);
    match scheduler {
        "simple" => {
            // np.linspace(1.0, 0.0, total + 1): i * (-1/total) + 1.0, last = 0.0 exactly
            let step = (0.0f64 - 1.0) / total as f64;
            let mut lin: Vec<f64> = (0..=total).map(|i| i as f64 * step + 1.0).collect();
            *lin.last_mut().unwrap() = 0.0;
            let base = &lin[lin.len() - (steps + 1)..];
            let mk = |shift: f64| -> Result<Schedule> {
                let v: Vec<f32> = base.iter().map(|b| ((shift * b) / (1.0 + (shift - 1.0) * b)) as f32).collect();
                Schedule::explicit(shift, v)
            };
            Ok((mk(shift_v)?, mk(shift_a)?))
        }
        "linear_quadratic" => {
            let full = linear_quadratic_schedule(total, 0.025);
            let sv = full[full.len() - (steps + 1)..].to_vec();
            let sa = time_shift_sigma(&sv, shift_v, shift_a);
            Ok((Schedule::explicit(shift_v, sigma_list(&sv))?, Schedule::explicit(shift_a, sigma_list(&sa))?))
        }
        _ => bail!("unknown scheduler {scheduler}; expected simple or linear_quadratic"),
    }
}

/// Scalar coefficients of one Euler step (scheduler.MiniMaxH3Scheduler.step), all f32.
/// Returns (sigma_from_timestep, ratio, one_minus_ratio).
pub fn euler_coeffs(sched: &Schedule, i: usize) -> (f32, f32, f32) {
    let t = sched.timesteps[i];
    let sft = 1.0f32 - t;
    let ratio = sched.sigmas[i + 1] / sched.sigmas[i];
    (sft, ratio, 1.0f32 - ratio)
}

/// LCM coefficients: (sigma_from_timestep, Some((s, 1-s as python double -> f32)) if re-noising)
pub fn lcm_coeffs(sched: &Schedule, i: usize) -> (f32, Option<(f32, f32)>) {
    let sft = 1.0f32 - sched.timesteps[i];
    let s = sched.sigmas[i + 1];
    if s <= 0.0 { (sft, None) } else { (sft, Some((s, (1.0 - s as f64) as f32))) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steps9() {
        let s = Schedule::simple(12.0, 9).unwrap();
        assert_eq!(s.sigmas.len(), 9);
        assert_eq!(s.sigmas[0], 1.0);
        assert_eq!(*s.sigmas.last().unwrap(), 0.0);
    }
}
