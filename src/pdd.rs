//! PDD bank heads: exact port of minimax_h3_mlx/pdd.py (head_span, offset_weights, project_bank).
use crate::dit::Linear;
use crate::geometry::np_pairwise_sum;
use anyhow::{anyhow, bail, Result};
use mlx_rs::{ops, Array};

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

/// (sigma_v, sigma_v_next, sigma_a, sigma_a_next, shift_v, shift_a), as Python floats.
#[derive(Debug, Clone, Copy)]
pub struct PddContext { pub sv: f64, pub svn: f64, pub sa: f64, pub san: f64, pub shift_v: f64, pub shift_a: f64 }

pub fn head_span(n: i64, sigma: f64, sigma_next: f64, flow_shift: f64) -> Result<(i64, i64)> {
    if n < 1 || !flow_shift.is_finite() || flow_shift <= 0.0 { bail!("Invalid PDD bank/shift"); }
    if !(0.0 <= sigma_next && sigma_next <= sigma && sigma <= 1.0) { bail!("Invalid PDD sigma pair: {sigma}, {sigma_next}"); }
    let index = |s: f64| -> i64 {
        let (s, sh) = (s as f32, flow_shift as f32);
        let base = s / (sh + s * (1.0f32 - sh));
        (((1.0f32 - base) as f64) * n as f64).round_ties_even() as i64
    };
    let start = index(sigma).min(n - 1);
    let stop = index(sigma_next).max(start + 1);
    Ok((start, stop))
}

pub fn validate_stream_pair(c: &PddContext) -> Result<()> {
    let base = |s: f64, sh: f64| s / (sh + s * (1.0 - sh));
    if !(0.0 <= c.san && c.san <= c.sa && c.sa <= 1.0) || c.shift_a <= 0.0 { bail!("Invalid PDD audio sigma pair/shift"); }
    for (v, a) in [(c.sv, c.sa), (c.svn, c.san)] {
        if (base(v, c.shift_v) - base(a, c.shift_a)).abs() > 2e-6 { bail!("PDD video/audio schedules disagree on their base-time interval."); }
    }
    Ok(())
}

pub fn offset_weights(n: i64, start: i64, stop: i64, fs: f64) -> Result<(i64, Vec<f32>)> {
    if !(0 <= start && start < stop && stop <= n) || fs <= 0.0 { bail!("Invalid PDD span/shift"); }
    // np.linspace(1.0, 0.0, n + 1): arange * (-1/n) + 1, last element = stop
    let step = (0.0 - 1.0) / n as f64;
    let mut grid: Vec<f64> = (0..=n).map(|i| i as f64 * step + 1.0).collect();
    *grid.last_mut().unwrap() = 0.0;
    let f: Vec<f64> = grid.iter().map(|g| 1.0 - fs * g / (1.0 + (fs - 1.0) * g)).collect();
    let dt: Vec<f64> = (start..stop).map(|i| f[i as usize + 1] - f[i as usize]).collect();
    let sum = np_pairwise_sum(&dt);
    let w: Vec<f32> = dt.iter().map(|d| (d / sum) as f32).collect();
    let first = start.max(1);
    Ok((first, w[(first - start) as usize..].to_vec()))
}

/// h @ weight.T + bias with the bank fused into weight/bias (pdd.project_bank, xp = mlx).
pub fn project_bank(head: &Linear, h: &Array, n: i64, start: i64, stop: i64, fs: f64) -> Result<Array> {
    if head.quant.is_some() { bail!("PDD heads must be unquantized"); }
    let (first, weights) = offset_weights(n, start, stop, fs)?;
    let ws = head.weight.shape().to_vec();
    let rows = head.weight.reshape(&[n as i32, -1, ws[1]]).map_err(e)?;
    let bias = head.bias.as_ref().ok_or_else(|| anyhow!("PDD head without bias"))?;
    let biases = bias.reshape(&[n as i32, -1]).map_err(e)?;
    use mlx_rs::ops::indexing::IndexOp;
    let mut weight = rows.index(0);
    let mut b = biases.index(0);
    let w_arr = if first < stop {
        Some(Array::from_slice(&weights, &[weights.len() as i32]).as_dtype(h.dtype()).map_err(e)?)
    } else { None };
    if let Some(w) = &w_arr {
        let r = rows.index(first as i32..stop as i32);
        let bb = biases.index(first as i32..stop as i32);
        weight = weight.add(ops::einsum("n,noi->oi", [w, &r]).map_err(e)?).map_err(e)?;
        b = b.add(ops::einsum("n,no->o", [w, &bb]).map_err(e)?).map_err(e)?;
    }
    let y = h.matmul(weight.transpose().map_err(e)?).map_err(e)?.add(&b).map_err(e)?;
    let lora = head.lora.borrow();
    if lora.is_empty() { return Ok(y); }
    let w32 = if first < stop {
        Some(Array::from_slice(&weights, &[weights.len() as i32]))
    } else { None };
    let mut fused_terms = Vec::with_capacity(lora.len());
    for t in lora.iter() {
        let bs = t.b.shape().to_vec();
        let b_rows = t.b.reshape(&[n as i32, -1, bs[1]]).map_err(e)?;
        let mut b_fused = b_rows.index(0);
        if let Some(w) = &w32 {
            let br = b_rows.index(first as i32..stop as i32);
            b_fused = b_fused.add(ops::einsum("n,nor->or", [w, &br]).map_err(e)?).map_err(e)?;
        }
        fused_terms.push(crate::lora::Term { a: t.a.clone(), b: b_fused, scale: t.scale, s: t.s.clone() });
    }
    crate::lora::apply_terms(y, h, &fused_terms)
}
