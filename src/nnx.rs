//! Small op-for-op mirrors of the mlx.nn layers the VAEs / upscalers use (mlx 0.32.4 semantics):
//! nn.Linear (addmm), nn.GroupNorm(pytorch_compatible=True), nn.LayerNorm, nn.RMSNorm, the
//! compiled shapeless nn.silu, plus axis slicing and a per-stage dump recorder.
use crate::weights::Weights;
use anyhow::{anyhow, Result};
use mlx_rs::{fast, ops, Array, Dtype};
use std::cell::RefCell;

pub fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

/// A Python float/int scalar applied to an array of dtype `dt` (MLX weak-scalar semantics).
pub fn sc(v: f32, dt: Dtype) -> Result<Array> { Array::from_f32(v).as_dtype(dt).map_err(e) }

/// nn.silu: `x * sigmoid(x)` under `mx.compile(shapeless=True)` (mlx-rs nn::silu is the same compiled graph).
pub fn silu(x: &Array) -> Result<Array> { mlx_rs::nn::silu(x).map_err(e) }

/// `x[(:,)*axis, start:stop]`
pub fn sl(x: &Array, axis: i32, start: i32, stop: i32) -> Result<Array> {
    let ax = if axis < 0 { x.ndim() as i32 + axis } else { axis };
    let n = x.shape()[ax as usize];
    let start = start.clamp(0, n);
    let stop = stop.clamp(start, n);
    if start == 0 && stop == n { return Ok(x.clone()); }
    let mut idx = Vec::with_capacity(2);
    if start > 0 { idx.push(start); }
    if stop < n { idx.push(stop); }
    let parts = x.split_at_indices(&idx, ax).map_err(e)?;
    Ok(parts[if start > 0 { 1 } else { 0 }].clone())
}

/// nn.Linear: `addmm(bias, x, W.T)` (or `x @ W.T`).
pub struct Linear { pub weight: Array, pub bias: Option<Array> }
impl Linear {
    pub fn load(w: &Weights, p: &str) -> Result<Self> {
        Ok(Self { weight: w.get(&format!("{p}.weight"))?, bias: w.opt(&format!("{p}.bias")) })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let wt = self.weight.transpose().map_err(e)?;
        match &self.bias {
            Some(b) => ops::addmm(b, x, &wt, None, None).map_err(e),
            None => x.matmul(&wt).map_err(e),
        }
    }
    /// The upscalers' `_Linear`: `x @ W.T + b` (matmul then add, not addmm).
    pub fn forward_mm_add(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(self.weight.transpose().map_err(e)?).map_err(e)?;
        match &self.bias { Some(b) => y.add(b).map_err(e), None => Ok(y) }
    }
}

/// nn.GroupNorm(groups, dims, eps, affine=True, pytorch_compatible=True) over (B, ..., C).
pub struct GroupNorm { pub weight: Array, pub bias: Array, pub groups: i32, pub eps: f32 }
impl GroupNorm {
    pub fn load(w: &Weights, p: &str, groups: i32, eps: f32) -> Result<Self> {
        Ok(Self { weight: w.get(&format!("{p}.weight"))?, bias: w.get(&format!("{p}.bias"))?, groups, eps })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape().to_vec();
        let (b, dims) = (sh[0], *sh.last().unwrap());
        let gs = dims / self.groups;
        let y = x.reshape(&[b, -1, self.groups, gs]).map_err(e)?;
        let y = y.transpose_axes(&[0, 2, 1, 3]).map_err(e)?.reshape(&[b, self.groups, -1]).map_err(e)?;
        let y = fast::layer_norm(&y, None, None, self.eps).map_err(e)?;
        let y = y.reshape(&[b, self.groups, -1, gs]).map_err(e)?;
        let y = y.transpose_axes(&[0, 2, 1, 3]).map_err(e)?.reshape(&sh).map_err(e)?;
        self.weight.multiply(&y).map_err(e)?.add(&self.bias).map_err(e)
    }
}

/// nn.LayerNorm (affine) -> mx.fast.layer_norm.
pub struct LayerNorm { pub weight: Option<Array>, pub bias: Option<Array>, pub eps: f32 }
impl LayerNorm {
    pub fn load(w: &Weights, p: &str, eps: f32) -> Result<Self> {
        Ok(Self { weight: w.opt(&format!("{p}.weight")), bias: w.opt(&format!("{p}.bias")), eps })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        fast::layer_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps).map_err(e)
    }
}

/// Linear resize along one axis, PyTorch align_corners=False (latent_upscaler._resize_axis):
/// indices in float64 on the host exactly like NumPy, weights cast to f32 then to x.dtype.
pub fn resize_axis(x: &Array, axis: i32, out: i32) -> Result<Array> {
    let n = x.shape()[axis as usize];
    if n == out { return Ok(x.clone()); }
    let ratio = n as f64 / out as f64;
    let (mut i0v, mut i1v, mut wv) = (vec![], vec![], vec![]);
    for k in 0..out {
        let src = ((k as f64 + 0.5) * ratio - 0.5).max(0.0);
        let i0 = (src.floor() as i32).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        i0v.push(i0); i1v.push(i1); wv.push((src - i0 as f64) as f32);
    }
    let mut shape = vec![1i32; x.ndim()];
    shape[axis as usize] = out;
    let w = Array::from_slice(&wv, &[out]).reshape(&shape).map_err(e)?.as_dtype(x.dtype()).map_err(e)?;
    let a = x.take_axis(Array::from_slice(&i0v, &[out]), axis).map_err(e)?;
    let b = x.take_axis(Array::from_slice(&i1v, &[out]), axis).map_err(e)?;
    a.add(b.subtract(&a).map_err(e)?.multiply(&w).map_err(e)?).map_err(e)
}

// ------------------------------------------------------------------------------------------------
// Stage recorder: `--dump FILE` collects named intermediates (evaluated lazily with the output).
thread_local! { static DUMP: RefCell<Option<Vec<(String, Array)>>> = const { RefCell::new(None) }; }
pub fn dump_enable() { DUMP.with_borrow_mut(|d| *d = Some(vec![])); }
pub fn dump_on() -> bool { DUMP.with_borrow(|d| d.is_some()) }
pub fn rec(name: &str, a: &Array) {
    DUMP.with_borrow_mut(|d| if let Some(v) = d { v.push((name.to_string(), a.clone())); });
}
pub fn dump_take() -> Vec<(String, Array)> { DUMP.with_borrow_mut(|d| d.take().unwrap_or_default()) }
pub fn dump_save(path: &std::path::Path, items: Vec<(String, Array)>, meta: &std::collections::HashMap<String, String>) -> Result<()> {
    // last write wins for repeated names (e.g. chunked passes), like a Python dict
    let mut last: std::collections::BTreeMap<String, Array> = std::collections::BTreeMap::new();
    for (k, a) in items { last.insert(k, a); }
    let items: Vec<(String, Array)> = last.into_iter().map(|(k, a)| {
        let a = a.as_dtype(Dtype::Float32).and_then(|a| a.contiguous()).unwrap_or(a);
        (k, a)
    }).collect();
    mlx_rs::transforms::eval(items.iter().map(|(_, a)| a)).map_err(e)?;
    Array::save_safetensors(items.iter().map(|(k, a)| (k.as_str(), a)), meta, path).map_err(|x| anyhow!("save {}: {x:?}", path.display()))
}

/// MLX memory counters in bytes: (active, peak, cache).
pub fn mem() -> (usize, usize, usize) {
    (mlx_rs::memory::active_memory().unwrap_or(0), mlx_rs::memory::peak_memory().unwrap_or(0), mlx_rs::memory::cache_memory().unwrap_or(0))
}
pub fn gb(b: usize) -> f64 { b as f64 / 1e9 }
