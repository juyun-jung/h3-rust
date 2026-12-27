//! Forward diagnostics (mac_diag_forward.sh): per-stage bit fingerprints of the hidden state, the
//! same definition as python/diag_forward.py, plus max_abs against Python's saved stage slices.
use crate::compare::to_f32;
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::Array;
use std::cell::RefCell;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Stage { pub name: String, pub fp: String, pub absmax: f64, pub shape: Vec<i32>, pub dtype: String, pub slice_max_abs: Option<f64> }

pub struct Diag {
    pub stages: Vec<Stage>,
    pub reference: Option<Weights>,
    pub block_stages: Option<usize>,
    pub stop_after: Option<usize>,
    pub stopped: bool,
    pub saved: Vec<(String, Array)>,
}

thread_local! { static DIAG: RefCell<Option<Diag>> = const { RefCell::new(None) }; }

pub fn enable(reference: Option<Weights>, block_stages: Option<usize>, stop_after: Option<usize>) {
    DIAG.with_borrow_mut(|d| *d = Some(Diag { stages: vec![], reference, block_stages, stop_after, stopped: false, saved: vec![] }));
}
pub fn enabled() -> bool { DIAG.with_borrow(|d| d.is_some()) }
pub fn take() -> Option<Diag> { DIAG.with_borrow_mut(|d| d.take()) }
pub fn block_stages() -> Option<usize> { DIAG.with_borrow(|d| d.as_ref().and_then(|d| d.block_stages)) }
/// true after block `i` when the run should stop there (sets the stopped flag).
pub fn stop_after(i: usize) -> bool {
    DIAG.with_borrow_mut(|d| match d { Some(d) if d.stop_after == Some(i) => { d.stopped = true; true } _ => false })
}
pub fn stopped() -> bool { DIAG.with_borrow(|d| d.as_ref().map(|d| d.stopped).unwrap_or(false)) }

/// Bit fingerprint over the float32 view: sum_i bits_i * (i*2654435761 + 1) mod 2^64.
pub fn fingerprint(v: &[f32]) -> u64 {
    let mut h: u64 = 0;
    for (i, x) in v.iter().enumerate() {
        h = h.wrapping_add((x.to_bits() as u64).wrapping_mul((i as u64).wrapping_mul(2654435761).wrapping_add(1)));
    }
    h
}

/// First 256 rows along the sequence axis (axis 1 for rank-3, axis 0 for long rank-2).
pub fn head_slice(a: &Array) -> Array {
    use mlx_rs::ops::indexing::IndexOp;
    let s = a.shape();
    if s.len() == 3 && s[1] > 256 { a.index((.., ..256)) } else if s.len() == 2 && s[0] > 256 { a.index(..256) } else { a.clone() }
}

fn max_propagating_nan(acc: f64, val: f64) -> f64 {
    if acc.is_nan() || val.is_nan() { f64::NAN } else if val > acc { val } else { acc }
}

pub fn record(name: &str, a: &Array) -> Result<()> {
    if !enabled() { return Ok(()); }
    let v = to_f32(a)?;
    let fp = fingerprint(&v);
    let absmax = v.iter().fold(0f64, |m, x| max_propagating_nan(m, (*x as f64).abs()));
    let sl = head_slice(a);
    DIAG.with_borrow_mut(|d| -> Result<()> {
        let d = d.as_mut().unwrap();
        let mut slice_max_abs = None;
        if let Some(r) = &d.reference {
            if let Some(want) = r.opt(name) {
                let g_len = sl.size();
                let w = to_f32(&want)?;
                if g_len == w.len() {
                    let g: &[f32] = if g_len == v.len() { &v } else {
                        // Fallback when head_slice is a strict subslice of a
                        &[]
                    };
                    let owned;
                    let g = if g.len() == g_len { g } else { owned = to_f32(&sl)?; &owned };
                    slice_max_abs = Some(g.iter().zip(&w).fold(0f64, |m, (x, y)| max_propagating_nan(m, (*x as f64 - *y as f64).abs())));
                }
            }
        }
        d.stages.push(Stage { name: name.to_string(), fp: format!("{fp:016x}"), absmax, shape: a.shape().to_vec(),
            dtype: format!("{:?}", a.dtype()), slice_max_abs });
        d.saved.push((name.to_string(), sl));
        Ok(())
    })
}
