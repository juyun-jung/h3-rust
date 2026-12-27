//! Array comparison used by the parity tools.
use anyhow::{anyhow, Result};
use mlx_rs::{Array, Dtype};

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

pub fn to_f32(a: &Array) -> Result<Vec<f32>> {
    let a = a.as_dtype(Dtype::Float32).map_err(e)?.contiguous().map_err(e)?;
    a.eval().map_err(e)?;
    Ok(a.as_slice::<f32>().to_vec())
}

pub struct Cmp { pub max_abs: f64, pub max_rel: f64, pub exact: f64 }

/// Prints one line; returns max_abs / max|ref| and the bit-exact fraction.
pub fn compare(name: &str, got: &Array, want: &Array) -> Result<Cmp> {
    if got.shape() != want.shape() { return Err(anyhow!("{name}: shape {:?} vs {:?}", got.shape(), want.shape())); }
    let (g, w) = (to_f32(got)?, to_f32(want)?);
    let (mut max_abs, mut max_ref, mut eq) = (0f64, 0f64, 0usize);
    for (a, b) in g.iter().zip(&w) {
        let d = (*a as f64 - *b as f64).abs();
        if d > max_abs || d.is_nan() { max_abs = if d.is_nan() { f64::INFINITY } else { d }; }
        if (*b as f64).abs() > max_ref { max_ref = (*b as f64).abs(); }
        if a.to_bits() == b.to_bits() { eq += 1; }
    }
    let rel = max_abs / max_ref.max(1e-30);
    let exact = if g.is_empty() { 1.0 } else { eq as f64 / g.len() as f64 };
    println!("{name:<28} dtype={:<9} shape={:?} max_abs={max_abs:.3e} max_rel={rel:.3e} bit-exact={:.2}%",
        format!("{:?}", got.dtype()), got.shape(), 100.0 * exact);
    Ok(Cmp { max_abs, max_rel: rel, exact })
}
