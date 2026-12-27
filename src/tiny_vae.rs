//! Tiny video decoder (TAEHV `taeh3`) for per-step previews: op-for-op port of
//! minimax_h3_mlx/tiny_vae.py (decoder half of madebyollin/taehv in H3 mode; 24 latent channels,
//! pixel-shuffle 2, temporal upscale (False, True, True), five-token chunking with prefix trim).
//! Input is the normalized diffusion latent (1, 24, F, h, w); decode streams one latent frame at a
//! time with carried MemBlock state, exactly like `decode_frames(chunk=1)`.
use crate::nnx::{e, sc};
use crate::weights::Weights;
use anyhow::{bail, Result};
use mlx_rs::{ops, Array, Dtype};
use std::collections::HashMap;
use std::path::Path;

pub const LATENT_CHANNELS: i32 = 24;
pub const PATCH_SIZE: i32 = 2;
const TIME_UPSCALE: [bool; 3] = [false, true, true];
const H3_CHUNK_TOKENS: usize = 5;
const H3_TAIL_TOKENS: usize = 3;

struct Conv { w: Array, b: Option<Array>, pad: i32 }
impl Conv {
    fn fwd(&self, x: &Array) -> Result<Array> {
        let y = ops::conv2d(x, &self.w, (1, 1), (self.pad, self.pad), (1, 1), 1).map_err(e)?;
        match &self.b { Some(b) => y.add(b).map_err(e), None => Ok(y) }
    }
}

fn relu(x: &Array) -> Result<Array> { ops::maximum(x, sc(0.0, x.dtype())?).map_err(e) }

enum Layer {
    Clamp,
    Conv(Conv),
    Relu,
    Mem { c0: Conv, c2: Conv, c4: Conv },
    Up(i32),
    TGrow { conv: Conv, stride: i32 },
}

pub struct TinyH3Decoder {
    layers: Vec<Layer>,
    t_upscale: usize,
    s_upscale: i32,
    frames_to_trim: usize,
    pub dtype: Dtype,
}

impl TinyH3Decoder {
    /// load_tiny_vae(path, dtype=float16, half_res): decoder.* keys, conv weights (O,I,kh,kw) ->
    /// (O,kh,kw,I), TGrow weights trimmed to their last n rows, strict key check.
    pub fn load(path: &Path, half_res: bool) -> Result<Self> {
        let dtype = Dtype::Float16;
        let w = Weights::load_files(&[path.to_path_buf()])?;
        let mut sd: HashMap<String, Array> = HashMap::new();
        for (k, v) in &w.map {
            if !k.starts_with("decoder.") { continue; }
            let v = if v.ndim() == 4 { v.transpose_axes(&[0, 2, 3, 1]).map_err(e)? } else { v.clone() };
            sd.insert(k.clone(), v.as_dtype(dtype).map_err(e)?);
        }
        let space = [true, true, !half_res];
        let n_f = [256, 128, 64, 64];
        let s: Vec<i32> = space.iter().map(|&u| if u { 2 } else { 1 }).collect();
        let t: Vec<i32> = TIME_UPSCALE.iter().map(|&u| if u { 2 } else { 1 }).collect();
        let mut used: Vec<String> = vec![];
        let mut take = |k: String| -> Result<Array> {
            let a = sd.get(&k).cloned().ok_or_else(|| anyhow::anyhow!("tiny VAE: missing `{k}`"))?;
            used.push(k); Ok(a)
        };
        let mut layers = vec![];
        let conv = |take: &mut dyn FnMut(String) -> Result<Array>, i: usize, sub: &str, bias: bool, pad: i32| -> Result<Conv> {
            Ok(Conv { w: take(format!("decoder.{i}{sub}.weight"))?, b: if bias { Some(take(format!("decoder.{i}{sub}.bias"))?) } else { None }, pad })
        };
        // index layout of TinyH3Decoder.decoder
        let mut i = 0usize;
        let push = |l: Layer, layers: &mut Vec<Layer>| { layers.push(l); };
        push(Layer::Clamp, &mut layers); i += 1;
        push(Layer::Conv(conv(&mut take, i, "", true, 1)?), &mut layers); i += 1;
        push(Layer::Relu, &mut layers); i += 1;
        for stage in 0..3 {
            for _ in 0..3 {
                let m = Layer::Mem { c0: conv(&mut take, i, ".conv.0", true, 1)?, c2: conv(&mut take, i, ".conv.2", true, 1)?, c4: conv(&mut take, i, ".conv.4", true, 1)? };
                push(m, &mut layers); i += 1;
            }
            push(Layer::Up(s[stage]), &mut layers); i += 1;
            let n = n_f[stage] * t[stage];
            let mut tw = take(format!("decoder.{i}.conv.weight"))?;
            if tw.shape()[0] > n { tw = tw.index_rows_last(n)?; }
            push(Layer::TGrow { conv: Conv { w: tw, b: None, pad: 0 }, stride: t[stage] }, &mut layers); i += 1;
            push(Layer::Conv(conv(&mut take, i, "", false, 1)?), &mut layers); i += 1;
        }
        push(Layer::Relu, &mut layers); i += 1;
        push(Layer::Conv(conv(&mut take, i, "", true, 1)?), &mut layers);
        let mut extra: Vec<&String> = sd.keys().filter(|k| !used.contains(k)).collect();
        extra.sort();
        if !extra.is_empty() { bail!("tiny VAE: unexpected decoder keys (strict load): {extra:?}"); }
        let t_upscale = 1usize << t.iter().filter(|&&x| x == 2).count();
        let s_upscale = if half_res { 4 } else { 8 };
        let me = Self { layers, t_upscale, s_upscale, frames_to_trim: t_upscale - 1, dtype };
        // mx.eval(model.parameters())
        let mut ps: Vec<&Array> = vec![];
        for l in &me.layers {
            match l {
                Layer::Conv(c) | Layer::TGrow { conv: c, .. } => { ps.push(&c.w); if let Some(b) = &c.b { ps.push(b); } }
                Layer::Mem { c0, c2, c4 } => for c in [c0, c2, c4] { ps.push(&c.w); if let Some(b) = &c.b { ps.push(b); } },
                _ => {}
            }
        }
        mlx_rs::transforms::eval(ps).map_err(e)?;
        Ok(me)
    }

    /// `_run`: x (T, h, w, 24) consecutive latent frames; state = per-MemBlock last input frame.
    fn run(&self, x: &Array, state: &mut HashMap<usize, Array>) -> Result<Array> {
        let mut x = x.clone();
        for (i, l) in self.layers.iter().enumerate() {
            x = match l {
                Layer::Clamp => {
                    let dt = x.dtype();
                    ops::tanh(x.divide(sc(3.0, dt)?).map_err(e)?).map_err(e)?.multiply(sc(3.0, dt)?).map_err(e)?
                }
                Layer::Conv(c) => c.fwd(&x)?,
                Layer::Relu => relu(&x)?,
                Layer::Up(s) => {
                    if *s == 1 { x } else {
                        let y = Array::repeat_axis::<f32>(&x, *s, 1).map_err(e)?;
                        Array::repeat_axis::<f32>(&y, *s, 2).map_err(e)?
                    }
                }
                Layer::TGrow { conv, stride } => {
                    let sh = x.shape().to_vec();
                    let (nt, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
                    conv.fwd(&x)?.reshape(&[nt, h, w, *stride, c]).map_err(e)?
                        .transpose_axes(&[0, 3, 1, 2, 4]).map_err(e)?
                        .reshape(&[nt * stride, h, w, c]).map_err(e)?
                }
                Layer::Mem { c0, c2, c4 } => {
                    let t = x.shape()[0];
                    let prev = match state.get(&i) { Some(p) => p.clone(), None => ops::zeros_like(&crate::nnx::sl(&x, 0, 0, 1)?).map_err(e)? };
                    let past = ops::concatenate(&[prev, crate::nnx::sl(&x, 0, 0, t - 1)?], 0).map_err(e)?;
                    state.insert(i, crate::nnx::sl(&x, 0, t - 1, t)?);
                    let h = ops::concatenate(&[x.clone(), past], -1).map_err(e)?;
                    let h = c0.fwd(&h)?; let h = relu(&h)?;
                    let h = c2.fwd(&h)?; let h = relu(&h)?;
                    let h = c4.fwd(&h)?;
                    relu(&h.add(&x).map_err(e)?)?
                }
            };
        }
        // _pixel_shuffle(x, 2) then clip(0, 1)
        let sh = x.shape().to_vec();
        let (b, h, w, cpp) = (sh[0], sh[1], sh[2], sh[3]);
        let p = PATCH_SIZE;
        let c = cpp / (p * p);
        let y = x.reshape(&[b, h, w, c, p, p]).map_err(e)?.transpose_axes(&[0, 1, 4, 2, 5, 3]).map_err(e)?
            .reshape(&[b, h * p, w * p, c]).map_err(e)?;
        let dt = y.dtype();
        ops::clip(&y, (sc(0.0, dt)?, sc(1.0, dt)?)).map_err(e)
    }

    /// `_kept_indices`: pre-trim frame indices the H3 reference keeps (index >= raw = zero pad).
    fn kept_indices(&self, num_latent_frames: usize) -> (Vec<usize>, usize) {
        let raw = num_latent_frames * self.t_upscale;
        let chunk = H3_CHUNK_TOKENS * self.t_upscale;
        let padded = raw + (chunk - raw % chunk) % chunk;
        let kept: Vec<usize> = (0..padded).filter(|j| j % chunk >= self.frames_to_trim).collect();
        let n = kept.len().saturating_sub(H3_TAIL_TOKENS * self.t_upscale);
        (kept[..n].to_vec(), raw)
    }

    pub fn num_frames(&self, num_latent_frames: usize) -> usize { self.kept_indices(num_latent_frames).0.len() }

    /// `decode_frames(latent, frames, chunk=1)`: latent (1, 24, F, h, w) -> Vec of (H, W, 3) u8 frames
    /// for the requested output-frame indices (None = all), plus (H, W).
    pub fn decode_frames(&self, latent: &Array, frames: Option<&[usize]>) -> Result<(Vec<Vec<u8>>, i32, i32)> {
        use mlx_rs::ops::indexing::IndexOp;
        let lat = latent.index(0).transpose_axes(&[1, 2, 3, 0]).map_err(e)?; // (F, h, w, C)
        let lsh = lat.shape().to_vec();
        let f = lsh[0] as usize;
        let (kept, _raw) = self.kept_indices(f);
        let want: Vec<usize> = match frames { Some(v) => v.to_vec(), None => (0..kept.len()).collect() };
        let mut need: HashMap<usize, usize> = HashMap::with_capacity(want.len());
        for &k in &want {
            let raw_idx = *kept.get(k).ok_or_else(|| anyhow::anyhow!("tiny VAE: frame index {k} out of range (len {})", kept.len()))?;
            need.insert(raw_idx, k);
        }
        let last_needed: i64 = need.keys().max().map(|&x| x as i64).unwrap_or(-1);
        let total_steps = if last_needed < 0 { 0 } else { (last_needed as usize / self.t_upscale) + 1 };
        let mut out: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut state: HashMap<usize, Array> = HashMap::new();
        let mut hw = (0i32, 0i32);
        let zero_lat = if total_steps > f {
            Some(ops::zeros_dtype(&[1, lsh[1], lsh[2], lsh[3]], self.dtype).map_err(e)?)
        } else { None };
        for start in 0..total_steps {
            let first_raw = start * self.t_upscale;
            if first_raw as i64 > last_needed { break; }
            let x = if start < f {
                crate::nnx::sl(&lat, 0, start as i32, start as i32 + 1)?.as_dtype(self.dtype).map_err(e)?
            } else {
                zero_lat.as_ref().unwrap().clone()
            };
            let y = self.run(&x, &mut state)?;
            let want_this = (0..self.t_upscale).any(|j| need.contains_key(&(first_raw + j)));
            let y_eval = if want_this { y.as_dtype(Dtype::Float32).map_err(e)? } else { y };
            let mut ev: Vec<&Array> = vec![&y_eval];
            ev.extend(state.values());
            mlx_rs::transforms::eval(ev).map_err(e)?;
            let sh = y_eval.shape().to_vec();
            hw = (sh[1], sh[2]);
            if want_this {
                let per = (sh[1] * sh[2] * sh[3]) as usize;
                let v: &[f32] = y_eval.as_slice::<f32>();
                for j in 0..sh[0] as usize {
                    if let Some(&k) = need.get(&(first_raw + j)) {
                        // (np.array(y[j].astype(float32)) * 255 + 0.5).astype(uint8)
                        out.insert(k, v[j * per..(j + 1) * per].iter().map(|&p| { let q = p * 255.0f32; (q + 0.5f32) as u8 }).collect());
                    }
                }
            }
        }
        let (h, w) = (lsh[1] * self.s_upscale * PATCH_SIZE, lsh[2] * self.s_upscale * PATCH_SIZE);
        let (oh, ow) = if hw.0 > 0 { hw } else { (h, w) };
        let mut res = Vec::with_capacity(want.len());
        for k in &want {
            match out.get(k) { Some(f) => res.push(f.clone()), None => res.push(vec![0u8; (oh * ow * 3) as usize]) }
        }
        Ok((res, oh, ow))
    }
}

trait LastRows { fn index_rows_last(&self, n: i32) -> Result<Array>; }
impl LastRows for Array {
    fn index_rows_last(&self, n: i32) -> Result<Array> { let r = self.shape()[0]; crate::nnx::sl(self, 0, r - n, r) }
}
