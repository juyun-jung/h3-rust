//! MiniMax-H3 community latent upscalers on mlx-rs, op-for-op mirrors of
//! minimax_h3_mlx/latent_upscaler.py (3D "LatentResizer3D") and latent_upscaler_2d.py (2D v1
//! "VideoLatentResizer"), incl. the state-dict conversion of load_upscaler (f16 -> f32 -> transposes ->
//! astype(dtype)), and the plain trilinear fallback (`--no-upscaler`).
use crate::nnx::{self, e, rec, resize_axis, sc, sl, GroupNorm, Linear};
use crate::weights::Weights;
use anyhow::{anyhow, bail, Result};
use mlx_rs::{ops, Array, Dtype};
use std::path::{Path, PathBuf};

/// trilinear_resize: x (B, T, H, W, C) -> (B, *size, C), separable linear, align_corners=False.
pub fn trilinear_resize(x: &Array, size: [i32; 3]) -> Result<Array> {
    let mut x = x.clone();
    for (axis, out) in [1, 2, 3].into_iter().zip(size) { x = resize_axis(&x, axis, out)?; }
    Ok(x)
}

/// load_upscaler: a .safetensors file or a directory holding one (prefers names containing fp16).
pub fn resolve_file(p: &Path) -> Result<PathBuf> {
    if p.is_file() { return Ok(p.to_path_buf()); }
    let mut files: Vec<PathBuf> = std::fs::read_dir(p)?.filter_map(|x| x.ok().map(|x| x.path()))
        .filter(|x| x.extension().map(|s| s == "safetensors").unwrap_or(false)).collect();
    files.sort();
    let fp16: Vec<PathBuf> = files.iter().filter(|f| f.file_name().unwrap().to_string_lossy().contains("fp16")).cloned().collect();
    let files = if fp16.is_empty() { files } else { fp16 };
    files.into_iter().next().ok_or_else(|| anyhow!("no .safetensors in {}", p.display()))
}

struct Conv { w: Array, b: Array, pad: i32, nd: usize }
impl Conv {
    fn fwd(&self, x: &Array) -> Result<Array> {
        let p = self.pad;
        let y = if self.nd == 3 { ops::conv3d(x, &self.w, (1, 1, 1), (p, p, p), (1, 1, 1), 1) } else { ops::conv2d(x, &self.w, (1, 1), (p, p), (1, 1), 1) };
        y.map_err(e)?.add(&self.b).map_err(e)
    }
}
struct ResBlock { in_norm: GroupNorm, in_conv: Conv, emb: Linear, out_norm: GroupNorm, out_conv: Conv }
struct Temporal { norm: GroupNorm, dw_w: Array, dw_b: Array, pw: Conv }

/// Convert one checkpoint tensor like convert_state_dict: np.float32 -> layout -> mx -> astype(dtype).
fn cvt(a: &Array, layout: &str, dtype: Dtype) -> Result<Array> {
    let a = a.as_dtype(Dtype::Float32).map_err(e)?;
    let a = match layout {
        "dw" => a.reshape(&[a.shape()[0], a.shape()[2]]).map_err(e)?.transpose().map_err(e)?, // (C,1,k,1,1) -> (k, C)
        "conv3d" => a.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?,
        "pw3to2" => a.squeeze_axes(&[2]).map_err(e)?.transpose_axes(&[0, 2, 3, 1]).map_err(e)?, // (O,I,1,1,1)->(O,1,1,I)
        "conv2d" => a.transpose_axes(&[0, 2, 3, 1]).map_err(e)?,
        _ => a,
    };
    a.contiguous().map_err(e)?.as_dtype(dtype).map_err(e)
}

fn temporal_fwd(t: &Temporal, x: &Array, two_d: bool) -> Result<Array> {
    // x (B, T, H, W, C)
    let s = x.shape().to_vec();
    let (b, tt, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
    let n = if two_d {
        t.norm.forward(&x.reshape(&[b * tt, h, w, c]).map_err(e)?)?.reshape(&[b, tt, h, w, c]).map_err(e)?
    } else { t.norm.forward(x)? };
    let hh = nnx::silu(&n)?;
    let k = t.dw_w.shape()[0];
    let p = k / 2;
    let hp = ops::pad(&hh, &[(0, 0), (p, p), (0, 0), (0, 0), (0, 0)][..], None, None).map_err(e)?;
    let mut acc = t.dw_b.clone();
    for i in 0..k {
        let wi = t.dw_w.take_axis(Array::from_int(i), 0).map_err(e)?;
        acc = acc.add(sl(&hp, 1, i, i + tt)?.multiply(&wi).map_err(e)?).map_err(e)?;
    }
    if two_d {
        let y = t.pw.fwd(&acc.reshape(&[b * tt, h, w, c]).map_err(e)?)?.reshape(&[b, tt, h, w, c]).map_err(e)?;
        x.add(y).map_err(e)
    } else {
        x.add(t.pw.fwd(&acc)?).map_err(e)
    }
}

enum Blk { Res(ResBlock), Temp(Temporal) }

pub struct Upscaler3d { conv_in: Conv, embed_0: Linear, embed_2: Linear, in_blocks: Vec<Blk>, out_blocks: Vec<Blk>, norm_out: GroupNorm, conv_out: Conv, mean: Array, std: Array, pub dtype: Dtype }

pub struct Upscaler2d { conv_in: Conv, embed_0: Linear, embed_2: Linear, in_blocks: Vec<ResBlock>, out_blocks: Vec<ResBlock>, temporal: Vec<Temporal>, norm_out: GroupNorm, conv_out: Conv, mean: Array, std: Array, pub dtype: Dtype, tier_dim: i32, nfreq: i32, temporal_every: usize }

pub enum Upscaler { D3(Upscaler3d), D2(Upscaler2d) }

fn res_block(w: &Weights, p: &str, nd: usize, dtype: Dtype, groups: i32) -> Result<ResBlock> {
    let g = |k: &str, l: &str| -> Result<Array> { cvt(&w.get(&format!("{p}.{k}"))?, l, dtype) };
    let cl = if nd == 3 { "conv3d" } else { "conv2d" };
    Ok(ResBlock {
        in_norm: GroupNorm { weight: g("in_layers.0.weight", "")?, bias: g("in_layers.0.bias", "")?, groups, eps: 1e-5 },
        in_conv: Conv { w: g("in_layers.2.weight", cl)?, b: g("in_layers.2.bias", "")?, pad: 1, nd },
        emb: Linear { weight: g("emb_layers.1.weight", "")?, bias: Some(g("emb_layers.1.bias", "")?) },
        out_norm: GroupNorm { weight: g("out_norm.weight", "")?, bias: g("out_norm.bias", "")?, groups, eps: 1e-5 },
        out_conv: Conv { w: g("out_layers.2.weight", cl)?, b: g("out_layers.2.bias", "")?, pad: 1, nd },
    })
}
fn temporal(w: &Weights, p: &str, nd: usize, dtype: Dtype, groups: i32) -> Result<Temporal> {
    let g = |k: &str, l: &str| -> Result<Array> { cvt(&w.get(&format!("{p}.{k}"))?, l, dtype) };
    Ok(Temporal {
        norm: GroupNorm { weight: g("norm.weight", "")?, bias: g("norm.bias", "")?, groups, eps: 1e-5 },
        dw_w: g("dwconv.weight", "dw")?, dw_b: g("dwconv.bias", "")?,
        pw: Conv { w: g("pwconv.weight", if nd == 3 { "conv3d" } else { "pw3to2" })?, b: g("pwconv.bias", "")?, pad: 0, nd },
    })
}

impl Upscaler {
    pub fn load(path: &Path, latents_mean: &[f32], latents_std: &[f32], dtype: Dtype) -> Result<Self> {
        let file = resolve_file(path)?;
        let mut w = Weights::load_files(&[file])?;
        let n = latents_mean.len() as i32;
        let mean = Array::from_slice(latents_mean, &[n]);
        let std = Array::from_slice(latents_std, &[n]);
        let lin = |w: &Weights, p: &str| -> Result<Linear> {
            Ok(Linear { weight: cvt(&w.get(&format!("{p}.weight"))?, "", dtype)?, bias: Some(cvt(&w.get(&format!("{p}.bias"))?, "", dtype)?) })
        };
        let up = if w.map.keys().any(|k| k.starts_with("resizer.")) {
            // 2D v1: strip "resizer." (temporal_blocks.* are top level)
            let keys: Vec<String> = w.map.keys().cloned().collect();
            for k in keys { if let Some(r) = k.strip_prefix("resizer.") { let a = w.map.remove(&k).unwrap(); w.map.insert(r.to_string(), a); } }
            let ci = w.get("conv_in.weight")?;
            if ci.ndim() != 4 { bail!("2D upscaler: conv_in must be 4-D"); }
            let channels = ci.shape()[0];
            if w.map.keys().any(|k| k.contains(".se.fc.") || k.contains("post_up.") || k.contains("learned_up.") || k.contains("temporal_blocks.0.branches.")) {
                bail!("2D upscaler checkpoint uses modules this port does not implement (2D v1 only)");
            }
            let count = |p: &str| -> usize { w.map.keys().filter_map(|k| k.strip_prefix(p)).filter_map(|r| r.split('.').next()?.parse::<usize>().ok()).max().map(|m| m + 1).unwrap_or(0) };
            let (nin, nout, ntemp) = (count("in_blocks."), count("out_blocks."), count("temporal_blocks.").max(2));
            let emb_in = w.get("embed.linear.0.weight")?.shape()[1];
            let (nfreq, tier_dim) = match emb_in { 96 => (16, 32), 64 => (16, 0), x => bail!("unsupported 2D embed in_dim={x}") };
            let groups = if channels >= 32 { 32 } else { channels };
            let mut ib = vec![]; for i in 0..nin { ib.push(res_block(&w, &format!("in_blocks.{i}"), 2, dtype, groups)?); }
            let mut ob = vec![]; for i in 0..nout { ob.push(res_block(&w, &format!("out_blocks.{i}"), 2, dtype, groups)?); }
            let mut tb = vec![]; for i in 0..ntemp { tb.push(temporal(&w, &format!("temporal_blocks.{i}"), 2, dtype, groups)?); }
            let g = |k: &str, l: &str| -> Result<Array> { cvt(&w.get(k)?, l, dtype) };
            Upscaler::D2(Upscaler2d {
                conv_in: Conv { w: g("conv_in.weight", "conv2d")?, b: g("conv_in.bias", "")?, pad: 1, nd: 2 },
                embed_0: lin(&w, "embed.linear.0")?, embed_2: lin(&w, "embed.linear.2")?,
                in_blocks: ib, out_blocks: ob, temporal: tb,
                norm_out: GroupNorm { weight: g("norm_out.weight", "")?, bias: g("norm_out.bias", "")?, groups, eps: 1e-5 },
                conv_out: Conv { w: g("conv_out.weight", "conv2d")?, b: g("conv_out.bias", "")?, pad: 1, nd: 2 },
                mean, std, dtype, tier_dim, nfreq, temporal_every: 2,
            })
        } else {
            let count = |p: &str| -> usize {
                let mut s = std::collections::BTreeSet::new();
                for k in w.map.keys() { if let Some(r) = k.strip_prefix(p) { if k.contains(".in_layers.") { s.insert(r.split('.').next().unwrap_or("").to_string()); } } }
                s.len()
            };
            let (nin, nout) = (count("in_blocks."), count("out_blocks."));
            // MiniMaxH3LatentUpscaler._blocks: Res(i) then Temporal after every even i, list-indexed like the checkpoint
            let blocks = |pre: &str, cnt: usize| -> Result<Vec<Blk>> {
                let mut out = vec![];
                for i in 0..cnt {
                    let idx = out.len();
                    out.push(Blk::Res(res_block(&w, &format!("{pre}.{idx}"), 3, dtype, 32)?));
                    if i % 2 == 0 { let idx = out.len(); out.push(Blk::Temp(temporal(&w, &format!("{pre}.{idx}"), 3, dtype, 32)?)); }
                }
                Ok(out)
            };
            let g = |k: &str, l: &str| -> Result<Array> { cvt(&w.get(k)?, l, dtype) };
            Upscaler::D3(Upscaler3d {
                conv_in: Conv { w: g("conv_in.weight", "conv3d")?, b: g("conv_in.bias", "")?, pad: 1, nd: 3 },
                embed_0: lin(&w, "embed.0")?, embed_2: lin(&w, "embed.2")?,
                in_blocks: blocks("in_blocks", nin)?, out_blocks: blocks("out_blocks", nout)?,
                norm_out: GroupNorm { weight: g("norm_out.weight", "")?, bias: g("norm_out.bias", "")?, groups: 32, eps: 1e-5 },
                conv_out: Conv { w: g("conv_out.weight", "conv3d")?, b: g("conv_out.bias", "")?, pad: 1, nd: 3 },
                mean, std, dtype,
            })
        };
        Ok(up)
    }

    pub fn label(&self) -> &'static str { match self { Upscaler::D3(_) => "3D latent upscaler", Upscaler::D2(_) => "2D latent upscaler" } }

    /// Normalized H3 latent (B, C, T, H, W) -> the same at size (T, H', W').
    pub fn forward(&self, latent: &Array, size: [i32; 3], tier: i32) -> Result<Array> {
        match self { Upscaler::D3(u) => u.forward(latent, size), Upscaler::D2(u) => u.forward(latent, size, tier) }
    }
}

fn res_fwd(r: &ResBlock, x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    let h = r.in_conv.fwd(&nnx::silu(&r.in_norm.forward(x)?)?)?;
    let one = sc(1.0, scale.dtype())?;
    let h = r.out_norm.forward(&h)?.multiply(one.add(scale).map_err(e)?).map_err(e)?.add(shift).map_err(e)?;
    x.add(r.out_conv.fwd(&nnx::silu(&h)?)?).map_err(e)
}

impl Upscaler3d {
    pub fn forward(&self, latent: &Array, size: [i32; 3]) -> Result<Array> {
        let x = latent.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
        let (h, w) = (x.shape()[2], x.shape()[3]);
        let scale = (size[2] as f64 / w as f64 + size[1] as f64 / h as f64) / 2.0;
        let x = x.subtract(&self.mean).map_err(e)?.divide(&self.std).map_err(e)?;
        let x = x.as_dtype(self.dtype).map_err(e)?;
        // mx.array([[scale - 1.0]], dtype=dtype)
        let s = Array::from_slice(&[(scale - 1.0) as f32], &[1, 1]).as_dtype(self.dtype).map_err(e)?;
        let emb = self.embed_2.forward_mm_add(&nnx::silu(&self.embed_0.forward_mm_add(&s)?)?)?;
        let mut x = self.conv_in.fwd(&x)?;
        x.eval().map_err(e)?;
        rec("up3d.conv_in", &x);
        let run = |mut x: Array, blocks: &[Blk], tag: &str| -> Result<Array> {
            for (i, b) in blocks.iter().enumerate() {
                x = match b {
                    Blk::Res(r) => {
                        let ss = r.emb.forward_mm_add(&nnx::silu(&emb)?)?;
                        let ss = sl(&ss, 0, 0, 1)?.squeeze_axes(&[0]).map_err(e)?;
                        let p = ss.split_equal(2, 0).map_err(e)?;
                        res_fwd(r, &x, &p[0], &p[1])?
                    }
                    Blk::Temp(t) => temporal_fwd(t, &x, false)?,
                };
                x.eval().map_err(e)?;
                rec(&format!("up3d.{tag}{i:02}"), &x);
            }
            Ok(x)
        };
        x = run(x, &self.in_blocks, "in")?;
        let _ = mlx_rs::memory::clear_cache();
        x = trilinear_resize(&x, size)?;
        x.eval().map_err(e)?;
        let _ = mlx_rs::memory::clear_cache();
        rec("up3d.resize", &x);
        x = run(x, &self.out_blocks, "out")?;
        let _ = mlx_rs::memory::clear_cache();
        let x = self.conv_out.fwd(&nnx::silu(&self.norm_out.forward(&x)?)?)?.as_dtype(Dtype::Float32).map_err(e)?;
        let x = x.multiply(&self.std).map_err(e)?.add(&self.mean).map_err(e)?;
        x.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)
    }
}

/// fourier_scale_features (NumPy float32 trig): [sin(sh f), cos(sh f), sin(sw f), cos(sw f), (tier)].
pub fn fourier_scale_features(scale_h: f64, scale_w: f64, tier: i32, nfreq: i32, tier_dim: i32) -> Vec<f32> {
    let freqs: Vec<f32> = (0..nfreq).map(|i| 2.0f32.powi(i)).collect();
    let mut out = vec![];
    let mut push = |s: f32| {
        for f in &freqs { out.push((s * f).sin()); }
        for f in &freqs { out.push((s * f).cos()); }
    };
    push(scale_h as f32);
    push(scale_w as f32);
    if tier_dim > 0 { push(tier as f32 - 1.0f32); }
    out
}

impl Upscaler2d {
    fn overlap(&self) -> i32 {
        let k = self.temporal[0].dw_w.shape()[0];
        let radius = (k / 2).max(1);
        let nt = (0..self.in_blocks.len()).filter(|i| i % self.temporal_every == 0).count() + (0..self.out_blocks.len()).filter(|i| i % self.temporal_every == 0).count();
        radius * (nt.max(1) as i32)
    }
    pub fn forward(&self, latent: &Array, size: [i32; 3], tier: i32) -> Result<Array> {
        self.forward_opts(latent, size, tier, true, 32)
    }
    pub fn forward_opts(&self, latent: &Array, size: [i32; 3], tier: i32, chunking: bool, chunk_frames: i32) -> Result<Array> {
        let x = latent.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
        let t = x.shape()[1];
        let target = (size[1], size[2]);
        let x = x.subtract(&self.mean).map_err(e)?.divide(&self.std).map_err(e)?;
        let y = if chunking && t > chunk_frames && !self.temporal.is_empty() {
            let ov = self.overlap();
            let mut pieces = vec![];
            let mut start = 0;
            while start < t {
                let seg_end = t.min(start + chunk_frames);
                let lo = (start - ov).max(0);
                let hi = t.min(seg_end + ov);
                let seg = self.forward_full(&sl(&x, 1, lo, hi)?, target, tier)?;
                let s0 = start - lo;
                let piece = sl(&seg, 1, s0, s0 + (seg_end - start))?;
                piece.eval().map_err(e)?;
                pieces.push(piece);
                start += chunk_frames;
            }
            ops::concatenate(&pieces, 1).map_err(e)?
        } else { self.forward_full(&x, target, tier)? };
        let y = y.as_dtype(Dtype::Float32).map_err(e)?.multiply(&self.std).map_err(e)?.add(&self.mean).map_err(e)?;
        y.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)
    }
    fn run_blocks(&self, mut out: Array, blocks: &[ResBlock], emb_silu: &Array, b: i32, t: i32, tidx: usize, tag: &str) -> Result<Array> {
        for (i, blk) in blocks.iter().enumerate() {
            // emb_silu is [1, dim]; project once and let [1, 1, 1, c] broadcast across all b*t frames.
            let ss = blk.emb.forward_mm_add(emb_silu)?;
            let c = *ss.shape().last().unwrap() / 2;
            let n = ss.shape()[0];
            let scale = sl(&ss, -1, 0, c)?.reshape(&[n, 1, 1, c]).map_err(e)?;
            let shift = sl(&ss, -1, c, 2 * c)?.reshape(&[n, 1, 1, c]).map_err(e)?;
            out = res_fwd(blk, &out, &scale, &shift)?;
            rec(&format!("up2d.{tag}{i:02}"), &out);
            if i % self.temporal_every == 0 && tidx < self.temporal.len() {
                let s = out.shape().to_vec();
                let vid = out.reshape(&[b, t, s[1], s[2], s[3]]).map_err(e)?;
                let vid = temporal_fwd(&self.temporal[tidx], &vid, true)?;
                out = vid.reshape(&s).map_err(e)?;
                rec(&format!("up2d.{tag}{i:02}t"), &out);
            }
        }
        Ok(out)
    }
    fn forward_full(&self, x: &Array, target: (i32, i32), tier: i32) -> Result<Array> {
        let s = x.shape().to_vec();
        let (b, t, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let (sh, sw) = (target.0 as f64 / h as f64, target.1 as f64 / w as f64);
        let x = x.as_dtype(self.dtype).map_err(e)?;
        let feat = fourier_scale_features(sh, sw, tier, self.nfreq, self.tier_dim);
        let fx = Array::from_slice(&feat, &[1, feat.len() as i32]).as_dtype(self.dtype).map_err(e)?;
        rec("up2d.fourier", &fx);
        let emb = self.embed_2.forward_mm_add(&nnx::silu(&self.embed_0.forward_mm_add(&fx)?)?)?;
        let emb_silu = nnx::silu(&emb)?;
        let flat = x.reshape(&[b * t, h, w, c]).map_err(e)?;
        let out = self.conv_in.fwd(&flat)?;
        rec("up2d.conv_in", &out);
        let out = self.run_blocks(out, &self.in_blocks, &emb_silu, b, t, 0, "in")?;
        let out = resize_axis(&resize_axis(&out, 1, target.0)?, 2, target.1)?;
        rec("up2d.resize", &out);
        let out = self.run_blocks(out, &self.out_blocks, &emb_silu, b, t, 1, "out")?;
        let out = self.conv_out.fwd(&nnx::silu(&self.norm_out.forward(&out)?)?)?;
        out.reshape(&[b, t, target.0, target.1, c]).map_err(e)
    }
}
