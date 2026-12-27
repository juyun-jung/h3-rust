//! Qwen3-VL keyframe vision path for the H3 text encoder (stage P5), op-for-op mirrors of:
//!  * transformers 5.15.1 `Qwen2VLImageProcessorPil` (smart_resize, PIL BICUBIC resize on uint8,
//!    rescale in float64 -> float32, normalize in float32, patchify with temporal broadcast);
//!  * mlx-vlm 0.7.12 `qwen3_vl/vision.py` `VisionModel` (patch_embed Conv3d, bilinear pos_embed
//!    interpolation, 2-D vision RoPE, 27 blocks with per-image fused SDPA padded 72 -> 80,
//!    deepstack mergers, final merger). Weights `vision_tower.*` (bf16) from the text encoder dir.
//! The vision input size is not capped (same as Python: max_pixels from the processor config).
use crate::nnx::{e, rec, LayerNorm, Linear};
use crate::pil_resize::{resize, Filter};
use crate::png::RgbImage;
use crate::weights::Weights;
use anyhow::{bail, Context, Result};
use mlx_rs::{fast, ops, Array, Dtype};
use std::path::Path;

// ------------------------------------------------------------------------------------------------
// image processor
#[derive(Debug, Clone)]
pub struct ProcessorConfig {
    pub min_pixels: i64, pub max_pixels: i64,
    pub patch_size: usize, pub temporal_patch_size: usize, pub merge_size: usize,
    pub image_mean: [f32; 3], pub image_std: [f32; 3], pub rescale_factor: f64,
    pub do_resize: bool, pub do_rescale: bool, pub do_normalize: bool,
}

impl ProcessorConfig {
    /// `<ckpt>/processor/preprocessor_config.json` (Qwen2VLImageProcessorPil.__init__: min_pixels /
    /// max_pixels override size.shortest_edge / longest_edge).
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("preprocessor_config.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?)?;
        let i = |k: &str| v[k].as_i64();
        let mut min_pixels = v["size"]["shortest_edge"].as_i64().unwrap_or(56 * 56);
        let mut max_pixels = v["size"]["longest_edge"].as_i64().unwrap_or(28 * 28 * 1280);
        if let Some(x) = i("min_pixels") { min_pixels = x; }
        if let Some(x) = i("max_pixels") { max_pixels = x; }
        let f3 = |k: &str, d: [f32; 3]| -> [f32; 3] {
            v[k].as_array().filter(|a| a.len() == 3).map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32]).unwrap_or(d)
        };
        // OPENAI_CLIP_MEAN / STD are the class defaults
        let cfg = Self {
            min_pixels, max_pixels,
            patch_size: i("patch_size").unwrap_or(14) as usize,
            temporal_patch_size: i("temporal_patch_size").unwrap_or(2) as usize,
            merge_size: i("merge_size").unwrap_or(2) as usize,
            image_mean: f3("image_mean", [0.48145466, 0.4578275, 0.40821073]),
            image_std: f3("image_std", [0.26862954, 0.26130258, 0.27577711]),
            rescale_factor: v["rescale_factor"].as_f64().unwrap_or(1.0 / 255.0),
            do_resize: v["do_resize"].as_bool().unwrap_or(true),
            do_rescale: v["do_rescale"].as_bool().unwrap_or(true),
            do_normalize: v["do_normalize"].as_bool().unwrap_or(true),
        };
        if let Some(r) = i("resample") { if r != 3 { bail!("processor resample={r}: only BICUBIC (3) is ported"); } }
        Ok(cfg)
    }
}

/// transformers smart_resize (Python round = ties-to-even, math.floor / math.ceil).
pub fn smart_resize(height: i64, width: i64, factor: i64, min_pixels: i64, max_pixels: i64) -> Result<(i64, i64)> {
    if height <= 0 || width <= 0 || factor <= 0 {
        bail!("smart_resize: height ({height}), width ({width}), and factor ({factor}) must be positive");
    }
    let (hf, wf) = (height as f64, width as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 { bail!("absolute aspect ratio must be smaller than 200, got {}", hf.max(wf) / hf.min(wf)); }
    let fac = factor as f64;
    let mut h_bar = factor.max((hf / fac).round_ties_even() as i64 * factor);
    let mut w_bar = factor.max((wf / fac).round_ties_even() as i64 * factor);
    if h_bar * w_bar > max_pixels {
        let beta = ((hf * wf) / max_pixels as f64).sqrt();
        h_bar = factor.max((hf / beta / fac).floor() as i64 * factor);
        w_bar = factor.max((wf / beta / fac).floor() as i64 * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h_bar = (hf * beta / fac).ceil() as i64 * factor;
        w_bar = (wf * beta / fac).ceil() as i64 * factor;
    }
    Ok((h_bar, w_bar))
}

/// `image_processor(images=..., return_tensors="np")` -> (pixel_values (N, C*T*P*P) f32, grid_thw per image).
pub fn preprocess(images: &[RgbImage], cfg: &ProcessorConfig) -> Result<(Vec<f32>, Vec<[i32; 3]>)> {
    let (p, m, tp) = (cfg.patch_size, cfg.merge_size, cfg.temporal_patch_size);
    let mut out = vec![];
    let mut grids = vec![];
    for img in images {
        let factor = (p * m) as i64;
        let px = (img.height as i64) * (img.width as i64);
        let already_aligned = (img.height as i64) % factor == 0
            && (img.width as i64) % factor == 0
            && px <= cfg.max_pixels;
        let resized_buf: RgbImage;
        let img: &RgbImage = if cfg.do_resize && !already_aligned {
            let (rh, rw) = smart_resize(img.height as i64, img.width as i64, factor, cfg.min_pixels, cfg.max_pixels)?;
            if rw as usize == img.width && rh as usize == img.height {
                img
            } else {
                resized_buf = resize(img, rw as usize, rh as usize, Filter::Lanczos);
                &resized_buf
            }
        } else {
            img
        };
        let (h, w) = (img.height, img.width);
        // CHW float32: rescale (float64 multiply, cast to float32), normalize (float32)
        let mut chw = vec![0f32; 3 * h * w];
        for y in 0..h { for x in 0..w { for c in 0..3 {
            let v = img.data[(y * w + x) * 3 + c];
            let mut f = if cfg.do_rescale { (v as f64 * cfg.rescale_factor) as f32 } else { v as f32 };
            if cfg.do_normalize { f = (f - cfg.image_mean[c]) / cfg.image_std[c]; }
            chw[(c * h + y) * w + x] = f;
        } } }
        let (gh, gw) = (h / p, w / p);
        if gh % m != 0 || gw % m != 0 { bail!("resized image {h}x{w} is not a multiple of patch*merge"); }
        // (C, gh/m, m, p, gw/m, m, p) -> (gh/m, gw/m, m, m, C, [T], p, p)
        for bh in 0..gh / m { for bw in 0..gw / m { for mh in 0..m { for mw in 0..m {
            for c in 0..3 { for _t in 0..tp { for ph in 0..p { for pw in 0..p {
                let y = (bh * m + mh) * p + ph; let x = (bw * m + mw) * p + pw;
                out.push(chw[(c * h + y) * w + x]);
            } } } }
        } } } }
        grids.push([1, gh as i32, gw as i32]);
    }
    Ok((out, grids))
}

// ------------------------------------------------------------------------------------------------
// vision tower
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub depth: usize, pub hidden: i32, pub heads: i32, pub patch: i32, pub temporal_patch: i32,
    pub merge: i32, pub out_hidden: i32, pub num_pos: i32, pub in_channels: i32, pub deepstack: Vec<usize>,
}
impl VisionConfig {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let i = |k: &str, d: i64| v[k].as_i64().unwrap_or(d) as i32;
        Self {
            depth: i("depth", 27) as usize, hidden: i("hidden_size", 1152), heads: i("num_heads", 16),
            patch: i("patch_size", 16), temporal_patch: i("temporal_patch_size", 2), merge: i("spatial_merge_size", 2),
            out_hidden: i("out_hidden_size", 5120), num_pos: i("num_position_embeddings", 2304), in_channels: i("in_channels", 3),
            deepstack: v["deepstack_visual_indexes"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()).unwrap_or_default(),
        }
    }
}

struct Block { norm1: LayerNorm, norm2: LayerNorm, qkv: Linear, proj: Linear, fc1: Linear, fc2: Linear }
struct Merger { norm: LayerNorm, fc1: Linear, fc2: Linear, post: bool }
impl Merger {
    fn forward(&self, x: &Array, hs: i32) -> Result<Array> {
        let x = if self.post { self.norm.forward(&x.reshape(&[-1, hs]).map_err(e)?)? } else { self.norm.forward(x)? };
        let x = x.reshape(&[-1, hs]).map_err(e)?;
        self.fc2.forward(&mlx_rs::nn::gelu(self.fc1.forward(&x)?).map_err(e)?)
    }
}

pub struct VisionTower {
    pub cfg: VisionConfig,
    patch_w: Array, patch_b: Array, pos_embed: Array,
    blocks: Vec<Block>, merger: Merger, deepstack: Vec<Merger>,
}

impl VisionTower {
    /// `w` holds `vision_tower.*` already cast to bf16 (text_encoder._load_weights).
    pub fn load(w: &Weights, cfg: VisionConfig) -> Result<Self> {
        let p = "vision_tower";
        let ln = |k: &str| LayerNorm::load(w, &format!("{p}.{k}"), 1e-6);
        let li = |k: &str| Linear::load(w, &format!("{p}.{k}"));
        let mut patch_w = w.get(&format!("{p}.patch_embed.proj.weight"))?;
        // VisionModel.sanitize: torch layout (O, C, T, kH, kW) -> MLX (O, T, kH, kW, C) unless already MLX
        let s = patch_w.shape().to_vec();
        if !(s.len() == 5 && (s[4] == 3 || (s[1] >= s[2] && s[1] >= s[3] && s[2] == s[3]))) {
            patch_w = patch_w.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?;
        }
        let mut blocks = vec![];
        for i in 0..cfg.depth {
            let b = format!("blocks.{i}");
            blocks.push(Block {
                norm1: ln(&format!("{b}.norm1"))?, norm2: ln(&format!("{b}.norm2"))?,
                qkv: li(&format!("{b}.attn.qkv"))?, proj: li(&format!("{b}.attn.proj"))?,
                fc1: li(&format!("{b}.mlp.linear_fc1"))?, fc2: li(&format!("{b}.mlp.linear_fc2"))?,
            });
        }
        let merger = Merger { norm: ln("merger.norm")?, fc1: li("merger.linear_fc1")?, fc2: li("merger.linear_fc2")?, post: false };
        let mut deepstack = vec![];
        for j in 0..cfg.deepstack.len() {
            let d = format!("deepstack_merger_list.{j}");
            deepstack.push(Merger { norm: ln(&format!("{d}.norm"))?, fc1: li(&format!("{d}.linear_fc1"))?, fc2: li(&format!("{d}.linear_fc2"))?, post: true });
        }
        Ok(Self {
            patch_w, patch_b: w.get(&format!("{p}.patch_embed.proj.bias"))?, pos_embed: w.get(&format!("{p}.pos_embed.weight"))?,
            blocks, merger, deepstack, cfg,
        })
    }

    /// fast_pos_embed_interpolate
    fn pos_embed(&self, grids: &[[i32; 3]]) -> Result<Array> {
        let n = (self.cfg.num_pos as f64).sqrt() as i32;
        let (mut idx, mut wts) = (vec![vec![]; 4], vec![vec![]; 4]);
        for g in grids {
            let (h, w) = (g[1], g[2]);
            let lin = |c: i32| ops::linspace::<_, f32>(0.0f64, (n - 1) as f64, ops::LinspaceOptions { count: c, endpoint: true }).map_err(e);
            let (hi, wi) = (lin(h)?, lin(w)?);
            let hf = hi.as_dtype(Dtype::Int32).map_err(e)?;
            let wf = wi.as_dtype(Dtype::Int32).map_err(e)?;
            let nm1 = Array::from_int(n - 1);
            let hc = ops::minimum(hf.add(Array::from_int(1)).map_err(e)?, &nm1).map_err(e)?;
            let wc = ops::minimum(wf.add(Array::from_int(1)).map_err(e)?, &nm1).map_err(e)?;
            let dh = hi.subtract(hf.as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?;
            let dw = wi.subtract(wf.as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?;
            let nn_ = Array::from_int(n);
            let bh = hf.multiply(&nn_).map_err(e)?;
            let bhc = hc.multiply(&nn_).map_err(e)?;
            let col = |a: &Array| a.reshape(&[-1, 1]).map_err(e);
            let row = |a: &Array| a.reshape(&[1, -1]).map_err(e);
            let flat = |a: Array| a.reshape(&[-1]).map_err(e);
            idx[0].push(flat(col(&bh)?.add(row(&wf)?).map_err(e)?)?);
            idx[1].push(flat(col(&bh)?.add(row(&wc)?).map_err(e)?)?);
            idx[2].push(flat(col(&bhc)?.add(row(&wf)?).map_err(e)?)?);
            idx[3].push(flat(col(&bhc)?.add(row(&wc)?).map_err(e)?)?);
            let one = Array::from_int(1);
            let odh = one.subtract(&dh).map_err(e)?; let odw = one.subtract(&dw).map_err(e)?;
            wts[0].push(flat(col(&odh)?.multiply(row(&odw)?).map_err(e)?)?);
            wts[1].push(flat(col(&odh)?.multiply(row(&dw)?).map_err(e)?)?);
            wts[2].push(flat(col(&dh)?.multiply(row(&odw)?).map_err(e)?)?);
            wts[3].push(flat(col(&dh)?.multiply(row(&dw)?).map_err(e)?)?);
        }
        let cat = |v: &Vec<Array>| ops::concatenate(v, 0).map_err(e);
        let idx_t = ops::stack(&[cat(&idx[0])?, cat(&idx[1])?, cat(&idx[2])?, cat(&idx[3])?], 0).map_err(e)?.as_dtype(Dtype::Int32).map_err(e)?;
        let pe = self.pos_embed.take_axis(&idx_t, 0).map_err(e)?; // (4, T, F)
        // weights: f32 -> tolist -> mx.array(dtype=pos_embeds.dtype)
        let wt = ops::stack(&[cat(&wts[0])?, cat(&wts[1])?, cat(&wts[2])?, cat(&wts[3])?], 0).map_err(e)?.as_dtype(pe.dtype()).map_err(e)?;
        let pe = pe.multiply(wt.expand_dims(-1).map_err(e)?).map_err(e)?;
        let p = pe.split_equal(4, 0).map_err(e)?;
        let sq = |a: &Array| a.squeeze_axes(&[0]).map_err(e);
        let sum = sq(&p[0])?.add(sq(&p[1])?).map_err(e)?.add(sq(&p[2])?).map_err(e)?.add(sq(&p[3])?).map_err(e)?;
        let f = sum.shape()[1];
        let m = self.cfg.merge;
        let mut parts = vec![]; let mut off = 0;
        for g in grids {
            let (t, h, w) = (g[0], g[1], g[2]);
            let seg = crate::nnx::sl(&sum, 0, off, off + h * w)?; off += h * w;
            let seg = if t > 1 { ops::tile(&seg, &[t, 1]).map_err(e)? } else { seg };
            let seg = seg.reshape(&[t, h / m, m, w / m, m, f]).map_err(e)?.transpose_axes(&[0, 1, 3, 2, 4, 5]).map_err(e)?.reshape(&[-1, f]).map_err(e)?;
            parts.push(seg);
        }
        ops::concatenate(&parts, 0).map_err(e)
    }

    /// rot_pos_emb -> (N, head_dim/2) f32 angles
    fn rot_pos_emb(&self, grids: &[[i32; 3]]) -> Result<Array> {
        let head_dim = self.cfg.hidden / self.cfg.heads;
        let dim = head_dim / 2;
        let max_hw = grids.iter().map(|g| g[1].max(g[2])).max().unwrap_or(1);
        let ar = Array::arange::<_, f32>(0, dim, 2).map_err(e)?.divide(Array::from_f32(dim as f32)).map_err(e)?;
        let inv = Array::from_f32(1.0).divide(ops::power(Array::from_f32(10000.0), &ar).map_err(e)?).map_err(e)?;
        let seq = Array::arange::<_, f32>(None, max_hw, None).map_err(e)?;
        let table = ops::outer(&seq, &inv).map_err(e)?;
        let m = self.cfg.merge;
        let (mut rows, mut cols) = (vec![], vec![]);
        for g in grids {
            let (t, h, w) = (g[0], g[1], g[2]);
            for _ in 0..t.max(1) {
                for br in 0..h / m { for bc in 0..w / m { for ir in 0..m { for ic in 0..m {
                    rows.push(br * m + ir); cols.push(bc * m + ic);
                } } } }
            }
        }
        let n = rows.len() as i32;
        let he = table.take_axis(Array::from_slice(&rows, &[n]), 0).map_err(e)?;
        let we = table.take_axis(Array::from_slice(&cols, &[n]), 0).map_err(e)?;
        ops::concatenate(&[he, we], -1).map_err(e)
    }

    /// VisionModel.__call__: pixel_values (N, C*T*P*P) -> (merged (N/4, out_hidden), deepstack features).
    pub fn forward(&self, pixel_values: &Array, grids: &[[i32; 3]]) -> Result<(Array, Vec<Array>)> {
        let c = &self.cfg;
        let x = pixel_values.reshape(&[-1, c.in_channels, c.temporal_patch, c.patch, c.patch]).map_err(e)?
            .transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?;
        let x = ops::conv3d(&x, &self.patch_w, (c.temporal_patch, c.patch, c.patch), (0, 0, 0), (1, 1, 1), 1).map_err(e)?
            .add(&self.patch_b).map_err(e)?.reshape(&[-1, c.hidden]).map_err(e)?;
        rec("vis.patch", &x);
        let pos = self.pos_embed(grids)?;
        rec("vis.pos", &pos);
        let mut x = x.add(&pos).map_err(e)?;
        let rot = self.rot_pos_emb(grids)?;
        rec("vis.rot", &rot);
        let n = x.shape()[0];
        // apply_rotary_pos_emb_vision: cos/sin (1, N, 1, head_dim) float32
        let cos = ops::tile(&rot.cos().map_err(e)?.expand_dims(1).map_err(e)?, &[1, 1, 2]).map_err(e)?.expand_dims(0).map_err(e)?;
        let sin = ops::tile(&rot.sin().map_err(e)?.expand_dims(1).map_err(e)?, &[1, 1, 2]).map_err(e)?.expand_dims(0).map_err(e)?;
        let mut cu = vec![]; let mut acc = 0;
        for g in grids { for _ in 0..g[0] { acc += g[1] * g[2]; cu.push(acc); } }
        let splits: Vec<i32> = cu[..cu.len().saturating_sub(1)].to_vec();
        let hd = c.hidden / c.heads;
        let scale = (hd as f64).powf(-0.5) as f32;
        let target = [64, 80, 128].into_iter().find(|&t| hd <= t).unwrap_or(hd);
        let mut deep = vec![];
        for (li, b) in self.blocks.iter().enumerate() {
            // attention
            let h = b.norm1.forward(&x)?;
            let qkv = b.qkv.forward(&h)?.reshape(&[n, 3, c.heads, -1]).map_err(e)?.transpose_axes(&[1, 0, 2, 3]).map_err(e)?;
            let p = qkv.split_equal(3, 0).map_err(e)?;
            let rope = |t: &Array| -> Result<Array> {
                let dt = t.dtype();
                let halves = t.split_equal(2, -1).map_err(e)?;
                let rh = ops::concatenate(&[halves[1].negative().map_err(e)?, halves[0].clone()], -1).map_err(e)?;
                t.multiply(&cos).map_err(e)?.add(rh.multiply(&sin).map_err(e)?).map_err(e)?.as_dtype(dt).map_err(e)
            };
            let perm = [0, 2, 1, 3];
            let q = rope(&p[0])?.transpose_axes(&perm).map_err(e)?;
            let k = rope(&p[1])?.transpose_axes(&perm).map_err(e)?;
            let v = p[2].transpose_axes(&perm).map_err(e)?;
            let (qs, ks, vs) = if splits.is_empty() { (vec![q], vec![k], vec![v]) } else {
                (q.split_at_indices(&splits, 2).map_err(e)?, k.split_at_indices(&splits, 2).map_err(e)?, v.split_at_indices(&splits, 2).map_err(e)?)
            };
            let mut outs = vec![];
            for ((q, k), v) in qs.iter().zip(&ks).zip(&vs) {
                let o = if target != hd {
                    let w: [(i32, i32); 4] = [(0, 0), (0, 0), (0, 0), (0, target - hd)];
                    let pq = ops::pad(q, &w, None, None).map_err(e)?;
                    let pk = ops::pad(k, &w, None, None).map_err(e)?;
                    let pv = ops::pad(v, &w, None, None).map_err(e)?;
                    let o = fast::scaled_dot_product_attention(&pq, &pk, &pv, scale, None, None).map_err(e)?;
                    crate::nnx::sl(&o, 3, 0, hd)?
                } else { fast::scaled_dot_product_attention(q, k, v, scale, None, None).map_err(e)? };
                outs.push(o);
            }
            let o = ops::concatenate(&outs, 2).map_err(e)?.transpose_axes(&perm).map_err(e)?.reshape(&[n, -1]).map_err(e)?;
            x = x.add(b.proj.forward(&o)?).map_err(e)?;
            // mlp
            let h = b.norm2.forward(&x)?;
            let h = b.fc2.forward(&mlx_rs::nn::gelu_approximate(b.fc1.forward(&h)?).map_err(e)?)?;
            x = x.add(h).map_err(e)?;
            if let Some(j) = c.deepstack.iter().position(|&d| d == li) {
                let d = self.deepstack[j].forward(&x, c.hidden * c.merge * c.merge)?;
                rec(&format!("vis.deep{j}"), &d);
                deep.push(d);
            }
            if (li + 1) % 6 == 0 && li + 1 < self.blocks.len() {
                x.eval().map_err(e)?;
            }
            if crate::nnx::dump_on() { rec(&format!("vis.block{li}"), &x); }
        }
        let merged = self.merger.forward(&x, c.hidden * c.merge * c.merge)?;
        rec("vis.merged", &merged);
        Ok((merged, deep))
    }
}
