//! MiniMax-H3 video VAE **decoder** on mlx-rs: op-for-op mirror of minimax_h3_mlx/video_vae.py
//! (`post_quant_conv` + 36-layer ViT decoder, spatial tiling with linear blends, temporal chunking with
//! token_drop overlap cross-fade) and pipeline._decode_video_latent (denormalize, ImageNet un-norm, u8).
//! Weights: `<ckpt>/video_vae/source/model.safetensors` (decoder + post_quant_conv only, F32).
use crate::nnx::{self, e, rec, sc, sl, LayerNorm, Linear};
use crate::weights::Weights;
use anyhow::{bail, Context, Result};
use mlx_rs::{fast, ops, Array, Dtype};
use std::path::Path;

pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone)]
pub struct VideoVaeConfig {
    pub out_channels: i32,
    pub latent_channels: i32,
    pub spatial_ratio: i32,
    pub temporal_ratio: i32,
    pub num_layers: usize,
    pub heads: i32,
    pub head_dim: i32,
    pub num_register_tokens: i32,
    pub ffn_mult: i32,
    pub rope_theta: f32,
    pub rope_dim_ratio: f64,
    pub norm_eps: f32,
    pub clip_length: i32,
    pub token_drop: i32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl VideoVaeConfig {
    /// load.py video_vae_config (wrapper config.json + source/config.json).
    pub fn load(dir: &Path) -> Result<Self> {
        let rd = |p: &Path| -> Result<serde_json::Value> {
            Ok(serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?)?)
        };
        let w = rd(&dir.join("config.json"))?;
        let s = rd(&dir.join("source").join("config.json"))?;
        let prod = |k: &str| s[k].as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(1) as i32).product()).unwrap_or(1);
        let v = &s["vit_decoder_kwargs"];
        let floats = |k: &str| w[k].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
        Ok(Self {
            out_channels: s["out_ch"].as_i64().unwrap_or(3) as i32,
            latent_channels: s["z_channels"].as_i64().unwrap_or(24) as i32,
            spatial_ratio: prod("space_down"),
            temporal_ratio: prod("time_down"),
            num_layers: v["num_layers"].as_u64().unwrap_or(36) as usize,
            heads: v["heads"].as_i64().unwrap_or(32) as i32,
            head_dim: v["dim_head"].as_i64().unwrap_or(64) as i32,
            num_register_tokens: 4,
            ffn_mult: 4,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(100.0) as f32,
            rope_dim_ratio: v["rope_dim_ratio"].as_f64().unwrap_or(0.75),
            norm_eps: 1e-5,
            clip_length: w["vae_clip_length"].as_i64().unwrap_or(17) as i32,
            token_drop: w["vae_token_drop"].as_i64().unwrap_or(3) as i32,
            latents_mean: floats("latents_mean"),
            latents_std: floats("latents_std"),
        })
    }
    pub fn dim(&self) -> i32 { self.heads * self.head_dim }
}

// ------------------------------------------------------------------------------------------------
struct ViTBlock { norm1: Array, norm2: Array, qkv: Linear, out: Linear, w1: Linear, w2: Linear, scale1: Array, scale2: Array }

pub struct ViTDecoder {
    cfg: VideoVaeConfig,
    x_embedder: Linear,
    register_tokens: Array,
    blocks: Vec<ViTBlock>,
    norm_out: LayerNorm,
    proj_out: Linear,
    inv_freq: Array,
}

fn rms_norm_f32(x: &Array, eps: f32) -> Result<Array> {
    // ViTAttention._rms_norm_f32: x32 * rsqrt(mean(x32*x32, -1, keepdims) + eps), cast back.
    let x32 = x.as_dtype(Dtype::Float32).map_err(e)?;
    let ms = x32.multiply(&x32).map_err(e)?.mean_axes(&[-1], true).map_err(e)?;
    let n = x32.multiply(ms.add(sc(eps, Dtype::Float32)?).map_err(e)?.rsqrt().map_err(e)?).map_err(e)?;
    n.as_dtype(x.dtype()).map_err(e)
}

fn apply_vit_rotary(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let rd = *cos.shape().last().unwrap();
    let hd = *x.shape().last().unwrap();
    let x_rot = sl(x, -1, 0, rd)?;
    let half = rd / 2;
    let (first, second) = (sl(&x_rot, -1, 0, half)?, sl(&x_rot, -1, half, rd)?);
    let rotated = ops::concatenate(&[second.negative().map_err(e)?, first], -1).map_err(e)?;
    let dt = x.dtype();
    let c = if cos.dtype() == dt { cos.clone() } else { cos.as_dtype(dt).map_err(e)? };
    let s = if sin.dtype() == dt { sin.clone() } else { sin.as_dtype(dt).map_err(e)? };
    let out = x_rot.multiply(&c).map_err(e)?.add(rotated.multiply(&s).map_err(e)?).map_err(e)?;
    if hd == rd { return Ok(out); }
    ops::concatenate(&[out, sl(x, -1, rd, hd)?], -1).map_err(e)
}

impl ViTDecoder {
    pub fn load(w: &Weights, cfg: &VideoVaeConfig) -> Result<Self> {
        let p = "decoder";
        let mut blocks = vec![];
        for i in 0..cfg.num_layers {
            let b = format!("{p}.transformer_blocks.{i}");
            blocks.push(ViTBlock {
                norm1: w.get(&format!("{b}.norm1.weight"))?,
                norm2: w.get(&format!("{b}.norm2.weight"))?,
                qkv: Linear::load(w, &format!("{b}.attn.to_qkv"))?,
                out: Linear::load(w, &format!("{b}.attn.to_out"))?,
                w1: Linear::load(w, &format!("{b}.ff.w1"))?,
                w2: Linear::load(w, &format!("{b}.ff.w2"))?,
                scale1: w.get(&format!("{b}.scale1"))?,
                scale2: w.get(&format!("{b}.scale2"))?,
            });
        }
        // ViTRotaryPosEmbed(int(head_dim * ratio), theta): exponents [i*step], inv = 1/(theta**exp)
        let rdim = (cfg.head_dim as f64 * cfg.rope_dim_ratio) as i32;
        if rdim % 6 != 0 { bail!("rope dim {rdim} not divisible by 6"); }
        let step = 6.0f64 / rdim as f64;
        let n = rdim / 6;
        let exps: Vec<f32> = (0..n).map(|i| (i as f64 * step) as f32).collect();
        let exps = Array::from_slice(&exps, &[n]);
        let inv_freq = Array::from_f32(1.0).divide(ops::power(Array::from_f32(cfg.rope_theta), &exps).map_err(e)?).map_err(e)?;
        Ok(Self {
            cfg: cfg.clone(),
            x_embedder: Linear::load(w, &format!("{p}.x_embedder"))?,
            register_tokens: w.get(&format!("{p}.register_tokens"))?,
            blocks,
            norm_out: LayerNorm::load(w, &format!("{p}.norm_out"), cfg.norm_eps)?,
            proj_out: Linear::load(w, &format!("{p}.proj_out"))?,
            inv_freq,
        })
    }

    fn rope(&self, position_ids: &Array) -> Result<(Array, Array)> {
        let (b, n) = (position_ids.shape()[0], position_ids.shape()[1]);
        let angles = sc((2.0 * std::f64::consts::PI) as f32, Dtype::Float32)?
            .multiply(position_ids.expand_dims(-1).map_err(e)?).map_err(e)?
            .multiply(self.inv_freq.reshape(&[1, 1, 1, -1]).map_err(e)?).map_err(e)?;
        let angles = angles.reshape(&[b, n, -1]).map_err(e)?;
        let angles = ops::concatenate(&[angles.clone(), angles], -1).map_err(e)?.expand_dims(2).map_err(e)?;
        Ok((angles.cos().map_err(e)?, angles.sin().map_err(e)?))
    }

    fn block(&self, blk: &ViTBlock, x: &Array, rot: (&Array, &Array), dump: Option<&str>) -> Result<Array> {
        let c = &self.cfg;
        let (b, n) = (x.shape()[0], x.shape()[1]);
        let h = fast::rms_norm(x.as_dtype(Dtype::Float32).map_err(e)?, Some(&blk.norm1), c.norm_eps).map_err(e)?.as_dtype(x.dtype()).map_err(e)?;
        // attention
        let qkv = blk.qkv.forward(&h)?.reshape(&[b, n, c.heads, 3, c.head_dim]).map_err(e)?;
        let p = qkv.split_equal(3, 3).map_err(e)?;
        let sq = |a: &Array| a.squeeze_axes(&[3]).map_err(e);
        let (q, k, v) = (sq(&p[0])?, sq(&p[1])?, sq(&p[2])?);
        let q = apply_vit_rotary(&rms_norm_f32(&q, c.norm_eps)?, rot.0, rot.1)?;
        let k = apply_vit_rotary(&rms_norm_f32(&k, c.norm_eps)?, rot.0, rot.1)?;
        let perm = [0, 2, 1, 3];
        let (q, k, v) = (q.transpose_axes(&perm).map_err(e)?, k.transpose_axes(&perm).map_err(e)?, v.transpose_axes(&perm).map_err(e)?);
        let scale = (c.head_dim as f64).powf(-0.5) as f32;
        let a = fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None).map_err(e)?;
        let a = a.transpose_axes(&perm).map_err(e)?.reshape(&[b, n, c.heads * c.head_dim]).map_err(e)?;
        let a = blk.out.forward(&a)?;
        if let Some(d) = dump { rec(&format!("{d}.attn"), &a); }
        let x = x.add(a.multiply(&blk.scale1).map_err(e)?).map_err(e)?;
        let h = fast::rms_norm(x.as_dtype(Dtype::Float32).map_err(e)?, Some(&blk.norm2), c.norm_eps).map_err(e)?.as_dtype(x.dtype()).map_err(e)?;
        let fused = blk.w1.forward(&h)?;
        let inner = c.dim() * c.ffn_mult;
        let (gate, up) = (sl(&fused, -1, 0, inner)?, sl(&fused, -1, inner, 2 * inner)?);
        let f = blk.w2.forward(&nnx::silu(&gate)?.multiply(&up).map_err(e)?)?;
        x.add(f.multiply(&blk.scale2).map_err(e)?).map_err(e)
    }

    /// (B, D, H, W, C) -> (B, D*pt, H*p, W*p, out). `dump` = stage prefix for this call (or None).
    pub fn forward(&self, x: &Array, dump: Option<&str>) -> Result<Array> {
        let c = &self.cfg;
        let sh = x.shape().to_vec();
        let (b, d, h, w, ch) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let tokens = self.x_embedder.forward(&x.reshape(&[b, d * h * w, ch]).map_err(e)?)?;
        let np = tokens.shape()[1];
        let dim = *tokens.shape().last().unwrap();
        let regs = ops::broadcast_to(&self.register_tokens, &[b, c.num_register_tokens, dim]).map_err(e)?;
        let cls = ops::zeros_dtype(&[b, 1, dim], tokens.dtype()).map_err(e)?;
        let mut tokens = ops::concatenate(&[tokens.clone(), regs.as_dtype(tokens.dtype()).map_err(e)?, cls], 1).map_err(e)?;
        if let Some(p) = dump { rec(&format!("{p}.tokens_in"), &tokens); }

        let grid = |size: i32| -> Result<Array> {
            let a = Array::arange::<_, f32>(None, size, None).map_err(e)?;
            sc(2.0, Dtype::Float32)?.multiply(a.add(sc(0.5, Dtype::Float32)?).map_err(e)?.divide(sc(size as f32, Dtype::Float32)?).map_err(e)?).map_err(e)?
                .subtract(sc(1.0, Dtype::Float32)?).map_err(e)
        };
        let tt = ops::broadcast_to(grid(d)?.reshape(&[d, 1, 1]).map_err(e)?, &[d, h, w]).map_err(e)?;
        let hh = ops::broadcast_to(grid(h)?.reshape(&[1, h, 1]).map_err(e)?, &[d, h, w]).map_err(e)?;
        let ww = ops::broadcast_to(grid(w)?.reshape(&[1, 1, w]).map_err(e)?, &[d, h, w]).map_err(e)?;
        let pos = ops::stack(&[tt, hh, ww], -1).map_err(e)?.reshape(&[1, d * h * w, 3]).map_err(e)?;
        let pos = ops::broadcast_to(&pos, &[b, d * h * w, 3]).map_err(e)?;
        let suffix = ops::zeros_dtype(&[b, c.num_register_tokens + 1, 3], Dtype::Float32).map_err(e)?;
        let pos = ops::concatenate(&[pos, suffix], 1).map_err(e)?;
        let (cos, sin) = self.rope(&pos)?;
        let tdt = tokens.dtype();
        let (cos, sin) = (cos.as_dtype(tdt).map_err(e)?, sin.as_dtype(tdt).map_err(e)?);

        for (i, blk) in self.blocks.iter().enumerate() {
            let tag = dump.map(|p| format!("{p}.block{i:02}"));
            tokens = self.block(blk, &tokens, (&cos, &sin), if i == 0 { tag.as_deref() } else { None })?;
            if let Some(t) = &tag { rec(t, &tokens); }
            // Periodically materialize ViT tokens so all 36 blocks do not accumulate into one giant lazy graph.
            if (i + 1) % 6 == 0 && i + 1 < self.blocks.len() {
                tokens.eval().map_err(e)?;
            }
        }
        let normed = self.norm_out.forward(&tokens)?;
        let full = self.proj_out.forward(&normed)?;
        if let Some(p) = dump { rec(&format!("{p}.proj_out"), &full); }
        let out = sl(&full, 1, 0, np)?;
        let (p, pt) = (c.spatial_ratio, c.temporal_ratio);
        let out = out.reshape(&[b, d, h, w, c.out_channels, pt, p, p]).map_err(e)?;
        let out = out.transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4]).map_err(e)?;
        out.reshape(&[b, d * pt, h * p, w * p, c.out_channels]).map_err(e)
    }
}

// ------------------------------------------------------------------------------------------------
pub struct Tiling { pub use_tiling: bool, pub tile_h: i32, pub tile_w: i32, pub ov_h: i32, pub ov_w: i32, pub eval_tiles: bool, pub eval_chunks: bool }
impl Default for Tiling {
    fn default() -> Self { Self { use_tiling: true, tile_h: 256, tile_w: 256, ov_h: 64, ov_w: 64, eval_tiles: true, eval_chunks: false } }
}

pub struct VideoDecoder {
    pub cfg: VideoVaeConfig,
    pub dtype: Dtype,
    pq_w: Array,
    pq_b: Array,
    pub vit: ViTDecoder,
    pub tiling: Tiling,
    /// (tile index, window index) of every decoded tile, for --dump
    dump_tiles: bool,
}

/// `_split_tiles`: starts, sizes, overlaps (pixels).
pub fn split_tiles(length: i32, tile: i32, min_overlap: i32, ratio: i32) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    if tile <= 0 || tile >= length { return (vec![0], vec![length], vec![]); }
    let min_overlap = min_overlap.clamp(0, tile - 1);
    let mut n = (length + tile - 1) / tile;
    while tile * n - min_overlap * (n - 1) - length < 0 { n += 1; }
    let mut ov = vec![min_overlap; (n - 1) as usize];
    let remaining = tile * n - ov.iter().sum::<i32>() - length;
    if ratio > 0 {
        for i in 0..(remaining / ratio) { let k = (i % (n - 1)) as usize; ov[k] += ratio; }
    }
    let mut starts = vec![0];
    for i in 0..(n - 1) as usize { let s = starts[i] + tile - ov[i]; starts.push(s); }
    (starts, vec![tile; n as usize], ov)
}

/// VideoVAE._blend
pub fn blend(a: &Array, b: &Array, extent: i32, axis: i32) -> Result<Array> {
    let ax = axis as usize;
    let extent = extent.min(a.shape()[ax]).min(b.shape()[ax]);
    if extent <= 0 { return Ok(b.clone()); }
    let pos = Array::arange::<_, f32>(None, extent, None).map_err(e)?;
    let mut shape = vec![1i32; a.ndim()];
    shape[ax] = extent;
    let frac = pos.divide(sc(extent as f32, Dtype::Float32)?).map_err(e)?;
    let wa = sc(1.0, Dtype::Float32)?.subtract(&frac).map_err(e)?.reshape(&shape).map_err(e)?.as_dtype(b.dtype()).map_err(e)?;
    let wb = frac.reshape(&shape).map_err(e)?.as_dtype(b.dtype()).map_err(e)?;
    let an = a.shape()[ax];
    let a_tail = sl(a, axis, an - extent, an)?;
    let b_head = sl(b, axis, 0, extent)?;
    let blended = a_tail.multiply(&wa).map_err(e)?.add(b_head.multiply(&wb).map_err(e)?).map_err(e)?;
    let bn = b.shape()[ax];
    if extent == bn { return Ok(blended); }
    let rest = sl(b, axis, extent, bn)?;
    ops::concatenate(&[blended, rest], axis).map_err(e)
}

pub fn stitch(tiles: &[Vec<Array>], hov: &[i32], wov: &[i32], ha: i32, wa: i32) -> Result<Array> {
    let mut rows = Vec::with_capacity(tiles.len());
    for (i, row) in tiles.iter().enumerate() {
        let mut out_row = Vec::with_capacity(row.len());
        let mut prev_v: Option<Array> = None;
        for (j, t) in row.iter().enumerate() {
            let mut tile = t.clone();
            if i > 0 { tile = blend(&tiles[i - 1][j], &tile, hov[i - 1], ha)?; }
            let v_blended = tile.clone();
            if let Some(left) = &prev_v { tile = blend(left, &tile, wov[j - 1], wa)?; }
            prev_v = Some(v_blended);
            if i < tiles.len() - 1 {
                let n = tile.shape()[ha as usize];
                tile = sl(&tile, ha, 0, n - hov[i])?;
            }
            if j < row.len() - 1 {
                let n = tile.shape()[wa as usize];
                tile = sl(&tile, wa, 0, n - wov[j])?;
            }
            out_row.push(tile);
        }
        rows.push(ops::concatenate(&out_row, wa).map_err(e)?);
    }
    ops::concatenate(&rows, ha).map_err(e)
}

impl VideoDecoder {
    /// Loads `decoder.*` and `post_quant_conv.*` in `Bfloat16` by default (~2x faster & ~50% less RAM).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_dtype(dir, Dtype::Bfloat16)
    }

    pub fn load_with_dtype(dir: &Path, dtype: Dtype) -> Result<Self> {
        let cfg = VideoVaeConfig::load(dir)?;
        let path = dir.join("source").join("model.safetensors");
        let mut w = Weights::load_files(&[path])?;
        w.map.retain(|k, _| (k.starts_with("decoder.") || k.starts_with("post_quant_conv.")) && k != "decoder.mask_token");
        // Keep RMSNorm weights (norm1/norm2) in Float32 since ViTDecoder::block runs rms_norm in Float32;
        // cast all Linear / Conv / LayerNorm / scale weights to `dtype` (e.g. Bfloat16).
        for (k, v) in w.map.iter_mut() {
            let keep_f32 = k.ends_with(".norm1.weight") || k.ends_with(".norm2.weight");
            let target = if keep_f32 { Dtype::Float32 } else { dtype };
            if v.dtype() != target {
                *v = v.as_dtype(target).map_err(e)?;
            }
        }
        // 5-D conv weights -> channels-last (C_out, kD, kH, kW, C_in), materialized on the CPU stream.
        let cpu = mlx_rs::Stream::cpu();
        let pq = w.get("post_quant_conv.weight")?;
        let pq_w = mlx_rs::with_stream(&cpu, || -> Result<Array> {
            let t = pq.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?.contiguous().map_err(e)?;
            t.eval().map_err(e)?;
            Ok(t)
        })?;
        let pq_b = w.get("post_quant_conv.bias")?;
        let vit = ViTDecoder::load(&w, &cfg)?;
        w.map.remove("post_quant_conv.weight");
        // mx.eval(model.parameters())
        mlx_rs::transforms::eval(w.map.values()).map_err(e)?;
        Ok(Self { cfg, dtype, pq_w, pq_b, vit, tiling: Tiling::default(), dump_tiles: false })
    }
    pub fn set_dump_tiles(&mut self, on: bool) { self.dump_tiles = on; }

    fn post_quant(&self, z: &Array) -> Result<Array> {
        ops::conv3d(z, &self.pq_w, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1).map_err(e)?.add(&self.pq_b).map_err(e)
    }

    fn decode_tile(&self, z: &Array, tag: Option<String>) -> Result<Array> {
        let pq = self.post_quant(z)?;
        if let Some(t) = &tag { rec(&format!("{t}.post_quant"), &pq); }
        let out = self.vit.forward(&pq, tag.as_deref())?;
        if let Some(t) = &tag { rec(&format!("{t}.out"), &out); }
        if self.tiling.eval_tiles { out.eval().map_err(e)?; }
        Ok(out)
    }

    /// `_decode_clip`: channels-last (B, D, H, W, C) latents -> pixels.
    fn decode_clip(&self, z: &Array, win: usize, num_wins: usize, t0: &std::time::Instant) -> Result<Array> {
        let r = self.cfg.spatial_ratio;
        let want = |ti: usize| -> Option<String> {
            if !nnx::dump_on() { return None; }
            if self.dump_tiles || (win == 0 && ti == 0) { Some(format!("w{win}.t{ti}")) } else { None }
        };
        if !self.tiling.use_tiling { return self.decode_tile(z, want(0)); }
        let (h, w) = (z.shape()[2] * r, z.shape()[3] * r);
        let (yi, yl, yo) = split_tiles(h, self.tiling.tile_h, self.tiling.ov_h, r);
        let (xi, xl, xo) = split_tiles(w, self.tiling.tile_w, self.tiling.ov_w, r);
        // Stream row-by-row stitch: only keep the bottom overlap strip of the previous row
        // (and right overlap strip of the previous tile) instead of all H_tiles * W_tiles in memory.
        let n_rows = yi.len();
        let n_cols = xi.len();
        let tile_batch: usize = if nnx::dump_on() || z.shape()[0] != 1 {
            1
        } else {
            std::env::var("H3_VAE_BATCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).max(1)
        };
        if tile_batch > 1 {
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                println!("[vae] batched {}x{} tile decode: H3_VAE_BATCH={tile_batch} ({n_rows}x{n_cols}={} tiles/clip)",
                    self.tiling.tile_w, self.tiling.tile_h, n_rows * n_cols);
            }
        }
        let (ha, wa) = (2i32, 3i32);
        let mut stitched_rows: Vec<Array> = Vec::with_capacity(n_rows);
        let mut prev_row_tails: Vec<Array> = Vec::new();
        let mut ti = 0;
        for (i, (ip, il)) in yi.iter().zip(&yl).enumerate() {
            let mut out_row: Vec<Array> = Vec::with_capacity(n_cols);
            let mut next_row_tails: Vec<Array> = if i + 1 < n_rows { Vec::with_capacity(n_cols) } else { Vec::new() };
            let mut prev_v_tail: Option<Array> = None;
            let row_z = sl(z, 2, ip / r, ip / r + il / r)?;
            let mut j = 0usize;
            while j < n_cols {
                let b_end = if tile_batch > 1 {
                    let jl0 = xl[j];
                    let mut end = (j + tile_batch).min(n_cols);
                    while end > j + 1 && xl[end - 1] != jl0 { end -= 1; }
                    end
                } else {
                    j + 1
                };
                let b_len = b_end - j;
                let raws: Vec<Array> = if b_len > 1 {
                    let mut zs = Vec::with_capacity(b_len);
                    for jj in j..b_end {
                        zs.push(sl(&row_z, 3, xi[jj] / r, xi[jj] / r + xl[jj] / r)?);
                    }
                    let batch_z = ops::concatenate(&zs, 0).map_err(e)?;
                    let batch_out = self.decode_tile(&batch_z, None)?;
                    let mut outs = Vec::with_capacity(b_len);
                    for m in 0..b_len as i32 {
                        outs.push(sl(&batch_out, 0, m, m + 1)?);
                    }
                    ti += b_len;
                    outs
                } else {
                    let tile_z = sl(&row_z, 3, xi[j] / r, xi[j] / r + xl[j] / r)?;
                    let raw = self.decode_tile(&tile_z, want(ti))?;
                    ti += 1;
                    vec![raw]
                };
                for (offset, raw) in raws.into_iter().enumerate() {
                    let jj = j + offset;
                    if i + 1 < n_rows {
                        let hn = raw.shape()[ha as usize];
                        let ext = yo[i].min(hn);
                        next_row_tails.push(sl(&raw, ha, hn - ext, hn)?);
                    }
                    let mut tile = if i > 0 { blend(&prev_row_tails[jj], &raw, yo[i - 1], ha)? } else { raw };
                    let next_v_tail = if jj + 1 < n_cols {
                        let wn = tile.shape()[wa as usize];
                        let ext = xo[jj].min(wn);
                        Some(sl(&tile, wa, wn - ext, wn)?)
                    } else { None };
                    if let Some(left) = prev_v_tail.take() {
                        tile = blend(&left, &tile, xo[jj - 1], wa)?;
                    }
                    prev_v_tail = next_v_tail;
                    if i + 1 < n_rows {
                        let hn = tile.shape()[ha as usize];
                        tile = sl(&tile, ha, 0, hn - yo[i])?;
                    }
                    if jj + 1 < n_cols {
                        let wn = tile.shape()[wa as usize];
                        tile = sl(&tile, wa, 0, wn - xo[jj])?;
                    }
                    out_row.push(tile);
                }
                if self.tiling.eval_tiles {
                    let mut ev: Vec<&Array> = out_row[j..b_end].iter().collect();
                    if let Some(t) = &prev_v_tail { ev.push(t); }
                    if i + 1 < n_rows {
                        for t in &next_row_tails[j..b_end] { ev.push(t); }
                    }
                    mlx_rs::transforms::eval(ev).map_err(e)?;
                }
                j = b_end;
                let tiles_per_clip = n_rows * n_cols;
                let done_tiles = win * tiles_per_clip + ti;
                let total_tiles = num_wins.max(1) * tiles_per_clip;
                println!(
                    "[vae] clip {}/{} · tile {}/{} ({:.1}s)",
                    win + 1, num_wins.max(1), done_tiles, total_tiles, t0.elapsed().as_secs_f64()
                );
            }
            let row_arr = if out_row.len() == 1 { out_row.pop().unwrap() } else { ops::concatenate(&out_row, wa).map_err(e)? };
            if self.tiling.eval_tiles {
                row_arr.eval().map_err(e)?;
                drop(out_row);
                let _ = mlx_rs::memory::clear_cache();
            }
            stitched_rows.push(row_arr);
            prev_row_tails = next_row_tails;
        }
        if stitched_rows.len() == 1 { Ok(stitched_rows.pop().unwrap()) } else { ops::concatenate(&stitched_rows, ha).map_err(e) }
    }

    /// VideoVAE.decode: (B, C, F, H, W) **denormalized** latents -> (B, 3, F', H', W') float pixels.
    pub fn decode(&self, z: &Array) -> Result<Array> {
        let c = &self.cfg;
        let mut z = z.as_dtype(self.dtype).map_err(e)?.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?;
        let chunk_tokens = (c.clip_length + c.temporal_ratio - 1) / c.temporal_ratio;
        let rt = c.temporal_ratio;
        let chunk_frames = chunk_tokens * rt;
        let frame_pre_padding = (-c.clip_length).rem_euclid(rt);
        let token_overlap = (-c.token_drop).rem_euclid(chunk_tokens);
        let frame_overlap = (token_overlap * rt - frame_pre_padding).max(0);
        let f = z.shape()[1];
        let num_tokens = f + c.token_drop;
        let pad_tokens = (-num_tokens).rem_euclid(chunk_tokens);
        let num_chunks = (num_tokens + pad_tokens) / chunk_tokens - (c.token_drop > 0) as i32;
        let min_f = if c.token_drop > 0 { (chunk_tokens - c.token_drop + 1).max(1) } else { 1 };
        if num_chunks < 1 { bail!("Too few latent frames to decode: got {f}, need at least {min_f}"); }
        if pad_tokens > 0 {
            let s = z.shape().to_vec();
            let tail = ops::broadcast_to(sl(&z, 1, f - 1, f)?, &[s[0], pad_tokens, s[2], s[3], s[4]]).map_err(e)?;
            z = ops::concatenate(&[z, tail], 1).map_err(e)?;
        }
        let context = token_overlap;
        let tail_frames = token_overlap * rt;
        let t_vae = std::time::Instant::now();
        let (mut decoded, mut overlap): (Vec<Array>, Option<Array>) = (vec![], None);
        for i in 0..num_chunks {
            let start = i * chunk_tokens;
            let clip = self.decode_clip(&sl(&z, 1, start, start + chunk_tokens + context)?, i as usize, num_chunks as usize, &t_vae)?;
            if nnx::dump_on() { rec(&format!("w{i}.clip"), &clip); }
            let k = 1;
            for j in 0..(k + (c.token_drop > 0) as i32) {
                let fs = j * chunk_frames;
                let len = if j < k { chunk_frames } else { tail_frames };
                let chunk = sl(&clip, 1, fs, fs + len)?;
                let chunk = sl(&chunk, 1, frame_pre_padding, chunk.shape()[1])?;
                if j < k {
                    let chunk = match overlap.take() { Some(o) => blend(&o, &chunk, frame_overlap, 1)?, None => chunk };
                    decoded.push(chunk);
                } else {
                    overlap = Some(chunk);
                }
            }
            if self.tiling.eval_chunks {
                let mut v: Vec<&Array> = vec![decoded.last().unwrap()];
                if let Some(o) = &overlap { v.push(o); }
                mlx_rs::transforms::eval(v).map_err(e)?;
                mlx_rs::memory::clear_cache().map_err(e)?;
            }
        }
        if let Some(o) = overlap { decoded.push(o); }
        let mut out = ops::concatenate(&decoded, 1).map_err(e)?;
        if pad_tokens > 0 {
            let intra_tail = c.clip_length % rt;
            let before_pad = z.shape()[1] - pad_tokens;
            let pad_frames: i32 = (0..pad_tokens).map(|k| if intra_tail != 0 && (before_pad + k) % chunk_tokens == 0 { intra_tail } else { rt }).sum();
            let n = out.shape()[1];
            out = sl(&out, 1, 0, n - pad_frames)?;
        }
        out.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)
    }

    /// pipeline._decode_video_latent up to the VAE output: normalized latents -> float pixels.
    pub fn decode_normalized(&self, latents: &Array) -> Result<Array> {
        let c = &self.cfg;
        let n = c.latents_mean.len() as i32;
        let mean = Array::from_slice(&c.latents_mean, &[n]).reshape(&[1, -1, 1, 1, 1]).map_err(e)?;
        let std = Array::from_slice(&c.latents_std, &[n]).reshape(&[1, -1, 1, 1, 1]).map_err(e)?;
        let z = latents.as_dtype(Dtype::Float32).map_err(e)?.multiply(&std).map_err(e)?.add(&mean).map_err(e)?;
        self.decode(&z)
    }

    /// Low-RAM streaming decode: normalized `(1, C, F, H, W)` latents -> `(F', H', W', 3)` `Uint8` frames.
    /// Converts each completed temporal chunk directly to `u8` and frees float clip intermediates immediately,
    /// avoiding a multi-GB full-video float buffer.
    pub fn decode_normalized_u8(&self, latents: &Array) -> Result<Array> {
        let c = &self.cfg;
        let vae_cache_mb: usize = std::env::var("H3_VAE_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let _ = mlx_rs::memory::set_cache_limit(vae_cache_mb << 20);
        let n = c.latents_mean.len() as i32;
        let mean = Array::from_slice(&c.latents_mean, &[n]).reshape(&[1, -1, 1, 1, 1]).map_err(e)?;
        let std = Array::from_slice(&c.latents_std, &[n]).reshape(&[1, -1, 1, 1, 1]).map_err(e)?;
        let z = latents.as_dtype(Dtype::Float32).map_err(e)?.multiply(&std).map_err(e)?.add(&mean).map_err(e)?;
        let mut z = z.as_dtype(self.dtype).map_err(e)?.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?;

        let chunk_tokens = (c.clip_length + c.temporal_ratio - 1) / c.temporal_ratio;
        let rt = c.temporal_ratio;
        let chunk_frames = chunk_tokens * rt;
        let frame_pre_padding = (-c.clip_length).rem_euclid(rt);
        let token_overlap = (-c.token_drop).rem_euclid(chunk_tokens);
        let frame_overlap = (token_overlap * rt - frame_pre_padding).max(0);
        let f = z.shape()[1];
        let num_tokens = f + c.token_drop;
        let pad_tokens = (-num_tokens).rem_euclid(chunk_tokens);
        let num_chunks = (num_tokens + pad_tokens) / chunk_tokens - (c.token_drop > 0) as i32;
        let min_f = if c.token_drop > 0 { (chunk_tokens - c.token_drop + 1).max(1) } else { 1 };
        if num_chunks < 1 { bail!("Too few latent frames to decode: got {f}, need at least {min_f}"); }
        if pad_tokens > 0 {
            let s = z.shape().to_vec();
            let tail = ops::broadcast_to(sl(&z, 1, f - 1, f)?, &[s[0], pad_tokens, s[2], s[3], s[4]]).map_err(e)?;
            z = ops::concatenate(&[z, tail], 1).map_err(e)?;
        }
        let context = token_overlap;
        let tail_frames = token_overlap * rt;
        let pm = Array::from_slice(&PIXEL_MEAN, &[1, 1, 1, 3]);
        let ps = Array::from_slice(&PIXEL_STD, &[1, 1, 1, 3]);
        let chunk_to_u8 = |ch: &Array| -> Result<Array> {
            // ch is (1, F_c, H, W, 3) channels-last
            let x = sl(ch, 0, 0, 1)?.squeeze_axes(&[0]).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
            let x = x.multiply(&ps).map_err(e)?.add(&pm).map_err(e)?;
            let x = ops::clip(&x, (0.0f32, 1.0f32)).map_err(e)?;
            let x = x.multiply(sc(255.0, Dtype::Float32)?).map_err(e)?.add(sc(0.5, Dtype::Float32)?).map_err(e)?;
            x.as_dtype(Dtype::Uint8).map_err(e)
        };

        let t_vae = std::time::Instant::now();
        let mut u8_chunks: Vec<Array> = Vec::with_capacity((num_chunks + 1) as usize);
        let mut overlap: Option<Array> = None;
        for i in 0..num_chunks {
            let start = i * chunk_tokens;
            let clip = self.decode_clip(&sl(&z, 1, start, start + chunk_tokens + context)?, i as usize, num_chunks as usize, &t_vae)?;
            if nnx::dump_on() { rec(&format!("w{i}.clip"), &clip); }
            for j in 0..(1 + (c.token_drop > 0) as i32) {
                let fs = j * chunk_frames;
                let len = if j == 0 { chunk_frames } else { tail_frames };
                let chunk = sl(&clip, 1, fs, fs + len)?;
                let chunk = sl(&chunk, 1, frame_pre_padding, chunk.shape()[1])?;
                if j == 0 {
                    let blended = match overlap.take() { Some(o) => blend(&o, &chunk, frame_overlap, 1)?, None => chunk };
                    u8_chunks.push(chunk_to_u8(&blended)?);
                } else {
                    overlap = Some(chunk);
                }
            }
            let mut ev: Vec<&Array> = vec![u8_chunks.last().unwrap()];
            if let Some(o) = &overlap { ev.push(o); }
            mlx_rs::transforms::eval(ev).map_err(e)?;
            drop(clip);
            let _ = mlx_rs::memory::clear_cache();
        }
        if let Some(o) = overlap.take() {
            let tail_u8 = chunk_to_u8(&o)?;
            tail_u8.eval().map_err(e)?;
            u8_chunks.push(tail_u8);
        }
        let mut out = if u8_chunks.len() == 1 { u8_chunks.pop().unwrap() } else { ops::concatenate(&u8_chunks, 0).map_err(e)? };
        if pad_tokens > 0 {
            let intra_tail = c.clip_length % rt;
            let before_pad = z.shape()[1] - pad_tokens;
            let pad_frames: i32 = (0..pad_tokens).map(|k| if intra_tail != 0 && (before_pad + k) % chunk_tokens == 0 { intra_tail } else { rt }).sum();
            let n = out.shape()[0];
            out = sl(&out, 0, 0, n - pad_frames)?;
        }
        out.eval().map_err(e)?;
        let _ = mlx_rs::memory::clear_cache();
        Ok(out)
    }
}

/// pipeline: frames * PIXEL_STD + PIXEL_MEAN, clip [0,1], [0] -> (F, H, W, 3), (x*255+0.5) as u8.
/// (NumPy float32 elementwise in Python; the same f32 roundings here.)
pub fn to_uint8_frames(frames: &Array) -> Result<Array> {
    let m = Array::from_slice(&PIXEL_MEAN, &[1, 3, 1, 1, 1]);
    let s = Array::from_slice(&PIXEL_STD, &[1, 3, 1, 1, 1]);
    let x = frames.as_dtype(Dtype::Float32).map_err(e)?.multiply(&s).map_err(e)?.add(&m).map_err(e)?;
    let x = ops::clip(&x, (0.0f32, 1.0f32)).map_err(e)?;
    let x = sl(&x, 0, 0, 1)?.squeeze_axes(&[0]).map_err(e)?.transpose_axes(&[1, 2, 3, 0]).map_err(e)?;
    let x = x.multiply(sc(255.0, Dtype::Float32)?).map_err(e)?.add(sc(0.5, Dtype::Float32)?).map_err(e)?;
    x.as_dtype(Dtype::Uint8).map_err(e)
}
