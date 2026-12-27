//! MiniMax-H3 video VAE **encoder** (keyframe conditioning) on mlx-rs: op-for-op mirror of
//! minimax_h3_mlx/video_vae.py `Encoder3d` + `quant_conv` + `VideoVAE._encode_clip` (spatial tiling)
//! and pipeline.py `_encode_keyframes` (seed 42 posterior sample, float16 round trip, normalize, patchify).
//! Weights: `<ckpt>/video_vae/source/model.safetensors` (`encoder.*`, `quant_conv.*`, F32; ~0.7 GB).
use crate::nnx::{e, rec, sc, silu, sl, GroupNorm};
use crate::video_vae::{split_tiles, stitch, VideoVaeConfig, PIXEL_MEAN, PIXEL_STD};
use crate::weights::Weights;
use anyhow::{Context, Result};
use mlx_rs::{ops, Array, Dtype};
use std::path::Path;

/// `reflect_pad` (F.pad reflect, edge not repeated) by gather.
fn reflect_pad(x: &Array, axis: i32, left: i32, right: i32) -> Result<Array> {
    if left == 0 && right == 0 { return Ok(x.clone()); }
    let n = x.shape()[axis as usize];
    if n <= 0 { anyhow::bail!("reflect_pad: empty axis {axis}"); }
    let reflect_idx = |mut i: i32| -> i32 {
        if n == 1 { return 0; }
        let period = 2 * (n - 1);
        i = i.rem_euclid(period);
        if i >= n { period - i } else { i }
    };
    let mut idx = Vec::with_capacity((left + n + right) as usize);
    for k in (1..=left).rev() { idx.push(reflect_idx(-k)); }
    idx.extend(0..n);
    for k in 0..right { idx.push(reflect_idx(n + k)); }
    let len = idx.len() as i32;
    x.take_axis(Array::from_slice(&idx, &[len]), axis).map_err(e)
}

struct Conv { w: Array, b: Option<Array>, stride: (i32, i32, i32), sp: i32, tp: i32 }
impl Conv {
    fn load(w: &Weights, p: &str, stride: (i32, i32, i32), sp: i32, tp: i32, cpu_eval: &mut Vec<Array>) -> Result<Self> {
        let raw = w.get(&format!("{p}.weight"))?;
        let cpu = mlx_rs::Stream::cpu();
        // load.py: torch (O, I, kD, kH, kW) -> MLX (O, kD, kH, kW, I), contiguous, on the CPU stream
        let wt = mlx_rs::with_stream(&cpu, || -> Result<Array> {
            raw.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?.contiguous().map_err(e)
        })?;
        cpu_eval.push(wt.clone());
        Ok(Self { w: wt, b: w.opt(&format!("{p}.bias")), stride, sp, tp })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let mut x = x.clone();
        if self.sp > 0 { x = reflect_pad(&x, 2, self.sp, self.sp)?; x = reflect_pad(&x, 3, self.sp, self.sp)?; }
        if self.tp > 0 {
            let w: [(i32, i32); 5] = [(0, 0), (self.tp, 0), (0, 0), (0, 0), (0, 0)];
            x = ops::pad(&x, &w, None, None).map_err(e)?;
        }
        let out = ops::conv3d(&x, &self.w, self.stride, (0, 0, 0), (1, 1, 1), 1).map_err(e)?;
        match &self.b { Some(b) => out.add(b).map_err(e), None => Ok(out) }
    }
}

/// TIsolatedGroupNorm: fold (B*D, H, W, C) -> GroupNorm(32, eps, pytorch_compatible) -> unfold.
struct TGn(GroupNorm);
impl TGn {
    fn forward(&self, x: &Array) -> Result<Array> {
        let s = x.shape().to_vec();
        let y = self.0.forward(&x.reshape(&[s[0] * s[1], s[2], s[3], s[4]]).map_err(e)?)?;
        y.reshape(&s).map_err(e)
    }
}

struct Resnet { norm1: TGn, conv1: Conv, norm2: TGn, conv2: Conv, nin: Option<Conv> }
impl Resnet {
    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv1.forward(&silu(&self.norm1.forward(x)?)?)?;
        let h = self.conv2.forward(&silu(&self.norm2.forward(&h)?)?)?;
        let r = match &self.nin { Some(c) => c.forward(x)?, None => x.clone() };
        r.add(h).map_err(e)
    }
}

struct Down { blocks: Vec<Resnet>, down: Option<(Conv, bool)> }

pub struct VideoEncoder {
    pub cfg: VideoVaeConfig,
    conv_in: Conv,
    down: Vec<Down>,
    norm_out: TGn,
    conv_out: Conv,
    quant: Conv,
    pub tile: i32,
    pub overlap: i32,
    /// global-PRNG draws of Python's `VideoVAE(config)` (see `init_draws`)
    pub init_draws: usize,
}

impl VideoEncoder {
    /// load.py `load_video_vae(part="encoder")`.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = VideoVaeConfig::load(dir)?;
        let src: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("source").join("config.json"))
            .with_context(|| format!("read {}/source/config.json", dir.display()))?)?;
        let ch0 = src["ch"].as_i64().unwrap_or(128) as i32;
        let ints = |k: &str, d: &[i32]| -> Vec<i32> {
            src[k].as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(1) as i32).collect()).unwrap_or_else(|| d.to_vec())
        };
        let ch: Vec<i32> = ints("ch_mult", &[1, 2, 2, 4, 4, 8]).iter().map(|m| ch0 * m).collect();
        let sd = ints("space_down", &[2, 2, 2, 2, 1, 1]);
        let td = ints("time_down", &[1, 2, 2, 1, 1, 1]);
        let layers = src["num_res_blocks"].as_i64().unwrap_or(2) as usize;
        let groups = 32; let eps = 1e-6f32;
        let path = dir.join("source").join("model.safetensors");
        let mut w = Weights::load_files(std::slice::from_ref(&path))?;
        w.map.retain(|k, _| k.starts_with("encoder.") || k.starts_with("quant_conv."));
        let gn = |p: &str| -> Result<TGn> { Ok(TGn(GroupNorm::load(&w, p, groups, eps)?)) };
        let mut cpu_eval: Vec<Array> = vec![];
        let conv_in = Conv::load(&w, "encoder.conv_in", (1, 1, 1), 1, 2, &mut cpu_eval)?;
        let mut down = vec![];
        let mut cin = ch[0];
        for i in 0..ch.len() {
            let mut blocks = vec![];
            for j in 0..layers {
                let p = format!("encoder.down.{i}.block.{j}");
                let inc = if j == 0 { cin } else { ch[i] };
                blocks.push(Resnet {
                    norm1: gn(&format!("{p}.norm1"))?,
                    conv1: Conv::load(&w, &format!("{p}.conv1"), (1, 1, 1), 1, 2, &mut cpu_eval)?,
                    norm2: gn(&format!("{p}.norm2"))?,
                    conv2: Conv::load(&w, &format!("{p}.conv2"), (1, 1, 1), 1, 2, &mut cpu_eval)?,
                    nin: if inc != ch[i] { Some(Conv::load(&w, &format!("{p}.nin_shortcut"), (1, 1, 1), 0, 0, &mut cpu_eval)?) } else { None },
                });
            }
            let dsamp = if td[i] * sd[i] > 1 {
                Some((Conv::load(&w, &format!("encoder.down.{i}.downsample.conv"), (td[i], sd[i], sd[i]), 0, 2, &mut cpu_eval)?, sd[i] == 2))
            } else { None };
            down.push(Down { blocks, down: dsamp });
            cin = ch[i];
        }
        let norm_out = gn("encoder.norm_out")?;
        let conv_out = Conv::load(&w, "encoder.conv_out", (1, 1, 1), 1, 2, &mut cpu_eval)?;
        let quant = Conv::load(&w, "quant_conv", (1, 1, 1), 0, 0, &mut cpu_eval)?;
        let cpu = mlx_rs::Stream::cpu();
        mlx_rs::with_stream(&cpu, || mlx_rs::transforms::eval(cpu_eval.iter()).map_err(e))?;
        mlx_rs::transforms::eval(w.map.values().filter(|a| a.ndim() != 5)).map_err(e)?;
        let init_draws = init_draws(&path)?;
        Ok(Self { cfg, conv_in, down, norm_out, conv_out, quant, tile: 256, overlap: 64, init_draws })
    }

    /// quant_conv(encoder(x)), x channels-last (B, D, H, W, 3).
    fn encode_tile(&self, x: &Array) -> Result<Array> {
        let mut x = self.conv_in.forward(x)?;
        for d in &self.down {
            for b in &d.blocks { x = b.forward(&x)?; }
            if let Some((c, spatial2)) = &d.down {
                if *spatial2 { x = reflect_pad(&x, 2, 0, 1)?; x = reflect_pad(&x, 3, 0, 1)?; }
                x = c.forward(&x)?;
            }
        }
        let x = self.conv_out.forward(&silu(&self.norm_out.forward(&x)?)?)?;
        self.quant.forward(&x)
    }

    /// VideoVAE._encode_clip with use_tiling=True (256 px tiles, 64 px min overlap).
    pub fn encode_clip(&self, x: &Array) -> Result<Array> {
        let (h, w) = (x.shape()[2], x.shape()[3]);
        let ratio = self.cfg.spatial_ratio;
        let (yi, yl, yo) = split_tiles(h, self.tile, self.overlap, ratio);
        let (xi, xl, xo) = split_tiles(w, self.tile, self.overlap, ratio);
        let mut rows = vec![];
        for (ip, il) in yi.iter().zip(&yl) {
            let mut row = vec![];
            for (jp, jl) in xi.iter().zip(&xl) {
                let t = sl(&sl(x, 2, *ip, ip + il)?, 3, *jp, jp + jl)?;
                let out = self.encode_tile(&t)?;
                out.eval().map_err(e)?; // per-tile eval (Python evals per tile only with progress; values unchanged)
                row.push(out);
            }
            rows.push(row);
        }
        let hov: Vec<i32> = yo.iter().map(|o| o / ratio).collect();
        let wov: Vec<i32> = xo.iter().map(|o| o / ratio).collect();
        stitch(&rows, &hov, &wov, 2, 3)
    }
}

/// Global-PRNG draws made by Python `VideoVAE(config).__init__` (encoder + decoder are both built
/// before load.py drops one half): `mx.random.uniform` once per CausalConv3d weight (5-D) and per
/// nn.Linear weight (2-D) and Linear bias; norms / zeros buffers draw nothing. Counted from the
/// checkpoint header (strict load: every module parameter is in the file).
pub fn init_draws(model_file: &Path) -> Result<usize> {
    let h = crate::weights::read_header(model_file)?;
    let mut n = 0;
    for (k, (_, shape)) in &h {
        if k == "decoder.mask_token" { continue; }
        if let Some(p) = k.strip_suffix(".weight") {
            if shape.len() == 5 { n += 1; }
            else if shape.len() == 2 { n += 1 + h.contains_key(&format!("{p}.bias")) as usize; }
        }
    }
    Ok(n)
}

/// pipeline._encode_keyframes for prepared (already canvas-sized) RGB u8 images -> packed rows
/// (N, C * pt*ph*pw). `mx.random.seed(42)` once per call, one normal draw per image.
///
/// `fresh_load`: Python loads the VAE lazily *inside* this call (sequential offload: `_get` runs after
/// `mx.random.seed(42)`, before the first draw), and `VideoVAE.__init__` draws its random initial
/// weights from the global PRNG, so the first image's noise comes `init_draws` keys later. True when
/// the Python path (re)loads the VAE for this canvas.
pub fn encode_keyframes(enc: &VideoEncoder, images: &[crate::png::RgbImage], patch: [i32; 3], fresh_load: bool) -> Result<Array> {
    let cfg = &enc.cfg;
    let c = cfg.latent_channels;
    let lm = Array::from_slice(&cfg.latents_mean, &[1, c, 1, 1, 1]);
    let ls = Array::from_slice(&cfg.latents_std, &[1, c, 1, 1, 1]);
    mlx_rs::random::seed(42).map_err(e)?;
    if fresh_load {
        // one global key per VideoVAE.__init__ draw (graph only, never evaluated)
        for _ in 0..enc.init_draws { let _ = mlx_rs::random::normal::<f32>(&[1][..], None, None, None).map_err(e)?; }
    }
    let mut rows = vec![];
    for (k, img) in images.iter().enumerate() {
        let (h, w) = (img.height as i32, img.width as i32);
        let tag = format!("vae.{h}x{w}");
        if crate::nnx::dump_on() { rec(&format!("{tag}.img{k}"), &Array::from_slice(&img.data, &[h, w, 3])); }
        // numpy: (pixels / 255.0 - mean) / std in float32, channels-last (1, 1, H, W, 3)
        let mut px = Vec::with_capacity(img.data.len());
        for (i, &v) in img.data.iter().enumerate() {
            let ch = i % 3;
            px.push((v as f32 / 255.0f32 - PIXEL_MEAN[ch]) / PIXEL_STD[ch]);
        }
        let x = Array::from_slice(&px, &[1, 1, h, w, 3]);
        let moments = enc.encode_clip(&x)?;
        rec(&format!("{tag}.pixels{k}"), &x);
        rec(&format!("{tag}.moments{k}"), &moments);
        let parts = moments.split_at_indices(&[c], -1).map_err(e)?;
        let (mean, logvar) = (&parts[0], &parts[1]);
        let logvar = ops::clip(logvar, (-30.0f32, 20.0f32)).map_err(e)?;
        let std = sc(0.5, logvar.dtype())?.multiply(&logvar).map_err(e)?.exp().map_err(e)?;
        let noise = mlx_rs::random::normal::<f32>(mean.shape(), None, None, None).map_err(e)?;
        rec(&format!("{tag}.noise{k}"), &noise);
        let latent = mean.add(std.multiply(&noise).map_err(e)?).map_err(e)?;
        let latent = latent.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)?
            .as_dtype(Dtype::Float16).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
        let norm = latent.subtract(&lm).map_err(e)?.divide(&ls).map_err(e)?;
        let r = crate::pipeline::patchify(&norm, patch)?;
        r.eval().map_err(e)?;
        rows.push(r);
    }
    let out = ops::concatenate(&rows, 0).map_err(e)?;
    if let Some(img) = images.first() { rec(&format!("vae.{}x{}.rows", img.height, img.width), &out); }
    Ok(out)
}
