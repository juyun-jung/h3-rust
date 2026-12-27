//! MiniMax-H3 audio VAE **decoder** (dec_in_proj + BigVGAN) on mlx-rs: op-for-op mirror of
//! minimax_h3_mlx/audio_vae.py, weight-norm folding and conv layouts as load.py load_audio_vae,
//! Kaiser-sinc anti-alias filters recomputed on the host exactly like NumPy (np.kaiser / np.i0 Cephes
//! / np.sinc, float64, pairwise sum) and cast to f32.
use crate::nnx::{e, rec, sc, sl};
use crate::weights::Weights;
use anyhow::{anyhow, Context, Result};
use mlx_rs::ops::PadMode;
use mlx_rs::{ops, Array, Dtype};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct AudioVaeConfig {
    pub latent_dim: i32,
    pub latent_channels: i32,
    pub decoder_dim: i32,
    pub decoder_rates: Vec<i32>,
    pub decoder_kernel_sizes: Vec<i32>,
    pub resblock_kernel_sizes: Vec<i32>,
    pub resblock_dilations: Vec<Vec<i32>>,
    pub sampling_rate: i32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl AudioVaeConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let rd = |p: &Path| -> Result<serde_json::Value> {
            Ok(serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?)?)
        };
        let kw = rd(&dir.join("metadata.json"))?["metadata"]["kwargs"].clone();
        let w = rd(&dir.join("config.json"))?;
        let ints = |v: &serde_json::Value| -> Vec<i32> { v.as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect()).unwrap_or_default() };
        let floats = |k: &str| w[k].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
        Ok(Self {
            latent_dim: kw["latent_dim"].as_i64().unwrap_or(2048) as i32,
            latent_channels: kw["vae_latent_channels"].as_i64().unwrap_or(32) as i32,
            decoder_dim: kw["decoder_dim"].as_i64().unwrap_or(1024) as i32,
            decoder_rates: ints(&kw["decoder_rates"]),
            // AudioVAEConfig defaults (not in metadata)
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilations: vec![vec![1, 3, 5]; 3],
            sampling_rate: kw["sample_rate"].as_i64().unwrap_or(32000) as i32,
            latents_mean: floats("latents_mean"),
            latents_std: floats("latents_std"),
        })
    }
}

// ---------------------------------------------------------------------------------- NumPy mirrors
const I0A: [f64; 30] = [
    -4.41534164647933937950E-18, 3.33079451882223809783E-17, -2.43127984654795469359E-16, 1.71539128555513303061E-15,
    -1.16853328779934516808E-14, 7.67618549860493561688E-14, -4.85644678311192946090E-13, 2.95505266312963983461E-12,
    -1.72682629144155570723E-11, 9.67580903537323691224E-11, -5.18979560163526290666E-10, 2.65982372468238665035E-9,
    -1.30002500998624804212E-8, 6.04699502254191894932E-8, -2.67079385394061173391E-7, 1.11738753912010371815E-6,
    -4.41673835845875056359E-6, 1.64484480707288970893E-5, -5.75419501008210370398E-5, 1.88502885095841655729E-4,
    -5.76375574538582365885E-4, 1.63947561694133579842E-3, -4.32430999505057594430E-3, 1.05464603945949983183E-2,
    -2.37374148058994688156E-2, 4.93052842396707084878E-2, -9.49010970480476444210E-2, 1.71620901522208775349E-1,
    -3.04682672343198398683E-1, 6.76795274409476084995E-1,
];
const I0B: [f64; 25] = [
    -7.23318048787475395456E-18, -4.83050448594418207126E-18, 4.46562142029675999901E-17, 3.46122286769746109310E-17,
    -2.82762398051658348494E-16, -3.42548561967721913462E-16, 1.77256013305652638360E-15, 3.81168066935262242075E-15,
    -9.55484669882830764870E-15, -4.15056934728722208663E-14, 1.54008621752140982691E-14, 3.85277838274214270114E-13,
    7.18012445138366623367E-13, -1.79417853150680611778E-12, -1.32158118404477131188E-11, -3.14991652796324136454E-11,
    1.18891471078464383424E-11, 4.94060238822496958910E-10, 3.39623202570838634515E-9, 2.26666899049817806459E-8,
    2.04891858946906374183E-7, 2.89137052083475648297E-6, 6.88975834691682398426E-5, 3.36911647825569408990E-3,
    8.04490411014108831608E-1,
];
fn chbevl(x: f64, vals: &[f64]) -> f64 {
    let (mut b0, mut b1, mut b2) = (vals[0], 0.0f64, 0.0f64);
    for v in &vals[1..] { b2 = b1; b1 = b0; b0 = x * b1 - b2 + v; }
    0.5 * (b0 - b2)
}
fn np_i0(x: f64) -> f64 {
    let x = x.abs();
    if x <= 8.0 { x.exp() * chbevl(x / 2.0 - 2.0, &I0A) } else { x.exp() * chbevl(32.0 / x - 2.0, &I0B) / x.sqrt() }
}
fn np_kaiser(m: usize, beta: f64) -> Vec<f64> {
    if m == 1 { return vec![1.0]; }
    let mf = m as f64;
    let alpha = (mf - 1.0) / 2.0;
    let den = np_i0(beta);
    (0..m).map(|n| { let r = (n as f64 - alpha) / alpha; np_i0(beta * (1.0 - r * r).sqrt()) / den }).collect()
}
/// NumPy pairwise_sum for a contiguous f64 vector (n <= 128 branch + blocks of 8 accumulators).
fn np_sum(a: &[f64]) -> f64 {
    fn pw(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 { let mut r = 0.0; for x in a { r += x; } return r; }
        if n <= 128 {
            let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
            let mut i = 8;
            while i < n - (n % 8) { for j in 0..8 { r[j] += a[i + j]; } i += 8; }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n { res += a[i]; i += 1; }
            return res;
        }
        let mut n2 = n / 2; n2 -= n2 % 8;
        pw(&a[..n2]) + pw(&a[n2..])
    }
    pw(a)
}
/// audio_vae.kaiser_sinc_filter1d -> f32 taps.
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Vec<f32> {
    let half = (kernel_size / 2) as f64;
    let att = 2.285 * (half - 1.0) * std::f64::consts::PI * (4.0 * half_width) + 7.95;
    let beta = if att > 50.0 { 0.1102 * (att - 8.7) } else if att >= 21.0 { 0.5842 * (att - 21.0).powf(0.4) + 0.07886 * (att - 21.0) } else { 0.0 };
    let window = np_kaiser(kernel_size, beta);
    let time: Vec<f64> = if kernel_size % 2 == 0 {
        (0..kernel_size).map(|i| (i as f64 - half) + 0.5).collect()
    } else {
        (0..kernel_size).map(|i| i as f64 - half).collect()
    };
    let pi = std::f64::consts::PI;
    let filt: Vec<f64> = (0..kernel_size).map(|i| {
        let x = 2.0 * cutoff * time[i];
        let y = pi * x;
        let y = if y == 0.0 { f64::EPSILON } else { y };
        let sinc = y.sin() / y;
        2.0 * cutoff * window[i] * sinc
    }).collect();
    let s = np_sum(&filt);
    filt.iter().map(|v| (v / s) as f32).collect()
}

// ---------------------------------------------------------------------------------- modules
struct Conv1d { w: Array, b: Option<Array>, stride: i32, padding: i32, dilation: i32 }
impl Conv1d {
    fn fwd(&self, x: &Array) -> Result<Array> {
        let y = ops::conv1d(x, &self.w, self.stride, self.padding, self.dilation, 1).map_err(e)?;
        match &self.b { Some(b) => y.add(b).map_err(e), None => Ok(y) }
    }
}
struct ConvT1d { w: Array, b: Array, stride: i32, padding: i32 }
impl ConvT1d {
    fn fwd(&self, x: &Array) -> Result<Array> {
        ops::conv_transpose1d(x, &self.w, self.stride, self.padding, 1, 0, 1).map_err(e)?.add(&self.b).map_err(e)
    }
}
struct SnakeBeta { alpha: Array, beta: Array }
impl SnakeBeta {
    fn fwd(&self, x: &Array) -> Result<Array> {
        let a = self.alpha.exp().map_err(e)?.reshape(&[1, 1, -1]).map_err(e)?;
        let b = self.beta.exp().map_err(e)?.reshape(&[1, 1, -1]).map_err(e)?;
        let inv = b.add(sc(1e-9, b.dtype())?).map_err(e)?.reciprocal().map_err(e)?;
        x.add(inv.multiply(a.multiply(x).map_err(e)?.sin().map_err(e)?.square().map_err(e)?).map_err(e)?).map_err(e)
    }
}
/// Activation1d(SnakeBeta, ratio 2, kernel 12): UpSample1d -> act -> DownSample1d(LowPassFilter1d).
struct Act1d { act: SnakeBeta, filt: Array, ratio: i32, k: i32 }
impl Act1d {
    fn depthwise(&self, c: i32, dt: Dtype) -> Result<Array> {
        ops::broadcast_to(self.filt.reshape(&[1, -1, 1]).map_err(e)?, &[c, self.k, 1]).map_err(e)?.as_dtype(dt).map_err(e)
    }
    fn fwd(&self, x: &Array) -> Result<Array> {
        let c = *x.shape().last().unwrap();
        let (r, k) = (self.ratio, self.k);
        // UpSample1d
        let pad = k / r - 1;
        let pl = pad * r + (k - r) / 2;
        let pr = pad * r + (k - r + 1) / 2;
        let xp = ops::pad(x, &[(0, 0), (pad, pad), (0, 0)][..], None, PadMode::Edge).map_err(e)?;
        let w = self.depthwise(c, x.dtype())?;
        let up = ops::conv_transpose1d(&xp, &w, r, 0, 1, 0, c).map_err(e)?;
        let up = sc(r as f32, up.dtype())?.multiply(&up).map_err(e)?;
        let n = up.shape()[1];
        let up = sl(&up, 1, pl, n - pr)?;
        let y = self.act.fwd(&up)?;
        // DownSample1d -> LowPassFilter1d(stride ratio)
        let even = (k % 2 == 0) as i32;
        let (dl, dr) = (k / 2 - even, k / 2);
        let yp = ops::pad(&y, &[(0, 0), (dl, dr), (0, 0)][..], None, PadMode::Edge).map_err(e)?;
        let w = self.depthwise(c, y.dtype())?;
        ops::conv1d(&yp, &w, r, 0, 1, c).map_err(e)
    }
}
struct AmpBlock { convs1: Vec<Conv1d>, convs2: Vec<Conv1d>, acts: Vec<Act1d> }
impl AmpBlock {
    fn fwd(&self, x: &Array) -> Result<Array> {
        let mut x = x.clone();
        for (i, (c1, c2)) in self.convs1.iter().zip(&self.convs2).enumerate() {
            let r = c1.fwd(&self.acts[2 * i].fwd(&x)?)?;
            let r = c2.fwd(&self.acts[2 * i + 1].fwd(&r)?)?;
            x = r.add(&x).map_err(e)?;
        }
        Ok(x)
    }
}

pub struct AudioDecoder {
    pub cfg: AudioVaeConfig,
    dec_in: Conv1d,
    conv_pre: Conv1d,
    ups: Vec<ConvT1d>,
    resblocks: Vec<AmpBlock>,
    act_post: Act1d,
    conv_post: Conv1d,
    pub filter_taps: Vec<f32>,
}

impl AudioDecoder {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = AudioVaeConfig::load(dir)?;
        let raw = Weights::load_files(&[dir.join("model.safetensors")])?;
        // load.py: fold weight norm (g * v / ||v||, norm over all axes but 0), conv layouts.
        let get_w = |base: &str, transposed: bool| -> Result<Array> {
            let t = match raw.opt(&format!("{base}.weight_v")) {
                Some(v) => {
                    let g = raw.get(&format!("{base}.weight_g"))?;
                    let o = v.shape()[0];
                    let norm = v.reshape(&[o, -1]).map_err(e)?.square().map_err(e)?.sum_axis(1, None).map_err(e)?.sqrt().map_err(e)?.reshape(&[-1, 1, 1]).map_err(e)?;
                    g.multiply(&v).map_err(e)?.divide(&norm).map_err(e)?
                }
                None => raw.get(&format!("{base}.weight"))?,
            };
            let t = if transposed { t.transpose_axes(&[1, 2, 0]).map_err(e)? } else { t.transpose_axes(&[0, 2, 1]).map_err(e)? };
            t.contiguous().map_err(e)
        };
        let conv = |base: &str, padding: i32, dilation: i32, bias: bool| -> Result<Conv1d> {
            Ok(Conv1d { w: get_w(base, false)?, b: if bias { Some(raw.get(&format!("{base}.bias"))?) } else { None }, stride: 1, padding, dilation })
        };
        let taps = kaiser_sinc_filter1d(0.5 / 2.0, 0.6 / 2.0, 12);
        let filt = Array::from_slice(&taps, &[1, 12]);
        let act = |p: &str| -> Result<Act1d> {
            Ok(Act1d { act: SnakeBeta { alpha: raw.get(&format!("{p}.act.alpha"))?, beta: raw.get(&format!("{p}.act.beta"))? }, filt: filt.clone(), ratio: 2, k: 12 })
        };
        let dec_in = conv("dec_in_proj", 0, 1, true)?;
        let conv_pre = conv("decoder.conv_pre", 3, 1, true)?;
        let mut ups = vec![];
        for (i, (r, k)) in cfg.decoder_rates.iter().zip(&cfg.decoder_kernel_sizes).enumerate() {
            let base = format!("decoder.ups.{i}.0");
            ups.push(ConvT1d { w: get_w(&base, true)?, b: raw.get(&format!("{base}.bias"))?, stride: *r, padding: (k - r) / 2 });
        }
        let mut resblocks = vec![];
        let nk = cfg.resblock_kernel_sizes.len();
        for i in 0..cfg.decoder_rates.len() {
            for (j, (k, dil)) in cfg.resblock_kernel_sizes.iter().zip(&cfg.resblock_dilations).enumerate() {
                let p = format!("decoder.resblocks.{}", i * nk + j);
                let mut c1 = vec![]; let mut c2 = vec![]; let mut acts = vec![];
                for (m, d) in dil.iter().enumerate() {
                    c1.push(conv(&format!("{p}.convs1.{m}"), (k * d - d) / 2, *d, true)?);
                    c2.push(conv(&format!("{p}.convs2.{m}"), (k - 1) / 2, 1, true)?);
                }
                for m in 0..2 * dil.len() { acts.push(act(&format!("{p}.activations.{m}"))?); }
                resblocks.push(AmpBlock { convs1: c1, convs2: c2, acts });
            }
        }
        let act_post = act("decoder.activation_post")?;
        let conv_post = conv("decoder.conv_post", 3, 1, false)?;
        let me = Self { cfg, dec_in, conv_pre, ups, resblocks, act_post, conv_post, filter_taps: taps };
        // mx.eval(model.parameters())
        let mut params: Vec<&Array> = vec![&me.dec_in.w, &me.conv_pre.w, &me.conv_post.w, &me.act_post.act.alpha, &me.act_post.act.beta];
        for b in [&me.dec_in.b, &me.conv_pre.b, &me.conv_post.b].into_iter().flatten() { params.push(b); }
        for u in &me.ups { params.push(&u.w); params.push(&u.b); }
        for r in &me.resblocks {
            for c in r.convs1.iter().chain(&r.convs2) { params.push(&c.w); if let Some(b) = &c.b { params.push(b); } }
            for a in &r.acts { params.push(&a.act.alpha); params.push(&a.act.beta); }
        }
        mlx_rs::transforms::eval(params).map_err(e)?;
        Ok(me)
    }

    /// AudioVAE.decode: (B, 32, N) denormalized latents -> (B, 1, N*800) in [-1, 1].
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        if latents.ndim() != 3 { return Err(anyhow!("latents must be (B, C, N), got {:?}", latents.shape())); }
        let x = latents.transpose_axes(&[0, 2, 1]).map_err(e)?;
        let x = self.dec_in.fwd(&x)?;
        rec("audio.dec_in", &x);
        let mut x = self.conv_pre.fwd(&x)?;
        rec("audio.conv_pre", &x);
        let nk = self.cfg.resblock_kernel_sizes.len();
        for (i, up) in self.ups.iter().enumerate() {
            x = up.fwd(&x)?;
            rec(&format!("audio.up{i}"), &x);
            let mut residual: Option<Array> = None;
            for j in 0..nk {
                let b = self.resblocks[i * nk + j].fwd(&x)?;
                residual = Some(match residual { None => b, Some(r) => r.add(&b).map_err(e)? });
            }
            x = residual.unwrap().divide(sc(nk as f32, x.dtype())?).map_err(e)?;
            rec(&format!("audio.stage{i}"), &x);
        }
        let x = self.conv_post.fwd(&self.act_post.fwd(&x)?)?;
        let x = ops::clip(&x, (-1.0f32, 1.0f32)).map_err(e)?;
        x.transpose_axes(&[0, 2, 1]).map_err(e)
    }

    /// pipeline._decode_audio_latent: normalized (2, 32, N) -> waveform (2, samples) f32.
    pub fn decode_normalized(&self, latents: &Array) -> Result<Array> {
        let c = &self.cfg;
        let n = c.latents_mean.len() as i32;
        let mean = Array::from_slice(&c.latents_mean, &[n]).reshape(&[1, -1, 1]).map_err(e)?;
        let std = Array::from_slice(&c.latents_std, &[n]).reshape(&[1, -1, 1]).map_err(e)?;
        let z = latents.multiply(&std).map_err(e)?.add(&mean).map_err(e)?;
        let w = self.decode(&z.as_dtype(Dtype::Float32).map_err(e)?)?;
        let s = w.shape().to_vec();
        sl(&w, 1, 0, 1)?.reshape(&[s[0], s[2]]).map_err(e)
    }
}
