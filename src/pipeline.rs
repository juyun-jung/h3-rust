//! Generation core: geometry -> packed layout -> schedules -> seeded noise -> denoise loop.
//! Mirrors MiniMaxH3Pipeline.__call__ (single pass, no VSA/Sol/LoRA) op for op.
use crate::cond::Conditioning;
use crate::config::{DiTConfig, QuantRecipe};
use crate::dit::{MiniMaxH3DiT, Modulation, PackedInputs, StreamOpts};
use crate::geometry::{self as geo, Layout, AUDIO_CHANNELS, KEYFRAME_NOISE_AUG};
use crate::pdd::PddContext;
use crate::schedule::{self, Schedule};
use crate::weights::{read_header, shard_paths, Weights};
use anyhow::{anyhow, bail, ensure, Context, Result};
use mlx_rs::{random, Array, Dtype};
use std::path::{Path, PathBuf};

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }
fn f32s(v: f32) -> Array { Array::from_f32(v) }

/// Model-level numbers the pipeline reads from the VAE configs / model_index.json.
#[derive(Debug, Clone)]
pub struct ModelGeom {
    pub video_latent_channels: i32,
    pub audio_latent_channels: i32,
    pub spatial_ratio: i32,
    pub sample_rate: i32,
    pub shift_video: f64,
    pub shift_audio: f64,
}

impl ModelGeom {
    /// Latent channels from the DiT config (they must equal the VAEs'); spatial ratio, sample rate
    /// and shifts from the h3-cond/1 metadata (dump_conditioning.py), else model_index.json shifts
    /// and the released defaults (16 / 32000).
    pub fn resolve(cond: &Conditioning, cfg: &DiTConfig, checkpoint: Option<&Path>) -> Self {
        let num = |k: &str| cond.meta.get(k).and_then(|s| s.trim_matches('"').parse::<f64>().ok());
        let mut g = ModelGeom {
            video_latent_channels: cfg.latents_dim, // == video VAE latent_channels
            audio_latent_channels: cfg.audio_latents_dim, // == audio VAE latent_channels
            spatial_ratio: num("spatial_compression_ratio").map(|x| x as i32).unwrap_or(16),
            sample_rate: num("sample_rate").map(|x| x as i32).unwrap_or(32000),
            shift_video: num("sigma_shift_video").unwrap_or(12.0),
            shift_audio: num("sigma_shift_audio").unwrap_or(3.0),
        };
        let has_v = num("sigma_shift_video").is_some();
        let has_a = num("sigma_shift_audio").is_some();
        if !has_v || !has_a {
            if let Some(dir) = checkpoint {
                if let Ok(s) = std::fs::read_to_string(dir.join("model_index.json")) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                        let sh = &v["_minimax_h3"]["sigma_shift_scales"];
                        if !has_v { if let Some(x) = sh["video"].as_f64() { g.shift_video = x; } }
                        if !has_a { if let Some(x) = sh["audio"].as_f64() { g.shift_audio = x; } }
                    }
                }
            }
        }
        g
    }
}

/// config.json + quant_config.json + load.py's header-only PDD / VSA-gate detection.
pub fn transformer_config(dir: &Path) -> Result<(DiTConfig, QuantRecipe, Vec<PathBuf>)> {
    let mut cfg = DiTConfig::from_json(&dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?;
    let qp = dir.join("quant_config.json");
    let q: QuantRecipe = if qp.exists() { serde_json::from_str(&std::fs::read_to_string(&qp)?)? } else { QuantRecipe::default() };
    let shards = shard_paths(dir)?;
    let mut vo = 0i64; let mut ao = 0i64; let mut gates = 0;
    for p in &shards {
        for (k, (_, s)) in read_header(p)? {
            if k == "final_layer.video_out.weight" { vo = s[0]; }
            if k == "final_layer.audio_out.weight" { ao = s[0]; }
            if k.ends_with("attn.to_gate_compress.weight") && !k.contains("token_refiner") { gates += 1; }
        }
    }
    ensure!(vo > 0 && vo % cfg.video_patch_dim() as i64 == 0, "final_layer.video_out.weight rows {vo} not a multiple of {}", cfg.video_patch_dim());
    let n = (vo / cfg.video_patch_dim() as i64) as i32;
    ensure!(ao == (n * cfg.audio_latents_dim) as i64, "PDD video/audio bank counts disagree");
    cfg.pdd_steps = n;
    cfg.gate_compress = gates == cfg.num_layers;
    Ok((cfg, q, shards))
}

pub fn load_dit(dir: &Path, low_ram: bool, opts: StreamOpts) -> Result<MiniMaxH3DiT> {
    load_dit_ex(dir, low_ram, opts, true)
}

/// `fp32_upcast=false` reproduces the pre-fix behaviour (fp32-module weights kept in their stored
/// dtype); diagnostics only.
pub fn load_dit_ex(dir: &Path, low_ram: bool, opts: StreamOpts, fp32_upcast: bool) -> Result<MiniMaxH3DiT> {
    let (cfg, q, shards) = transformer_config(dir)?;
    let mut w = Weights::load_files(&shards)?;
    if low_ram { w.map.retain(|k, _| !k.starts_with("blocks.")); }
    if fp32_upcast {
        let n = w.upcast_fp32_keys();
        if n > 0 { println!("fp32 modules: upcast {n} stored-bf16 tensors to float32 (load.py is_fp32_key)"); }
    }
    MiniMaxH3DiT::load_with(&w, cfg, &q, low_ram, &shards, opts)
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub height: i32, pub width: i32, pub duration: f64, pub steps: usize, pub seed: u64,
    pub sampler: String, pub scheduler: String,
}

/// Everything that is fixed before the first forward.
pub struct Prepared {
    pub layout: Layout,
    pub num_frames: i64, pub nf: i32, pub lh: i32, pub lw: i32, pub n_audio: i32,
    pub vsched: Schedule, pub asched: Schedule,
    pub table: Vec<f32>, pub plan: Vec<Vec<i32>>,
    pub video_rows: Array, pub audio_rows: Array,
    pub n_cond_v: usize, pub n_cond_a: usize,
    pub embeds: Array,
    pub arrays: LayoutArrays,
}

pub struct LayoutArrays {
    pub position_ids: Array, pub token_tags: Array, pub video_indices: Array, pub audio_indices: Array,
    pub text_indices: Array, pub table: Array, pub plan: Vec<Array>,
}

/// Where request noise comes from: the seeded MLX generator (pipeline draw order), or a file
/// written by python/dump_noise.py (keys condition_noise / video_noise / audio_noise /
/// lcm_video_noise.{i} / lcm_audio_noise.{i}).
pub enum NoiseSource { Seeded, File(Weights) }

impl NoiseSource {
    fn draw(&self, key: &str, shape: &[i32]) -> Result<Array> {
        match self {
            NoiseSource::Seeded => random::normal::<f32>(shape, None, None, None).map_err(e)?.as_dtype(Dtype::Float32).map_err(e),
            NoiseSource::File(w) => {
                let a = w.get(key)?;
                ensure!(a.shape() == shape, "noise {key}: shape {:?} != expected {shape:?}", a.shape());
                a.as_dtype(Dtype::Float32).map_err(e)
            }
        }
    }
}

pub fn patchify(lat: &Array, p: [i32; 3]) -> Result<Array> {
    let s = lat.shape();
    let (b, c, f, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    lat.reshape(&[b, c, f / p[0], p[0], h / p[1], p[1], w / p[2], p[2]]).map_err(e)?
        .transpose_axes(&[0, 2, 4, 6, 1, 3, 5, 7]).map_err(e)?
        .reshape(&[-1, c * p[0] * p[1] * p[2]]).map_err(e)
}

pub fn unpatchify(rows: &Array, f: i32, h: i32, w: i32, c: i32, p: [i32; 3]) -> Result<Array> {
    rows.reshape(&[-1, f / p[0], h / p[1], w / p[2], c, p[0], p[1], p[2]]).map_err(e)?
        .transpose_axes(&[0, 4, 1, 5, 2, 6, 3, 7]).map_err(e)?
        .reshape(&[-1, c, f, h, w]).map_err(e)
}

pub fn unpack_audio(rows: &Array, n: i32) -> Result<Array> {
    let d = *rows.shape().last().unwrap();
    rows.reshape(&[AUDIO_CHANNELS, n, d]).map_err(e)?.transpose_axes(&[0, 2, 1]).map_err(e)
}

pub fn keyframe_anchors(cond: &Conditioning) -> Vec<String> {
    cond.meta.get("keyframe_anchors").and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()).unwrap_or_default()
}

/// Per-pass options of the two-pass refine (pipeline.__call__ init_latents / denoise_strength /
/// extra_timestep_values). `PassOpts::default()` is the plain single-pass run.
#[derive(Default)]
pub struct PassOpts {
    /// extra timestep values merged into the table (one adaLN cache for both passes)
    pub extra: Vec<f32>,
    /// Some(strength): partial schedule of p.steps forwards over the last `strength` of the base grid
    pub denoise_strength: Option<f64>,
    /// (normalized video latent (1,C,F,H,W) at this canvas, generated audio rows) re-noised to the
    /// partial schedule's first timestep with this pass's seeded noise
    pub init: Option<(Array, Array)>,
}

pub fn prepare(cond: &Conditioning, cfg: &DiTConfig, g: &ModelGeom, p: &GenParams, noise: &NoiseSource) -> Result<Prepared> {
    prepare_ex(cond, cfg, g, p, noise, &PassOpts::default())
}

/// The schedules a pass would use (for the shared two-pass timestep table).
pub fn pass_schedules(g: &ModelGeom, p: &GenParams, denoise_strength: Option<f64>) -> Result<(Schedule, Schedule)> {
    match denoise_strength {
        None => schedule::build_schedules(p.steps, &p.scheduler, g.shift_video, g.shift_audio),
        Some(s) => schedule::build_partial_schedules(p.steps, s, &p.scheduler, g.shift_video, g.shift_audio),
    }
}

pub fn prepare_ex(cond: &Conditioning, cfg: &DiTConfig, g: &ModelGeom, p: &GenParams, noise: &NoiseSource, po: &PassOpts) -> Result<Prepared> {
    if p.height <= 0 || p.width <= 0 || p.height % 32 != 0 || p.width % 32 != 0 {
        bail!("height and width must be positive multiples of 32, got {}x{}", p.height, p.width);
    }
    let num_frames = geo::align_num_frames(geo::py_round(p.duration * geo::FPS))?;
    let nf = geo::video_latent_num_frames(num_frames)? as i32;
    let (lh, lw) = (p.height / g.spatial_ratio, p.width / g.spatial_ratio);
    let n_audio = geo::audio_latent_num_frames(num_frames) as i32;
    let tags: Vec<i32> = { let t = cond.text_token_tags.as_dtype(Dtype::Int32).map_err(e)?; t.eval().map_err(e)?; t.as_slice::<i32>().to_vec() };
    let anchors = keyframe_anchors(cond);
    let layout = geo::build_packed_sequence(&tags, nf, lh, lw, n_audio, cfg.patch_size, &anchors)?;

    if !matches!(p.sampler.as_str(), "euler" | "lcm") { bail!("unknown sampler {}; expected euler or lcm", p.sampler); }
    let (vsched, asched) = pass_schedules(g, p, po.denoise_strength)?;
    let (table, plan) = geo::row_timestep_plan_ex(&layout, &vsched.timesteps, &asched.timesteps, &po.extra);

    // 4. Initial noise, pipeline draw order: condition, video latents, audio rows.
    if matches!(noise, NoiseSource::Seeded) { random::seed(p.seed).map_err(e)?; }
    let mut cond_rows = None;
    if !anchors.is_empty() {
        let rows = cond.keyframe_latents.get(&(p.height, p.width)).ok_or_else(|| anyhow!(
            "cond file has no keyframe_latents.{}x{} (re-run dump_conditioning.py with --canvas {}x{})", p.height, p.width, p.height, p.width))?;
        let rows = rows.as_dtype(Dtype::Float32).map_err(e)?;
        let cn = noise.draw("condition_noise", rows.shape())?;
        let t32 = KEYFRAME_NOISE_AUG as f32;
        let r = f32s(t32).multiply(&rows).map_err(e)?.add(f32s(1.0f32 - t32).multiply(&cn).map_err(e)?).map_err(e)?;
        cond_rows = Some(r);
    }
    let lat = noise.draw("video_noise", &[1, g.video_latent_channels, nf, lh, lw])?;
    let mut video_rows = patchify(&lat, cfg.patch_size)?;
    let mut audio_rows = noise.draw("audio_noise", &[n_audio * AUDIO_CHANNELS, g.audio_latent_channels])?;
    if let Some((iv, ia)) = &po.init {
        // scheduler.scale_noise: x_t = t*x0 + (1-t)*noise at the partial schedule's first timestep
        let want = [1, g.video_latent_channels, nf, lh, lw];
        ensure!(iv.shape() == want && ia.shape() == audio_rows.shape(), "init latents {:?}/{:?} do not match {want:?}/{:?}", iv.shape(), ia.shape(), audio_rows.shape());
        let sn = |x0: &Array, t: f32, nz: &Array| -> Result<Array> {
            f32s(t).multiply(x0).map_err(e)?.add(f32s(1.0f32 - t).multiply(nz).map_err(e)?).map_err(e)
        };
        let x0v = patchify(&iv.as_dtype(Dtype::Float32).map_err(e)?, cfg.patch_size)?;
        video_rows = sn(&x0v, vsched.timesteps[0], &video_rows)?;
        audio_rows = sn(&ia.as_dtype(Dtype::Float32).map_err(e)?, asched.timesteps[0], &audio_rows)?;
    }
    if let Some(c) = &cond_rows { video_rows = mlx_rs::ops::concatenate(&[c.clone(), video_rows], 0).map_err(e)?; }
    mlx_rs::transforms::eval([&video_rows, &audio_rows]).map_err(e)?;

    let s = layout.seq_len as i32;
    let arrays = LayoutArrays {
        position_ids: Array::from_slice(&layout.position_ids, &[s, 3]),
        token_tags: Array::from_slice(&layout.token_tags, &[s]),
        video_indices: Array::from_slice(&layout.video_indices, &[layout.video_indices.len() as i32]),
        audio_indices: Array::from_slice(&layout.audio_indices, &[layout.audio_indices.len() as i32]),
        text_indices: Array::from_slice(&layout.text_indices, &[layout.text_indices.len() as i32]),
        table: Array::from_slice(&table, &[table.len() as i32]),
        plan: plan.iter().map(|v| Array::from_slice(v, &[s])).collect(),
    };
    let embeds = cond.text_embeds.as_dtype(Dtype::Bfloat16).map_err(e)?;
    Ok(Prepared {
        n_cond_v: layout.num_condition_video_rows, n_cond_a: layout.num_condition_audio_rows,
        layout, num_frames, nf, lh, lw, n_audio, vsched, asched, table, plan, video_rows, audio_rows, embeds, arrays,
    })
}

/// pipeline._ensure_cache: bf16 ModulationCache over the whole table, then drop adaln.
pub fn build_cache(dit: &MiniMaxH3DiT, pr: &Prepared) -> Result<Vec<Modulation>> {
    let temb = dit.timestep_condition(&pr.arrays.table)?;
    temb.eval().map_err(e)?;
    let c = dit.build_modulation_cache(&temb, Dtype::Bfloat16)?;
    dit.skip_adaln.set(true);
    Ok(c)
}

pub fn pdd_context(dit: &MiniMaxH3DiT, pr: &Prepared, i: usize) -> Option<PddContext> {
    if dit.cfg.pdd_steps <= 1 { return None; }
    Some(PddContext {
        sv: pr.vsched.sigmas[i] as f64, svn: pr.vsched.sigmas[i + 1] as f64,
        sa: pr.asched.sigmas[i] as f64, san: pr.asched.sigmas[i + 1] as f64,
        shift_v: pr.vsched.shift, shift_a: pr.asched.shift,
    })
}

/// One DiT forward at step i: returns (video_pred, audio_pred), each (1, rows, dim) float32.
pub fn forward_step(dit: &MiniMaxH3DiT, pr: &Prepared, video_rows: &Array, audio_rows: &Array, cache: &[Modulation], i: usize) -> Result<(Array, Array)> {
    let v_in = video_rows.expand_dims(0).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
    let a_in = audio_rows.expand_dims(0).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
    let a = &pr.arrays;
    let inp = PackedInputs {
        video_latents: &v_in, audio_latents: &a_in, text_embeds: &pr.embeds, timestep: &a.table,
        timestep_indices: &a.plan[i], token_tags: &a.token_tags, position_ids: &a.position_ids,
        video_indices: &a.video_indices, audio_indices: &a.audio_indices, text_indices: &a.text_indices,
    };
    dit.forward_ex(&inp, Some(cache), None, pdd_context(dit, pr, i))
}

fn take_rows(a: &Array, start: usize) -> Result<Array> {
    use mlx_rs::ops::indexing::IndexOp;
    Ok(a.index(start as i32..))
}

/// Sampler update of the generated rows (condition rows are kept by concatenation).
pub fn sampler_step(pr: &Prepared, p: &GenParams, noise: &NoiseSource, i: usize, video_rows: &Array, audio_rows: &Array, vp: &Array, ap: &Array) -> Result<(Array, Array)> {
    use mlx_rs::ops::indexing::IndexOp;
    let vpred = vp.index(0).index(pr.n_cond_v as i32..).as_dtype(Dtype::Float32).map_err(e)?;
    let apred = ap.index(0).index(pr.n_cond_a as i32..).as_dtype(Dtype::Float32).map_err(e)?;
    let vs = take_rows(video_rows, pr.n_cond_v)?;
    let as_ = take_rows(audio_rows, pr.n_cond_a)?;
    let (sv, sa) = if p.sampler == "lcm" {
        let (vsft, vre) = schedule::lcm_coeffs(&pr.vsched, i);
        let (asft, are) = schedule::lcm_coeffs(&pr.asched, i);
        let vn = if vre.is_some() { Some(noise.draw(&format!("lcm_video_noise.{i}"), vs.shape())?) } else { None };
        let an = if are.is_some() { Some(noise.draw(&format!("lcm_audio_noise.{i}"), as_.shape())?) } else { None };
        let lcm = |sample: &Array, mo: &Array, sft: f32, re: Option<(f32, f32)>, nz: Option<Array>| -> Result<Array> {
            let x0 = sample.add(f32s(sft).multiply(mo).map_err(e)?).map_err(e)?;
            match re {
                None => Ok(x0),
                Some((s, oms)) => f32s(s).multiply(nz.unwrap()).map_err(e)?.add(f32s(oms).multiply(&x0).map_err(e)?).map_err(e),
            }
        };
        (lcm(&vs, &vpred, vsft, vre, vn)?, lcm(&as_, &apred, asft, are, an)?)
    } else {
        let euler = |sample: &Array, mo: &Array, sch: &Schedule| -> Result<Array> {
            let (sft, r, omr) = schedule::euler_coeffs(sch, i);
            let den = sample.add(f32s(sft).multiply(mo).map_err(e)?).map_err(e)?;
            let dt = sample.dtype();
            f32s(r).multiply(sample.as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?
                .add(f32s(omr).multiply(den.as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?).map_err(e)?
                .as_dtype(dt).map_err(e)
        };
        (euler(&vs, &vpred, &pr.vsched)?, euler(&as_, &apred, &pr.asched)?)
    };
    let v = if pr.n_cond_v > 0 { mlx_rs::ops::concatenate(&[video_rows.index(..pr.n_cond_v as i32), sv], 0).map_err(e)? } else { sv };
    let a = if pr.n_cond_a > 0 { mlx_rs::ops::concatenate(&[audio_rows.index(..pr.n_cond_a as i32), sa], 0).map_err(e)? } else { sa };
    mlx_rs::transforms::eval([&v, &a]).map_err(e)?;
    Ok((v, a))
}
