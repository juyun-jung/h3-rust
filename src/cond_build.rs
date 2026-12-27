//! Rust condition-file creation (stage P6): the same tensors and metadata as
//! python/dump_conditioning.py ("h3-cond/1"), built in-process so h3-gen can run prompt -> video in
//! one go, and saved by the `h3-cond` bin. Text: Qwen3-VL (text_encoder.rs, + vision.rs for
//! keyframes); keyframe rows: video VAE encoder (vae_encoder.rs) per canvas, seed 42, pre-noise.
//! Keyframes: PNG only (png.rs); the first is stretched to the canvas, later ones cover-cropped
//! (packing.prepare_keyframe_image, PIL LANCZOS in pil_resize.rs).
use crate::cond::Conditioning;
use crate::nnx::e;
use crate::pil_resize::{crop, resize, Filter};
use crate::png::{load_png_rgb, RgbImage};
use crate::text_encoder::{TextEncoder, TEXT_ENCODER_LAYER, TAG_VIDEO};
use crate::vae_encoder::{encode_keyframes, VideoEncoder};
use anyhow::{anyhow, bail, Result};
use mlx_rs::{Array, Dtype};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "h3-cond/1";

#[derive(Debug, Clone, Default)]
pub struct CondRequest {
    pub prompt: String,
    pub images: Vec<PathBuf>,
    pub anchors: Vec<String>,
    /// (H, W) canvases for keyframe latents (pass 1, and pass 2 when refining).
    pub canvases: Vec<(i32, i32)>,
    /// true: the VAE counts as freshly loaded for every canvas (generate.py's default sequential
    /// offload releases it after each `_encode_keyframes`); false: only for the first canvas
    /// (dump_conditioning.py releases it after all canvases). See vae_encoder::encode_keyframes.
    pub fresh_vae_each_canvas: bool,
}

#[derive(Debug, Clone)]
pub struct CondPaths {
    pub checkpoint: PathBuf,
    pub text_encoder: Option<PathBuf>,
    pub transformer: Option<PathBuf>,
}
impl CondPaths {
    pub fn te_dir(&self) -> PathBuf { self.text_encoder.clone().unwrap_or_else(|| self.checkpoint.join("text_encoder")) }
    pub fn tr_dir(&self) -> PathBuf { self.transformer.clone().unwrap_or_else(|| self.checkpoint.join("transformer")) }
}

/// Python `str.strip()` (str.isspace: Unicode White_Space plus U+001C..U+001F).
pub fn py_strip(s: &str) -> &str {
    let ws = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    s.trim_matches(ws)
}

/// `--canvas HxW` (multiples of 32, like dump_conditioning.py).
pub fn parse_canvas(s: &str) -> Result<(i32, i32)> {
    let l = s.to_lowercase();
    let (h, w) = l.split_once('x').ok_or_else(|| anyhow!("--canvas {s}: expected HxW"))?;
    let (h, w): (i32, i32) = (h.trim().parse()?, w.trim().parse()?);
    if h <= 0 || w <= 0 || h % 32 != 0 || w % 32 != 0 { bail!("--canvas {s}: height/width must be positive multiples of 32"); }
    Ok((h, w))
}

/// dump_conditioning.py default anchors: ("first",) for 1 image, ("first", "last") for 2.
pub fn default_anchors(n: usize, given: &[String]) -> Result<Vec<String>> {
    let a: Vec<String> = if !given.is_empty() { given.to_vec() } else {
        match n { 0 => vec![], 1 => vec!["first".into()], 2 => vec!["first".into(), "last".into()], _ => vec![] }
    };
    if n > 0 && a.len() != n { bail!("--anchor must be given once per --image"); }
    for x in &a { if x != "first" && x != "last" { bail!("--anchor {x}: must be first or last"); } }
    Ok(a)
}

/// packing.prepare_keyframe_image
pub fn prepare_keyframe_image(img: &RgbImage, height: usize, width: usize, stretch: bool) -> RgbImage {
    if img.width == width && img.height == height { return img.clone(); }
    if stretch { return resize(img, width, height, Filter::Lanczos); }
    let scale = (width as f64 / img.width as f64).max(height as f64 / img.height as f64);
    let rw = (width as i64).max((img.width as f64 * scale).round_ties_even() as i64) as usize;
    let rh = (height as i64).max((img.height as f64 * scale).round_ties_even() as i64) as usize;
    let left = (rw.saturating_sub(width)) / 2;
    let top = (rh.saturating_sub(height)) / 2;
    let r = resize(img, rw, rh, Filter::Lanczos);
    crop(&r, left, top, width, height)
}

fn json_str_list(v: &[String]) -> String {
    let items: Vec<String> = v.iter().map(|s| serde_json::to_string(s).unwrap_or_default()).collect();
    format!("[{}]", items.join(", "))
}

/// Seconds since the epoch -> "%Y-%m-%dT%H:%M:%S+0000" (UTC; Python writes local time with its offset).
fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil from days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}+0000", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Build the conditioning in memory: text encoder first (then freed), then the VAE encoder per canvas
/// (then freed). `patch` = DiT patch size (transformer config).
pub fn build(paths: &CondPaths, req: &CondRequest, patch: [i32; 3], verbose: bool) -> Result<Conditioning> {
    let t0 = std::time::Instant::now();
    let mut images = vec![];
    for p in &req.images {
        let l = load_png_rgb(p)?;
        if verbose { eprintln!("[cond] {}: {}x{} mode {} exif-orientation {}", p.display(), l.image.width, l.image.height, l.mode, l.orientation); }
        images.push(l.image);
    }
    let anchors = default_anchors(images.len(), &req.anchors)?;
    if !images.is_empty() && req.canvases.is_empty() { bail!("--image needs at least one canvas HxW (keyframe latents depend on the canvas)"); }

    let te_dir = paths.te_dir();
    let (embeds, tags) = {
        let mut te = TextEncoder::new(&te_dir, &paths.checkpoint)?;
        te.verbose = verbose;
        if let Some(&(fh, fw)) = req.canvases.last() {
            let cap = (fh as i64) * (fw as i64);
            te.vision_max_pixels = Some(cap);
            if verbose && !images.is_empty() {
                let all_exact = images.iter().all(|im| im.width == fw as usize && im.height == fh as usize);
                if all_exact {
                    eprintln!("[cond] input image already matches video canvas {fw}x{fh} (skip resize)");
                } else {
                    eprintln!("[cond] vision max_pixels capped to video canvas {fw}x{fh} ({cap} px, Lanczos)");
                }
            }
        }
        te.encode(&req.prompt, &images)?
    };
    mlx_rs::memory::clear_cache().map_err(e)?;
    let t_text = t0.elapsed().as_secs_f64();

    let mut keyframes = BTreeMap::new();
    if !images.is_empty() {
        let enc = VideoEncoder::load(&paths.checkpoint.join("video_vae"))?;
        for (ci, &(h, w)) in req.canvases.iter().enumerate() {
            let prepared: Vec<RgbImage> = images.iter().enumerate()
                .map(|(i, im)| prepare_keyframe_image(im, h as usize, w as usize, i == 0)).collect();
            let rows = encode_keyframes(&enc, &prepared, patch, ci == 0 || req.fresh_vae_each_canvas)?;
            rows.eval().map_err(e)?;
            keyframes.insert((h, w), rows);
        }
        drop(enc);
        mlx_rs::memory::clear_cache().map_err(e)?;
    }

    // metadata, as dump_conditioning.py (non-strings json.dumps'ed)
    let ckpt = &paths.checkpoint;
    let te_cfg = te_dir.join("config.json");
    let mut meta = BTreeMap::new();
    meta.insert("prompt".into(), req.prompt.clone());
    meta.insert("encoder_id".into(), te_dir.display().to_string());
    meta.insert("encoder_config_sha256".into(), if te_cfg.exists() { crate::sha256::sha256_file(&te_cfg)? } else { String::new() });
    meta.insert("model_id".into(), paths.tr_dir().display().to_string());
    meta.insert("checkpoint_dir".into(), ckpt.display().to_string());
    meta.insert("text_encoder_layer".into(), TEXT_ENCODER_LAYER.to_string());
    meta.insert("num_text_tokens".into(), embeds.shape()[1].to_string());
    meta.insert("num_vision_rows".into(), tags.iter().filter(|&&t| t == TAG_VIDEO).count().to_string());
    meta.insert("num_keyframes".into(), images.len().to_string());
    meta.insert("keyframe_anchors".into(), json_str_list(&anchors));
    let mut shas = vec![];
    for p in &req.images { shas.push(crate::sha256::sha256_file(p)?); }
    meta.insert("image_sha256".into(), json_str_list(&shas));
    let cv: Vec<String> = req.canvases.iter().map(|(h, w)| format!("[{h}, {w}]")).collect();
    meta.insert("canvases".into(), format!("[{}]", cv.join(", ")));
    meta.insert("embeds_dtype".into(), "mlx.core.bfloat16".into());
    meta.insert("mlx_version".into(), "mlx-rs (MLX_SYS_PREBUILT)".into());
    meta.insert("producer".into(), "h3-rs-poc/src/cond_build.rs".into());
    if let Ok(vc) = crate::video_vae::VideoVaeConfig::load(&ckpt.join("video_vae")) {
        meta.insert("video_latent_channels".into(), vc.latent_channels.to_string());
        meta.insert("spatial_compression_ratio".into(), vc.spatial_ratio.to_string());
    }
    if let Ok(ac) = crate::audio_vae::AudioVaeConfig::load(&ckpt.join("audio_vae")) {
        meta.insert("audio_latent_channels".into(), ac.latent_channels.to_string());
        meta.insert("sample_rate".into(), ac.sampling_rate.to_string());
    }
    let (mut sv, mut sa) = (12.0f64, 3.0f64);
    if let Ok(s) = std::fs::read_to_string(ckpt.join("model_index.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
            let sh = &v["_minimax_h3"]["sigma_shift_scales"];
            if let Some(x) = sh["video"].as_f64() { sv = x; }
            if let Some(x) = sh["audio"].as_f64() { sa = x; }
        }
    }
    meta.insert("sigma_shift_video".into(), format!("{sv:?}"));
    meta.insert("sigma_shift_audio".into(), format!("{sa:?}"));
    meta.insert("created".into(), utc_stamp());
    meta.insert("format".into(), FORMAT.into());
    if verbose {
        eprintln!("[cond] text_embeds {:?}, tags {} (vision rows {}), keyframes {:?}, text encode {t_text:.1}s, total {:.1}s",
            embeds.shape(), tags.len(), meta["num_vision_rows"], req.canvases, t0.elapsed().as_secs_f64());
    }
    let n = tags.len() as i32;
    Ok(Conditioning { text_embeds: embeds, text_token_tags: Array::from_slice(&tags, &[n]), keyframe_latents: keyframes, meta })
}

/// write_cond: text_embeds (bf16), text_token_tags (int32), keyframe_latents.HxW (float32) + metadata.
pub fn save(path: &Path, c: &Conditioning) -> Result<()> {
    let mut items: Vec<(String, Array)> = vec![("text_embeds".into(), c.text_embeds.clone()),
        ("text_token_tags".into(), c.text_token_tags.as_dtype(Dtype::Int32).map_err(e)?)];
    for ((h, w), rows) in &c.keyframe_latents { items.push((format!("keyframe_latents.{h}x{w}"), rows.as_dtype(Dtype::Float32).map_err(e)?)); }
    mlx_rs::transforms::eval(items.iter().map(|(_, a)| a)).map_err(e)?;
    let md: HashMap<String, String> = c.meta.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    if let Some(parent) = path.parent() { if !parent.as_os_str().is_empty() && !parent.exists() { bail!("output directory {} does not exist", parent.display()); } }
    Array::save_safetensors(items.iter().map(|(k, a)| (k.as_str(), a)), &md, path).map_err(|x| anyhow!("save {}: {x:?}", path.display()))
}
