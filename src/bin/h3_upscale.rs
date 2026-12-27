//! h3-upscale: MiniMax-H3 latent upscale in Rust (mlx-rs), as generate_two_pass between the passes:
//! size = (T, refine_height / 16, refine_width / 16), upscaler(video_lat, size, dtype, tier).
//!
//!   h3-upscale LATENTS.safetensors --height 832 --width 1472 [--upscaler PATH|trilinear] [--dtype float16]
//!       [--tier 1] [-c CKPT] [--out up.safetensors] [--dump stages.safetensors] [--report r.json] [--cpu]
//! Output: `video_latent` (1,24,T,H',W') f32 (+ the input `audio_latent` passed through) in save_latents format.
use anyhow::{anyhow, bail, Result};
use h3_rust::nnx::{self, gb, mem};
use h3_rust::upscaler::{trilinear_resize, Upscaler};
use h3_rust::video_vae::VideoVaeConfig;
use mlx_rs::{Array, Dtype};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }
fn expand(p: &str) -> PathBuf {
    if let Some(r) = p.strip_prefix("~/") { if let Ok(h) = std::env::var("HOME") { return PathBuf::from(h).join(r); } }
    PathBuf::from(p)
}
const USAGE: &str = "usage: h3-upscale LATENTS.safetensors --height H --width W [--upscaler PATH|trilinear] [--dtype float16|bfloat16|float32]
  [--tier 1] [-c CKPT] [--out up.safetensors] [--dump STAGES.safetensors] [--report FILE.json] [--cpu]
  default --upscaler: <checkpoint>/Upscaler/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors";

fn main() { if let Err(err) = run() { eprintln!("h3-upscale error: {err:#}"); std::process::exit(2); } }

fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let val_flags = ["--checkpoint", "--height", "--width", "--upscaler", "--dtype", "--tier", "--out", "--dump", "--report"];
    let (mut kv, mut flags, mut pos) = (HashMap::new(), std::collections::HashSet::new(), vec![]);
    let mut i = 0;
    while i < argv.len() {
        let a = if argv[i] == "-c" { "--checkpoint".to_string() } else { argv[i].clone() };
        if ["--cpu", "--help", "-h"].contains(&a.as_str()) { flags.insert(a); i += 1; continue; }
        if a.starts_with('-') {
            if !val_flags.contains(&a.as_str()) { bail!("unknown argument {a}\n{USAGE}"); }
            if i + 1 >= argv.len() { bail!("{a} needs a value\n{USAGE}"); }
            kv.insert(a, argv[i + 1].clone()); i += 2; continue;
        }
        pos.push(a); i += 1;
    }
    if flags.contains("--help") || flags.contains("-h") { println!("{USAGE}"); return Ok(()); }
    if pos.len() != 1 || !kv.contains_key("--height") || !kv.contains_key("--width") {
        bail!("expected LATENTS.safetensors, --height, and --width\n{USAGE}");
    }
    if flags.contains("--cpu") { unsafe { let _ = mlx_rs::Device::set_default(&mlx_rs::Device::cpu()); } }
    let ckpt = expand(kv.get("--checkpoint").map(String::as_str).unwrap_or("~/models/MiniMax-H3/FL2VA"));
    let vcfg = VideoVaeConfig::load(&ckpt.join("video_vae"))?;
    let (h, w): (i32, i32) = (kv["--height"].parse()?, kv["--width"].parse()?);
    let r = vcfg.spatial_ratio;
    if h <= 0 || w <= 0 || h % r != 0 || w % r != 0 {
        bail!("--height and --width must be positive multiples of {r}, got {h}x{w}");
    }
    let dtype = match kv.get("--dtype").map(String::as_str).unwrap_or("float16") {
        "float16" => Dtype::Float16, "bfloat16" => Dtype::Bfloat16, "float32" => Dtype::Float32, x => bail!("bad --dtype {x}") };
    let tier: i32 = kv.get("--tier").map(|s| s.parse()).transpose()?.unwrap_or(1);
    if kv.contains_key("--dump") { nnx::dump_enable(); }
    let lat_path = expand(&pos[0]);
    let (lat, md) = Array::load_safetensors_with_metadata(&lat_path).map_err(|x| anyhow!("load {}: {x:?}", lat_path.display()))?;
    let v = lat.get("video_latent").ok_or_else(|| anyhow!("no video_latent"))?.clone();
    if v.ndim() != 5 { bail!("video_latent must be 5D (B, C, T, H, W), got {:?}", v.shape()); }
    let size = [v.shape()[2], h / r, w / r];
    let spec = kv.get("--upscaler").cloned().unwrap_or_else(|| "3d".into());
    mlx_rs::memory::reset_peak_memory().ok();
    let t = Instant::now();
    let (up, kind, t_load) = if ["trilinear", "none", "off"].contains(&spec.as_str()) {
        let x = trilinear_resize(&v.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?, size)?;
        (x.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)?, "trilinear".to_string(), 0.0)
    } else {
        let up_path = match spec.as_str() {
            "3d" | "auto" => ckpt.join("Upscaler/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"),
            "2d" => ckpt.join("Upscaler/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"),
            _ => expand(&spec),
        };
        let m = Upscaler::load(&up_path, &vcfg.latents_mean, &vcfg.latents_std, dtype)?;
        let t_load = t.elapsed().as_secs_f64();
        let out = m.forward(&v, size, tier)?;
        (out, m.label().to_string(), t_load)
    };
    up.eval().map_err(e)?;
    let t_run = t.elapsed().as_secs_f64() - t_load;
    let peak = mem().1;
    println!("RUST upscale ({kind}, {:?}): latent {:?} -> {:?} load {t_load:.2}s run {t_run:.2}s | mlx peak {:.2} GB", dtype, v.shape(), up.shape(), gb(peak));
    if let Some(o) = kv.get("--out") {
        let o = expand(o);
        if let Some(p) = o.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        let mut arrays: Vec<(&str, Array)> = vec![("video_latent", up.as_dtype(Dtype::Float32).map_err(e)?)];
        if let Some(a) = lat.get("audio_latent") { arrays.push(("audio_latent", a.clone())); }
        let mut meta: serde_json::Value = md.get("meta").and_then(|s| serde_json::from_str(s).ok()).unwrap_or(serde_json::json!({}));
        meta["height"] = serde_json::json!(h); meta["width"] = serde_json::json!(w); meta["stage"] = serde_json::json!("upscaled");
        let m: HashMap<String, String> = [("meta".to_string(), meta.to_string())].into();
        Array::save_safetensors(arrays.iter().map(|(k, a)| (*k, a)), &m, &o).map_err(|x| anyhow!("save: {x:?}"))?;
        println!("saved {}", o.display());
    }
    if let Some(d) = kv.get("--dump") {
        let dp = expand(d);
        if let Some(p) = dp.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        let items = nnx::dump_take(); let n = items.len();
        nnx::dump_save(&dp, items, &HashMap::new())?;
        println!("dumped {n} stages -> {d}");
    }
    if let Some(rp) = kv.get("--report") {
        let rp = expand(rp);
        if let Some(p) = rp.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        std::fs::write(&rp, serde_json::to_string_pretty(&serde_json::json!({"kind": kind, "dtype": format!("{dtype:?}"), "load_s": t_load, "run_s": t_run, "mlx_peak_bytes": peak, "out_shape": up.shape()}))?)?;
    }
    Ok(())
}
