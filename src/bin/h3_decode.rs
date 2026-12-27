//! h3-decode: MiniMax-H3 video + audio VAE decode in Rust (mlx-rs). Input = the repo's save_latents
//! format (what h3-gen / generate.py --save-latents write). Mirrors generate.py --decode-latents:
//! denormalize -> video VAE decode (tiled 256/64, temporal chunks) -> u8 frames, audio VAE -> waveform.
//!
//!   h3-decode LATENTS.safetensors [-c ~/models/MiniMax-H3/FL2VA] [--out decoded.safetensors]
//!       [--mp4 out.mp4] [--save-float] [--dump stages.safetensors] [--dump-tiles]
//!       [--no-video] [--no-audio] [--no-tiling] [--no-eval-tiles] [--eval-chunks] [--report r.json] [--cpu]
//! --out holds `frames` (F,H,W,3) u8, `waveform` (2,S) f32 (+ `video_float` (1,3,F,H,W) with --save-float).
//! --mp4 pipes the frames to ffmpeg exactly like media.save_mp4 (libx264 crf 18 yuv420p, aac 192k, .wav beside).
use anyhow::{anyhow, bail, Result};
use h3_rust::audio_vae::AudioDecoder;
use h3_rust::nnx::{self, gb, mem};
use h3_rust::video_vae::{to_uint8_frames, VideoDecoder};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }
fn expand(p: &str) -> PathBuf {
    if let Some(r) = p.strip_prefix("~/") { if let Ok(h) = std::env::var("HOME") { return PathBuf::from(h).join(r); } }
    PathBuf::from(p)
}
const USAGE: &str = "usage: h3-decode LATENTS.safetensors [-c CKPT] [--out FILE.safetensors] [--mp4 OUT.mp4] [--save-float]
  [--dump STAGES.safetensors] [--dump-tiles] [--no-video] [--no-audio] [--no-tiling] [--no-eval-tiles] [--eval-chunks]
  [--report FILE.json] [--cpu]";

fn main() { if let Err(err) = run() { eprintln!("h3-decode error: {err:#}"); std::process::exit(2); } }

fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let bool_flags = ["--save-float", "--dump-tiles", "--no-video", "--no-audio", "--no-tiling", "--no-eval-tiles", "--eval-chunks", "--cpu", "--help", "-h"];
    let val_flags = ["--checkpoint", "--out", "--mp4", "--dump", "--report"];
    let (mut kv, mut flags, mut pos) = (HashMap::new(), std::collections::HashSet::new(), vec![]);
    let mut i = 0;
    while i < argv.len() {
        let a = if argv[i] == "-c" { "--checkpoint".to_string() } else { argv[i].clone() };
        if bool_flags.contains(&a.as_str()) { flags.insert(a); i += 1; continue; }
        if a.starts_with('-') {
            if !val_flags.contains(&a.as_str()) { bail!("unknown argument {a}\n{USAGE}"); }
            if i + 1 >= argv.len() { bail!("{a} needs a value\n{USAGE}"); }
            kv.insert(a, argv[i + 1].clone()); i += 2; continue;
        }
        pos.push(a); i += 1;
    }
    if flags.contains("--help") || flags.contains("-h") { println!("{USAGE}"); return Ok(()); }
    if pos.len() != 1 { bail!("expected exactly one LATENTS.safetensors path\n{USAGE}"); }
    let want_video = !flags.contains("--no-video");
    let want_audio = !flags.contains("--no-audio");
    if kv.contains_key("--mp4") && !want_video { bail!("--mp4 cannot be used with --no-video"); }
    if flags.contains("--cpu") { unsafe { let _ = mlx_rs::Device::set_default(&mlx_rs::Device::cpu()); } }
    let ckpt = expand(kv.get("--checkpoint").map(String::as_str).unwrap_or("~/models/MiniMax-H3/FL2VA"));
    let lat_path = expand(&pos[0]);
    if kv.contains_key("--dump") { nnx::dump_enable(); }
    let t_all = Instant::now();
    let (mut lat, md) = Array::load_safetensors_with_metadata(&lat_path).map_err(|x| anyhow!("load {}: {x:?}", lat_path.display()))?;
    let meta: serde_json::Value = md.get("meta").and_then(|s| serde_json::from_str(s).ok()).unwrap_or(serde_json::json!({}));
    let fps = meta["fps"].as_i64().unwrap_or(24);
    let sample_rate = meta["sample_rate"].as_u64().unwrap_or(32000) as u32;
    let vlat = if want_video { Some(lat.remove("video_latent").ok_or_else(|| anyhow!("no video_latent"))?) } else { None };
    let alat = if want_audio { Some(lat.remove("audio_latent").ok_or_else(|| anyhow!("no audio_latent"))?) } else { None };
    drop(lat);
    println!("latents: {} video {:?} audio {:?} fps {fps} sr {sample_rate}",
        lat_path.display(), vlat.as_ref().map(|a| a.shape()), alat.as_ref().map(|a| a.shape()));
    let mut report = serde_json::Map::new();
    let mut outputs: Vec<(String, Array)> = vec![];
    let mut frames_u8: Option<Array> = None;
    let mut wave: Option<Array> = None;

    if let Some(vlat) = vlat {
        mlx_rs::memory::reset_peak_memory().ok();
        let t = Instant::now();
        let mut dec = VideoDecoder::load(&ckpt.join("video_vae"))?;
        dec.tiling.use_tiling = !flags.contains("--no-tiling");
        dec.tiling.eval_tiles = !flags.contains("--no-eval-tiles");
        dec.tiling.eval_chunks = flags.contains("--eval-chunks");
        dec.set_dump_tiles(flags.contains("--dump-tiles"));
        let t_load = t.elapsed().as_secs_f64();
        let peak_load = mem().1;
        let t = Instant::now();
        let frames = if flags.contains("--save-float") {
            let video = dec.decode_normalized(&vlat)?;
            video.eval().map_err(e)?;
            let f = to_uint8_frames(&video)?;
            f.eval().map_err(e)?;
            outputs.push(("video_float".into(), video));
            f
        } else {
            dec.decode_normalized_u8(&vlat)?
        };
        let t_dec = t.elapsed().as_secs_f64();
        let (_, peak, _) = mem();
        println!("RUST video VAE ({:?}): load {t_load:.1}s decode {t_dec:.1}s -> {:?} | mlx peak {:.2} GB (after load {:.2} GB)", dec.dtype, frames.shape(), gb(peak), gb(peak_load));
        report.insert("video".into(), serde_json::json!({"load_s": t_load, "decode_s": t_dec, "mlx_peak_bytes": peak, "mlx_peak_after_load_bytes": peak_load, "frames_shape": frames.shape()}));
        outputs.push(("frames".into(), frames.clone()));
        frames_u8 = Some(frames);
        drop(dec); drop(vlat);
        mlx_rs::memory::clear_cache().ok();
    }
    if let Some(alat) = alat {
        mlx_rs::memory::reset_peak_memory().ok();
        let t = Instant::now();
        let dec = AudioDecoder::load(&ckpt.join("audio_vae"))?;
        let t_load = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let w = dec.decode_normalized(&alat)?;
        w.eval().map_err(e)?;
        let t_dec = t.elapsed().as_secs_f64();
        let (_, peak, _) = mem();
        println!("RUST audio VAE: load {t_load:.1}s decode {t_dec:.1}s -> {:?} | mlx peak {:.2} GB", w.shape(), gb(peak));
        report.insert("audio".into(), serde_json::json!({"load_s": t_load, "decode_s": t_dec, "mlx_peak_bytes": peak, "shape": w.shape(), "filter_taps": dec.filter_taps}));
        outputs.push(("waveform".into(), w.clone()));
        if nnx::dump_on() { nnx::rec("audio.filter", &Array::from_slice(&dec.filter_taps, &[dec.filter_taps.len() as i32])); }
        wave = Some(w);
    }
    if let Some(o) = kv.get("--out") {
        let o = expand(o);
        if let Some(p) = o.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        mlx_rs::transforms::eval(outputs.iter().map(|(_, a)| a)).map_err(e)?;
        let m: HashMap<String, String> = [("producer".to_string(), "h3-decode (rust)".to_string())].into();
        Array::save_safetensors(outputs.iter().map(|(k, a)| (k.as_str(), a)), &m, &o).map_err(|x| anyhow!("save: {x:?}"))?;
        println!("saved {}", o.display());
    }
    if let Some(d) = kv.get("--dump") {
        let dp = expand(d);
        if let Some(p) = dp.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        let items = nnx::dump_take();
        let n = items.len();
        nnx::dump_save(&dp, items, &HashMap::new())?;
        println!("dumped {n} stages -> {d}");
    }
    if let Some(mp4) = kv.get("--mp4") {
        let mp4 = expand(mp4);
        if let Some(p) = mp4.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        let frames = frames_u8.as_ref().ok_or_else(|| anyhow!("--mp4 needs the video"))?;
        h3_rust::media::write_mp4(&mp4, frames, wave.as_ref(), fps, sample_rate)?;
        println!("wrote {}", mp4.display());
    }
    println!("RUST total {:.1}s", t_all.elapsed().as_secs_f64());
    if let Some(r) = kv.get("--report") {
        let rp = expand(r);
        if let Some(p) = rp.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; } }
        std::fs::write(&rp, serde_json::to_string_pretty(&serde_json::Value::Object(report))?)?;
    }
    Ok(())
}
