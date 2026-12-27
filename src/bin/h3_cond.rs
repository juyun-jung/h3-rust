//! h3-cond: write an h3-cond/1 conditioning file with the Rust condition encoder.
//!
//!   h3-cond --prompt "..." --out scene.h3cond.safetensors
//!   h3-cond --prompt-file prompt.txt --image first.png --canvas 416x736 --canvas 832x1472 --out scene.h3cond.safetensors
use anyhow::{anyhow, bail, Context, Result};
use h3_rust::cond_build::{build, parse_canvas, py_strip, save, CondPaths, CondRequest};
use std::path::PathBuf;

const USAGE: &str = "usage: h3-cond (--prompt TEXT | --prompt-file FILE) --out FILE.safetensors
  [--image KEYFRAME.png]... [--anchor first|last]... [--canvas HxW]... (repeat for pass 1 / pass 2; needed with --image)
  [-c|--checkpoint DIR (~/models/MiniMax-H3/FL2VA)] [-e|--text-encoder DIR (<ckpt>/text_encoder)]
  [-t|--transformer DIR (<ckpt>/transformer; only config.json is read: patch size)] [--cpu]
  [--dump FILE] (test only: named intermediates for python/cond_ref.py parity)
  keyframes: PNG only (EXIF orientation applied).";

fn expand(p: &str) -> PathBuf {
    if let Some(r) = p.strip_prefix("~/") { if let Ok(h) = std::env::var("HOME") { return PathBuf::from(h).join(r); } }
    PathBuf::from(p)
}

fn main() {
    if let Err(err) = run() { eprintln!("h3-cond error: {err:#}"); std::process::exit(2); }
}

fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let (mut prompt, mut prompt_file, mut out) = (None::<String>, None::<String>, None::<String>);
    let (mut ckpt, mut te, mut tr) = ("~/models/MiniMax-H3/FL2VA".to_string(), None::<String>, None::<String>);
    let (mut images, mut anchors, mut canvases) = (vec![], vec![], vec![]);
    let mut cpu = false;
    let mut dump = None::<String>;
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        if a == "--help" || a == "-h" { println!("{USAGE}"); return Ok(()); }
        if a == "--cpu" { cpu = true; i += 1; continue; }
        let known = matches!(a, "--prompt" | "--prompt-file" | "--out" | "-c" | "--checkpoint" | "-e" | "--text-encoder" | "-t" | "--transformer" | "--image" | "--anchor" | "--canvas" | "--dump");
        if !known { bail!("unknown argument {a}\n{USAGE}"); }
        let v = argv.get(i + 1).cloned().ok_or_else(|| anyhow!("{a} needs a value\n{USAGE}"))?;
        match a {
            "--prompt" => prompt = Some(v),
            "--prompt-file" => prompt_file = Some(v),
            "--out" => out = Some(v),
            "-c" | "--checkpoint" => ckpt = v,
            "-e" | "--text-encoder" => te = Some(v),
            "-t" | "--transformer" => tr = Some(v),
            "--image" => images.push(expand(&v)),
            "--anchor" => anchors.push(v),
            "--canvas" => canvases.push(parse_canvas(&v)?),
            "--dump" => dump = Some(v),
            _ => unreachable!(),
        }
        i += 2;
    }
    let out = out.ok_or_else(|| anyhow!("--out is required\n{USAGE}"))?;
    let out_path = expand(&out);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            bail!("output directory {} does not exist", parent.display());
        }
    }
    let prompt = match (prompt, prompt_file) {
        (Some(_), Some(_)) => bail!("--prompt and --prompt-file are mutually exclusive\n{USAGE}"),
        (Some(p), None) => p,
        (None, Some(f)) => py_strip(&std::fs::read_to_string(expand(&f)).with_context(|| format!("read {f}"))?).to_string(),
        (None, None) => bail!("--prompt or --prompt-file is required\n{USAGE}"),
    };
    if cpu { unsafe { let _ = mlx_rs::Device::set_default(&mlx_rs::Device::cpu()); } }
    let paths = CondPaths { checkpoint: expand(&ckpt), text_encoder: te.map(|s| expand(&s)), transformer: tr.map(|s| expand(&s)) };
    // DiT patch size from the transformer config (dump_conditioning.py: pipe._cfg('dit').patch_size)
    let cfg = h3_rust::config::DiTConfig::from_json(&paths.tr_dir().join("config.json"))
        .with_context(|| format!("{}/config.json", paths.tr_dir().display()))?;
    let req = CondRequest { prompt, images, anchors, canvases, fresh_vae_each_canvas: false };
    let t = std::time::Instant::now();
    if dump.is_some() { h3_rust::nnx::dump_enable(); }
    let cond = build(&paths, &req, cfg.patch_size, true)?;
    save(&out_path, &cond)?;
    if let Some(d) = &dump {
        h3_rust::nnx::dump_save(&expand(d), h3_rust::nnx::dump_take(), &Default::default())?;
        println!("saved dump {d}");
    }
    println!("wrote {out}: text_embeds {:?} bf16, tags {} (vision rows {}), keyframes {:?}, {:.1}s",
        cond.text_embeds.shape(), cond.meta["num_text_tokens"], cond.meta["num_vision_rows"],
        req.canvases.iter().map(|(h, w)| format!("{h}x{w}")).collect::<Vec<_>>(), t.elapsed().as_secs_f64());
    Ok(())
}
