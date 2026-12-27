//! h3-gen: MiniMax-H3 DiT generation in Rust from an h3-cond/1 file -> final latents
//! (repo save_latents format; decode with python/decode_latents.py).
//! Without --cond, --prompt / --prompt-file (+ --image PNG) runs the Rust condition encoder first
//! (src/cond_build.rs), frees it, then runs the DiT: prompt -> video in one run.
//!
//!   h3-gen --cond cond.safetensors --transformer ~/models/MiniMax-H3/FL2VA/transformer \
//!          --height 416 --width 736 --duration 5 --steps 9 --seed 0 --sampler euler --out lat.safetensors
//!
//! Defaults mirror scripts/generate.py --low-ram: streamed blocks (only the shard(s) holding block i
//! are opened), set_cache_limit(0) + clear_cache per block, one compiled block graph, bf16
//! ModulationCache, adaln dropped after the cache is built.
//! --parity FIXTURE: compare layout / schedule / noise / step-0 forward / step-0 update against
//! python/real_forward_fixture.py output and exit.
use anyhow::{anyhow, bail, ensure, Context, Result};
use h3_rust::cond::Conditioning;
use h3_rust::compare::compare;
use h3_rust::dit::StreamOpts;
use h3_rust::pipeline::*;
use h3_rust::weights::Weights;
use mlx_rs::{memory, Array, Dtype};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }
fn gb(b: usize) -> f64 { b as f64 / (1u64 << 30) as f64 }
fn expand(p: &str) -> PathBuf {
    if let Some(r) = p.strip_prefix("~/") { if let Ok(h) = std::env::var("HOME") { return PathBuf::from(h).join(r); } }
    PathBuf::from(p)
}

const USAGE: &str = "usage: h3-gen --cond FILE [--transformer DIR] [--checkpoint DIR] [--height 768] [--width 1344]
  or (one run, Rust condition encoder; defaults to ./prompt.txt or <h3-rust>/prompt.txt): h3-gen [--prompt TEXT | --prompt-file FILE]
     [--image KEYFRAME.png]... [--anchor first|last]... [--text-encoder DIR] [--save-cond FILE] (same other options)
     keyframes are PNG only; latents are encoded for the pass-1 canvas (and the pass-2 canvas with --refine)
  [--duration 5] [--steps 9] [--seed RANDOM] [--sampler euler|lcm] [--scheduler simple|linear_quadratic]
  [-o|--out OUT.mp4] [--out-dir DIR (uncompressed PNGs + audio.wav)] [--out-latent FILE.safetensors]
  [--noise-from FILE] [--parity FIXTURE] [--resident] [--no-compile]
  [--prefetch] [--keep-cache] [--cpu] [--report FILE.json]
  two-pass refine (generate.py --refine semantics; all off by default):
  [--refine] [--refine-steps 3] [--refine-strength 0.3] [--refine-scale 2.0] [--refine-height H --refine-width W]
  [--upscaler 3d|2d|trilinear|PATH] (--upscale X = --upscaler X + --refine) [--upscaler-dtype float16] [--upscaler-tier 1]
  [--refine-audio] [--refine-sampler S] [--refine-scheduler simple] [--save-pass1 FILE (pass-1 latents + upscaled)]
     with --refine, --height/--width is the FINAL canvas; pass 1 = final / scale snapped to 32
  LoRA (off by default; lora.py runtime residual, not merged; works on q8 + --low-ram):
  [--lora PATH[:STRENGTH]]... (repeatable, both passes) [--refine-lora PATH[:S]]... (pass-2 list) [--refine-no-lora]
     LoRA terms are inputs of the compiled block (default --lora-compile pad: one trace for all blocks;
     shape: exact ranks, one trace per distinct rank set); --lora-no-compile = old eager blocks
  VSA (Video Sparse Attention; vsa.py / 10Eros-Max to_gate_compress; off by default):
  [--vsa] (reference gather+SDPA) [--vsaf|-vsaf] (Metal SIMD MMA backend) [--refine-vsa] (implies --refine; pass 1 dense, pass 2 VSA)
  [--vsa-keep 0.10] [--vsa-backend reference|simd] [--vsa-query-chunk N]
  Sol-Attn (sol_attn.py; off by default, generate.py flag names/defaults):
  [--sol-tau1[=TAUS]] stage 1 / the only pass; [--sol-tau2[=TAUS]] refine stage 2 (needs --refine)
     no value = 1.0 every step; TAUS = comma list in step order (last repeats; dense/-inf = dense
     step; use --sol-tau1=-inf,...), or auto | conservative | balanced | aggressive
  [--vsa-dense-blocks 0,1] [--vsa-min-tokens 12288]
     Sol blocks are compiled by default (geometry + tau as inputs of the compiled block, LoRA pad too);
     --sol-no-compile = eager Sol blocks (the repo's path: _compiled_if_safe -> eager)
  per-step preview (generate.py make_preview_callback; off by default, any --preview-* / --tiny-vae turns it on):
  [--preview] [--preview-every N (1; last step always)] [--preview-dir DIR (./preview; latest.png overwritten)]
  [--preview-anim (half-res animated .webp of all frames)] [--tiny-vae auto|PATH (taeh3.safetensors)]
  decode (on by default unless only --out-latent is given):
  [--decode] [-o|--out OUT.mp4] [--out-dir DIR] [--decoded-out FILE.safetensors] [--decode-report FILE.json]
     DiT + adaLN cache are freed before the VAEs; --out / --out-dir / --decoded-out imply --decode
  diagnostics (mac_diag_forward.sh): --diag-ref PY.json [--diag-tensors PY_STAGES.safetensors]
  [--diag-out RUST.json] [--block-stages K] [--stop-after-block K] [--no-fp32-upcast]";

fn random_seed() -> u64 {
    use std::io::Read;
    let mut buf = [0u8; 4];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        if f.read_exact(&mut buf).is_ok() {
            return u32::from_ne_bytes(buf) as u64;
        }
    }
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = t ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) & 0xFFFF_FFFF
}

fn ensure_parent_dir(p: &std::path::Path) -> Result<()> {
    if let Some(d) = p.parent() {
        if !d.as_os_str().is_empty() { std::fs::create_dir_all(d).with_context(|| format!("mkdir {}", d.display()))?; }
    }
    Ok(())
}

/// One-run mode: build the conditioning with the Rust encoders (text, then video VAE encoder for the
/// pass-1 canvas and, with refine, the pass-2 canvas, like generate_two_pass), free them, optionally save it.
#[allow(clippy::too_many_arguments)]
fn one_run_cond(kv: &HashMap<String, String>, images: &[String], anchors: &[String], ckpt: &std::path::Path, tdir: &std::path::Path,
                cfg0: &h3_rust::config::DiTConfig, p: &GenParams, refine_on: bool) -> Result<Conditioning> {
    use h3_rust::cond_build::{build, py_strip, save, CondPaths, CondRequest};
    let prompt = match (kv.get("--prompt"), kv.get("--prompt-file")) {
        (Some(_), Some(_)) => bail!("--prompt and --prompt-file are mutually exclusive"),
        (Some(t), None) => t.clone(),
        (None, Some(f)) => py_strip(&std::fs::read_to_string(expand(f)).with_context(|| format!("read {f}"))?).to_string(),
        (None, None) => bail!("--prompt or --prompt-file is required"),
    };
    if let Some(f) = kv.get("--save-cond") { ensure_parent_dir(&expand(f))?; }
    // canvases: same arithmetic as the refine block below (pass 1 = final / scale snapped to 32)
    let mut canvases = vec![];
    if refine_on {
        let scale: f64 = kv.get("--refine-scale").map(|s| s.as_str()).unwrap_or("2.0").parse()?;
        if !scale.is_finite() || scale <= 0.0 { bail!("--refine-scale must be finite and > 0, got {scale}"); }
        let h2: i32 = match kv.get("--refine-height") { Some(h) => h.parse()?, None => p.height };
        let w2: i32 = match kv.get("--refine-width") { Some(w) => w.parse()?, None => p.width };
        let snap = |v: i32| -> i32 { (h3_rust::geometry::py_round(v as f64 / scale / 32.0) as i32 * 32).max(32) };
        canvases.push((snap(h2), snap(w2)));
        if !canvases.contains(&(h2, w2)) { canvases.push((h2, w2)); }
    } else {
        canvases.push((p.height, p.width));
    }
    for &(h, w) in &canvases {
        if h <= 0 || w <= 0 || h % 32 != 0 || w % 32 != 0 {
            bail!("canvas {h}x{w}: height/width must be positive multiples of 32");
        }
    }
    let req = CondRequest {
        prompt,
        images: images.iter().map(|s| expand(s)).collect(),
        anchors: anchors.to_vec(),
        canvases: if images.is_empty() { vec![] } else { canvases },
        fresh_vae_each_canvas: true, // generate.py (sequential offload) reloads the VAE per pass
    };
    let paths = CondPaths { checkpoint: ckpt.to_path_buf(), text_encoder: kv.get("--text-encoder").map(|s| expand(s)), transformer: Some(tdir.to_path_buf()) };
    println!("one-run: encoding the conditioning in Rust: {} keyframe(s), canvases {:?}", req.images.len(), req.canvases);
    let t = Instant::now();
    let cond = build(&paths, &req, cfg0.patch_size, true)?;
    let s = cond.text_embeds.shape();
    ensure!(s.len() == 3 && s[2] == cfg0.text_dim, "text_embeds dim {:?} != DiT text_dim {}", s, cfg0.text_dim);
    println!("one-run: conditioning ready in {:.1}s ({} text rows)", t.elapsed().as_secs_f64(), s[1]);
    if let Some(f) = kv.get("--save-cond") {
        save(&expand(f), &cond)?;
        println!("one-run: saved conditioning to {f}");
    }
    memory::clear_cache().map_err(e)?;
    Ok(cond)
}

fn main() {
    if let Err(err) = run() { eprintln!("h3-gen error: {err:#}"); std::process::exit(2); }
}

fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut kv: HashMap<String, String> = HashMap::new();
    let mut flags = std::collections::HashSet::new();
    let mut i = 0;
    let bool_flags = ["--resident", "--no-compile", "--prefetch", "--keep-cache", "--cpu", "--help", "-h", "--no-fp32-upcast",
        "--refine", "--refine-audio", "--refine-vsa", "--vsa", "--vsaf", "--decode", "--refine-no-lora", "--lora-no-compile", "--sol-no-compile", "--preview", "--preview-anim"];
    let val_flags = [
        "--cond", "--prompt", "--prompt-file", "--save-cond", "--text-encoder",
        "--checkpoint", "--transformer", "--height", "--width", "--duration", "--steps", "--seed", "--sampler", "--scheduler",
        "--noise-from", "--out", "--out-dir", "--out-latent", "--report",
        "--refine-scale", "--refine-height", "--refine-width", "--refine-steps", "--refine-sampler", "--refine-scheduler", "--refine-strength", "--save-pass1",
        "--upscale", "--upscaler", "--upscaler-dtype", "--upscaler-tier",
        "--lora-compile", "--vsa-dense-blocks", "--vsa-min-tokens", "--vsa-keep", "--vsa-backend", "--vsa-query-chunk",
        "--tiny-vae", "--preview-dir", "--preview-every",
        "--decoded-out", "--decode-report", "--parity",
        "--diag-ref", "--diag-tensors", "--diag-out", "--block-stages", "--stop-after-block",
    ];
    let mut lora_specs: Vec<String> = vec![];
    let mut refine_lora_specs: Vec<String> = vec![];
    let mut sol_tau1: Option<String> = None;
    let mut sol_tau2: Option<String> = None;
    let mut image_specs: Vec<String> = vec![];
    let mut anchor_specs: Vec<String> = vec![];
    while i < argv.len() {
        // argparse nargs="?" const="1.0": --sol-tauN, --sol-tauN=V, or --sol-tauN V (V not option-like)
        if let Some(rest) = argv[i].strip_prefix("--sol-tau1").or_else(|| argv[i].strip_prefix("--sol-tau2")) {
            let two = argv[i].starts_with("--sol-tau2");
            let val = if let Some(v) = rest.strip_prefix('=') { i += 1; v.to_string() }
                else if rest.is_empty() {
                    let nxt = argv.get(i + 1);
                    let optlike = |x: &str| x.starts_with('-') && x.parse::<f64>().is_err();
                    match nxt { Some(x) if !optlike(x) => { i += 2; x.clone() } _ => { i += 1; "1.0".to_string() } }
                } else { bail!("bad argument {}\n{USAGE}", argv[i]) };
            if two { sol_tau2 = Some(val) } else { sol_tau1 = Some(val) }
            continue;
        }
        let a = &match argv[i].as_str() { "-c" => "--checkpoint".to_string(), "-t" => "--transformer".to_string(), "-o" => "--out".to_string(), "-vsaf" => "--vsaf".to_string(), x => x.to_string() };
        if bool_flags.contains(&a.as_str()) { flags.insert(a.clone()); i += 1; continue; }
        if a == "--image" || a == "--anchor" {
            if i + 1 >= argv.len() { bail!("{a} needs a value\n{USAGE}"); }
            if a == "--image" { image_specs.push(argv[i + 1].clone()) } else { anchor_specs.push(argv[i + 1].clone()) }
            i += 2; continue;
        }
        if a == "--lora" || a == "--refine-lora" {
            if i + 1 >= argv.len() { bail!("{a} needs a value\n{USAGE}"); }
            if a == "--lora" { lora_specs.push(argv[i + 1].clone()) } else { refine_lora_specs.push(argv[i + 1].clone()) }
            i += 2; continue;
        }
        if !val_flags.contains(&a.as_str()) { bail!("unknown argument {a}\n{USAGE}"); }
        if i + 1 >= argv.len() { bail!("{a} needs a value\n{USAGE}"); }
        kv.insert(a.clone(), argv[i + 1].clone()); i += 2;
    }
    if flags.contains("--help") || flags.contains("-h") { println!("{USAGE}"); return Ok(()); }
    if !kv.contains_key("--cond") && !kv.contains_key("--prompt") && !kv.contains_key("--prompt-file") {
        let cwd_p = PathBuf::from("./prompt.txt");
        let exe_p = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).map(|r| r.join("prompt.txt")));
        if let Some(pf) = [Some(cwd_p), exe_p].into_iter().flatten().find(|p| p.is_file()) {
            println!("h3-gen: loaded prompt from {}", pf.display());
            kv.insert("--prompt-file".into(), pf.display().to_string());
        }
    }
    let one_run = !kv.contains_key("--cond") && (kv.contains_key("--prompt") || kv.contains_key("--prompt-file"));
    if !kv.contains_key("--cond") && !one_run { bail!("--cond or (--prompt / --prompt-file) is required\n{USAGE}"); }
    if kv.contains_key("--cond") && (kv.contains_key("--prompt") || kv.contains_key("--prompt-file") || !image_specs.is_empty() || !anchor_specs.is_empty() || kv.contains_key("--save-cond")) {
        eprintln!("note: --cond given; --prompt / --prompt-file / --image / --anchor / --save-cond are ignored (the file already holds the conditioning)");
    }
    if flags.contains("--cpu") { unsafe { let _ = mlx_rs::Device::set_default(&mlx_rs::Device::cpu()); } }
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let ckpt = expand(&get("--checkpoint", "~/models/MiniMax-H3/FL2VA"));
    let tdir = kv.get("--transformer").map(|s| expand(s)).unwrap_or_else(|| ckpt.join("transformer"));
    let (seed, seed_random) = match kv.get("--seed") {
        Some(s) => (s.parse::<u64>()?, false),
        None => (random_seed(), true),
    };
    let p = GenParams {
        height: get("--height", "768").parse()?, width: get("--width", "1344").parse()?,
        duration: get("--duration", "5").parse()?, steps: get("--steps", "9").parse()?,
        seed, sampler: get("--sampler", "euler"), scheduler: get("--scheduler", "simple"),
    };
    println!("seed: {}{}", p.seed, if seed_random { " (random)" } else { "" });
    let low_ram = !flags.contains("--resident");
    let opts = StreamOpts { prefetch: flags.contains("--prefetch"), compile: !flags.contains("--no-compile"), clear_cache: !flags.contains("--keep-cache") };
    let t_all = Instant::now();

    let (cfg0, _, _) = transformer_config(&tdir)?;
    // ---- two-pass refine (generate.py: --height/--width = final canvas, pass 1 = final / scale) ----
    let refine_vsa = flags.contains("--refine-vsa");
    let refine_on = flags.contains("--refine") || refine_vsa || kv.contains_key("--upscale") || ["--refine-steps", "--refine-strength", "--refine-scale", "--refine-height", "--refine-width"].iter().any(|k| kv.contains_key(*k)) || flags.contains("--refine-audio");
    let cond = if !one_run {
        let cond_path = expand(&kv["--cond"]);
        Conditioning::load(&cond_path, Some(cfg0.text_dim)).with_context(|| format!("cond {}", cond_path.display()))?
    } else {
        one_run_cond(&kv, &image_specs, &anchor_specs, &ckpt, &tdir, &cfg0, &p, refine_on)?
    };
    let g = ModelGeom::resolve(&cond, &cfg0, Some(&ckpt));
    let noise = match kv.get("--noise-from") { Some(f) => NoiseSource::File(Weights::load_files(&[expand(f)])?), None => NoiseSource::Seeded };
    let mut p = p;
    let mut refine: Option<(GenParams, f64)> = None;
    let mut extra: Vec<f32> = vec![];
    if refine_on {
        if matches!(noise, NoiseSource::File(_)) { bail!("--noise-from is single-pass only (pass 2 re-seeds like the repo)"); }
        let scale: f64 = get("--refine-scale", "2.0").parse()?;
        if !scale.is_finite() || scale <= 0.0 { bail!("--refine-scale must be finite and > 0, got {scale}"); }
        let h2: i32 = match kv.get("--refine-height") { Some(h) => h.parse()?, None => p.height };
        let w2: i32 = match kv.get("--refine-width") { Some(w) => w.parse()?, None => p.width };
        if h2 <= 0 || w2 <= 0 || h2 % 32 != 0 || w2 % 32 != 0 {
            bail!("refine height/width must be positive multiples of 32, got {h2}x{w2}");
        }
        let snap = |v: i32| -> i32 { (h3_rust::geometry::py_round(v as f64 / scale / 32.0) as i32 * 32).max(32) };
        p.height = snap(h2); p.width = snap(w2);
        let p2 = GenParams {
            height: h2, width: w2, duration: p.duration, steps: get("--refine-steps", "3").parse()?, seed: p.seed,
            sampler: kv.get("--refine-sampler").cloned().unwrap_or_else(|| p.sampler.clone()),
            scheduler: get("--refine-scheduler", "simple"),
        };
        let strength: f64 = get("--refine-strength", "0.3").parse()?;
        let (v1, a1) = pass_schedules(&g, &p, None)?;
        let (v2, a2) = pass_schedules(&g, &p2, Some(strength))?;
        extra = h3_rust::geometry::timestep_values(&v1.timesteps, &a1.timesteps);
        extra.extend(h3_rust::geometry::timestep_values(&v2.timesteps, &a2.timesteps));
        extra.sort_by(|a, b| a.partial_cmp(b).unwrap()); extra.dedup();
        println!("two-pass refine: pass 1 {}x{} {} steps -> upscale -> pass 2 {}x{} {} steps strength {strength} ({} / {})",
            p.width, p.height, p.steps, w2, h2, p2.steps, p2.sampler, p2.scheduler);
        refine = Some((p2, strength));
    }
    // generate.py refine_lora_cli_message + loras_for_passes
    if !refine_lora_specs.is_empty() && refine.is_none() { bail!("--refine-lora requires --refine (or another --refine-* flag that enables two-pass refine)"); }
    let refine_no_lora = flags.contains("--refine-no-lora");
    if refine_no_lora {
        if !refine_lora_specs.is_empty() { bail!("--refine-no-lora cannot be combined with --refine-lora"); }
        if refine.is_none() { bail!("--refine-no-lora requires --refine (or another --refine-* flag that enables two-pass refine)"); }
        if lora_specs.is_empty() { bail!("--refine-no-lora requires --lora"); }
    }
    let loras: Vec<(String, f64)> = lora_specs.iter().map(|x| h3_rust::lora::parse_spec(x)).collect::<Result<_>>()?;
    let refine_loras: Option<Vec<(String, f64)>> = if refine_lora_specs.is_empty() { None } else {
        Some(refine_lora_specs.iter().map(|x| h3_rust::lora::parse_spec(x)).collect::<Result<_>>()?) };
    let stage2_loras: Vec<(String, f64)> = if refine_no_lora { vec![] } else { refine_loras.clone().unwrap_or_else(|| loras.clone()) };
    let mut lora1 = if loras.is_empty() { None } else {
        let t = Instant::now();
        let s = h3_rust::lora::LoraSet::load(&loras)?;
        println!("LoRA files: {} terms loaded in {:.1}s", s.n_terms, t.elapsed().as_secs_f64());
        Some(s)
    };
    // generate.py: --sol-tau2 requires --refine; Sol/VSA conflict checks + per-stage configs
    let vsa_flag = flags.contains("--vsa") || flags.contains("--vsaf");
    if sol_tau1.is_some() && (vsa_flag || refine_vsa) {
        bail!("--sol-tau1 cannot be combined with --vsa, --vsaf, or --refine-vsa (same-pass conflict)");
    }
    if sol_tau2.is_some() && refine_vsa {
        bail!("--sol-tau2 cannot be combined with --refine-vsa (both target pass 2)");
    }
    if sol_tau2.is_some() && refine.is_none() { bail!("--sol-tau2 requires --refine (or another --refine-* flag that enables two-pass refine)"); }
    let dense_blocks = get("--vsa-dense-blocks", h3_rust::sol::DEFAULT_DENSE_BLOCKS);
    let min_tokens: usize = get("--vsa-min-tokens", &h3_rust::sol::MIN_TOKENS.to_string()).parse()?;
    let sol1 = sol_tau1.as_deref().map(|v| h3_rust::sol::SolConfig::from_cli(v, "--sol-tau1", &dense_blocks, min_tokens)).transpose()?;
    let sol2 = sol_tau2.as_deref().map(|v| h3_rust::sol::SolConfig::from_cli(v, "--sol-tau2", &dense_blocks, min_tokens)).transpose()?;
    let vsa_cfg = if vsa_flag || refine_vsa {
        let keep: f64 = get("--vsa-keep", &h3_rust::vsa::DEFAULT_VSA_KEEP.to_string()).parse()?;
        let backend = match kv.get("--vsa-backend") {
            Some(b) => h3_rust::vsa::VsaBackend::parse(b)?,
            None if flags.contains("--vsaf") => h3_rust::vsa::VsaBackend::Simd,
            None => h3_rust::vsa::VsaBackend::Reference,
        };
        let mut cfg = h3_rust::vsa::VsaConfig::new(keep, h3_rust::sol::parse_dense_blocks(&dense_blocks), min_tokens, backend)?;
        if let Some(qc) = kv.get("--vsa-query-chunk") {
            let v: usize = qc.parse()?;
            if v == 0 { bail!("--vsa-query-chunk must be >= 1"); }
            cfg.query_chunk = Some(v);
        }
        Some(cfg)
    } else { None };
    let (vsa1, vsa2) = if sol2.is_some() {
        (vsa_cfg.clone(), None)
    } else if refine_vsa {
        (None, vsa_cfg.clone())
    } else {
        (vsa_cfg.clone(), vsa_cfg.clone())
    };
    if refine.is_some() && (sol1.is_some() || sol2.is_some()) {
        let t = |c: &Option<h3_rust::sol::SolConfig>| c.as_ref().map(|c| c.describe_short()).unwrap_or_else(|| "dense".into());
        println!("Sol-Attn: pass 1 {}; pass 2 {}", t(&sol1), t(&sol2));
    }
    if vsa1.is_some() || vsa2.is_some() {
        let t = |c: &Option<h3_rust::vsa::VsaConfig>| c.as_ref().map(|c| c.describe()).unwrap_or_else(|| "dense".into());
        if refine.is_some() { println!("VSA: pass 1 {}; pass 2 {}", t(&vsa1), t(&vsa2)); }
        else { println!("VSA: {}", t(&vsa1)); }
    }
    let decode_on = flags.contains("--decode") || kv.contains_key("--out") || kv.contains_key("--out-dir") || kv.contains_key("--decoded-out") || !kv.contains_key("--out-latent");
    let pr = prepare_ex(&cond, &cfg0, &g, &p, &noise, &PassOpts { extra: extra.clone(), ..Default::default() })?;
    println!("canvas {}x{}, {} frames ({} latent), {} audio latents", p.width, p.height, pr.num_frames, pr.nf, pr.n_audio);
    println!("packed sequence: {} rows ({} text, {} condition); {} blocks, pdd_steps={}, curve={}",
        pr.layout.seq_len, pr.layout.text_indices.len(), pr.n_cond_v, cfg0.num_layers, cfg0.pdd_steps, cfg0.uses_adaln_curve());
    println!("schedule {} / {}: {} forwards, video sigmas {:?}", p.scheduler, p.sampler, pr.vsched.timesteps.len(), pr.vsched.sigmas);
    println!("mode: {} compile={} prefetch={} cache_limit0+clear={} noise={}", if low_ram { "low-ram streamed" } else { "resident" },
        opts.compile, opts.prefetch, opts.clear_cache, if kv.contains_key("--noise-from") { "file" } else { "seeded (mlx-rs)" });

    // generate.py make_preview_callback: any --preview-* / --tiny-vae option turns previews on too
    let preview_on = flags.contains("--preview") || flags.contains("--preview-anim") || kv.keys().any(|k| k.starts_with("--preview-") || k.starts_with("--tiny-vae"));
    let preview = if preview_on {
        let path = h3_rust::preview::resolve_tiny_vae(&get("--tiny-vae", "auto"), &ckpt)?;
        Some(h3_rust::preview::Preview::new(&path, expand(&get("--preview-dir", "./preview")), get("--preview-every", "1").parse()?, flags.contains("--preview-anim"))?)
    } else { None };
    let pv = preview.as_ref().map(|x| (x, g.video_latent_channels));

    let t_load = Instant::now();
    let fp32_upcast = !flags.contains("--no-fp32-upcast");
    if !fp32_upcast { println!("WARNING: --no-fp32-upcast (pre-fix behaviour, diagnostics only)"); }
    let dit = h3_rust::pipeline::load_dit_ex(&tdir, low_ram, opts, fp32_upcast)?;
    let t_cache = Instant::now();
    let cache = build_cache(&dit, &pr)?;
    let cache_s = t_cache.elapsed().as_secs_f64();
    println!("load {:.1}s, adaln cache: {} timesteps in {:.1}s", (t_cache - t_load).as_secs_f64(), pr.table.len(), cache_s);

    memory::reset_peak_memory().map_err(e)?;
    if let Some(r) = kv.get("--diag-ref") { return diag(&kv, &expand(r), &dit, &pr, &cache); }
    if let Some(fx) = kv.get("--parity") { return parity(&expand(fx), &dit, &pr, &p, &noise, &cache); }

    dit.lora_compile.set(if flags.contains("--lora-no-compile") { h3_rust::dit::LoraCompile::Eager } else {
        match get("--lora-compile", "pad").as_str() { "pad" => h3_rust::dit::LoraCompile::Pad, "shape" => h3_rust::dit::LoraCompile::Shape,
            x => bail!("bad --lora-compile {x} (pad|shape)") } });
    if lora1.is_some() || !stage2_loras.is_empty() {
        let on = low_ram && opts.compile && dit.lora_compile.get() != h3_rust::dit::LoraCompile::Eager;
        println!("LoRA blocks: {}", if on { format!("compiled ({:?})", dit.lora_compile.get()) } else { "eager".into() });
    }
    dit.sol_compile.set(!flags.contains("--sol-no-compile"));
    if sol1.is_some() || sol2.is_some() {
        println!("Sol blocks: {}", if low_ram && opts.compile && dit.sol_compile.get() { "compiled" } else { "eager" });
    }
    if let Some(s) = &lora1 { println!("{}", dit.apply_loras(s.clone())?); }
    attach_sol(&dit, sol1.as_ref(), &pr)?;
    attach_vsa(&dit, vsa1.as_ref(), &pr)?;
    let (mut video_rows, mut audio_rows, mut step_s) = denoise(&dit, &pr, &p, &noise, &cache, "", pv)?;
    let mut sol_stats = vec![detach_sol(&dit, "pass1")];
    let mut vsa_stats = vec![detach_vsa(&dit, "pass1")];
    if lora1.is_some() {
        dit.clear_loras();
        if refine.is_none() || stage2_loras != loras { lora1 = None; }
    }
    let mut pass_peaks = vec![("pass1", gb(memory::peak_memory().unwrap_or(0)))];
    let mut out_h = p.height; let mut out_w = p.width; let mut out_nf = pr.nf; let mut out_lh = pr.lh; let mut out_lw = pr.lw;
    let mut ncv = pr.n_cond_v; let mut nca = pr.n_cond_a;
    let mut stage = 1; let mut up_info = serde_json::json!(null);
    if let Some((p2, strength)) = &refine {
        use mlx_rs::ops::indexing::IndexOp;
        let vlat1 = unpatchify(&video_rows.index(pr.n_cond_v as i32..), pr.nf, pr.lh, pr.lw, g.video_latent_channels, dit.cfg.patch_size)?.as_dtype(Dtype::Float32).map_err(e)?;
        let arows1 = audio_rows.index(pr.n_cond_a as i32..);
        mlx_rs::transforms::eval([&vlat1, &arows1]).map_err(e)?;
        // latent upscale between the passes (loaded here, freed before pass 2) - generate_two_pass
        memory::reset_peak_memory().map_err(e)?;
        let t_up = Instant::now();
        let vcfg = h3_rust::video_vae::VideoVaeConfig::load(&ckpt.join("video_vae"))?;
        let size = [vlat1.shape()[2], p2.height / vcfg.spatial_ratio, p2.width / vcfg.spatial_ratio];
        let spec = kv.get("--upscaler").or(kv.get("--upscale")).cloned().unwrap_or_else(|| "3d".into());
        let up_dtype = match get("--upscaler-dtype", "float16").as_str() {
            "float16" => Dtype::Float16, "bfloat16" => Dtype::Bfloat16, "float32" => Dtype::Float32, x => bail!("bad --upscaler-dtype {x}") };
        let tier: i32 = get("--upscaler-tier", "1").parse()?;
        let (up, kind) = if ["trilinear", "none", "off"].contains(&spec.as_str()) {
            let x = h3_rust::upscaler::trilinear_resize(&vlat1.transpose_axes(&[0, 2, 3, 4, 1]).map_err(e)?, size)?;
            (x.transpose_axes(&[0, 4, 1, 2, 3]).map_err(e)?, "trilinear".to_string())
        } else {
            let path = match spec.as_str() {
                "3d" | "auto" => ckpt.join("Upscaler/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"),
                "2d" => ckpt.join("Upscaler/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"),
                x => expand(x),
            };
            let m = h3_rust::upscaler::Upscaler::load(&path, &vcfg.latents_mean, &vcfg.latents_std, up_dtype)?;
            let out = m.forward(&vlat1, size, tier)?;
            out.eval().map_err(e)?;
            let k = m.label().to_string();
            drop(m);
            (out, k)
        };
        up.eval().map_err(e)?;
        memory::clear_cache().map_err(e)?;
        let up_s = t_up.elapsed().as_secs_f64();
        let up_peak = gb(memory::peak_memory().unwrap_or(0));
        println!("== upscale ({kind}): latent {:?} -> {:?} in {up_s:.1}s (mlx peak {up_peak:.2} GB)", &vlat1.shape()[2..], size);
        pass_peaks.push(("upscale", up_peak));
        up_info = serde_json::json!({"kind": kind, "seconds": up_s, "mlx_peak_gb": up_peak, "size": size});
        if let Some(f) = kv.get("--save-pass1") {
            let fp = expand(f);
            ensure_parent_dir(&fp)?;
            let md: HashMap<String, String> = [("meta".to_string(), serde_json::json!({"stage": 1, "height": p.height, "width": p.width, "fps": 24}).to_string())].into_iter().collect();
            let a1 = unpack_audio(&arows1, pr.n_audio)?.as_dtype(Dtype::Float32).map_err(e)?;
            Array::save_safetensors([("video_latent", &vlat1), ("audio_latent", &a1), ("upscaled", &up)], &md, &fp).map_err(e)?;
        }
        // pass 2: partial re-denoise at the refine canvas, same adaLN cache (one table for both passes)
        memory::reset_peak_memory().map_err(e)?;
        let pr2 = prepare_ex(&cond, &cfg0, &g, p2, &noise, &PassOpts { extra: extra.clone(), denoise_strength: Some(*strength), init: Some((up, arows1.clone())) })?;
        ensure!(pr2.table == pr.table, "pass-2 timestep table differs from pass 1 (adaLN cache cannot be shared)");
        println!("== pass 2: {}x{}, packed {} rows, refine: start sigma video {:.3} / audio {:.3}, {} steps",
            p2.width, p2.height, pr2.layout.seq_len, pr2.vsched.sigmas[0], pr2.asched.sigmas[0], pr2.vsched.timesteps.len());
        if !stage2_loras.is_empty() {
            let set = if stage2_loras == loras { lora1.take().unwrap() } else { h3_rust::lora::LoraSet::load(&stage2_loras)? };
            println!("pass 2 {}", dit.apply_loras(set)?);
        } else if !loras.is_empty() { println!("pass 2: no LoRA (--refine-no-lora)"); }
        attach_sol(&dit, sol2.as_ref(), &pr2)?;
        attach_vsa(&dit, vsa2.as_ref(), &pr2)?;
        let (v2, a2, s2) = denoise(&dit, &pr2, p2, &noise, &cache, "pass 2 ", pv)?;
        sol_stats.push(detach_sol(&dit, "pass2"));
        vsa_stats.push(detach_vsa(&dit, "pass2"));
        dit.clear_loras();
        pass_peaks.push(("pass2", gb(memory::peak_memory().unwrap_or(0))));
        video_rows = v2;
        // the workflow keeps pass 1's soundtrack unless --refine-audio
        audio_rows = if flags.contains("--refine-audio") { nca = pr2.n_cond_a; a2 } else { nca = 0; arows1 };
        step_s.extend(s2);
        out_h = p2.height; out_w = p2.width; out_nf = pr2.nf; out_lh = pr2.lh; out_lw = pr2.lw; ncv = pr2.n_cond_v;
        stage = 2;
    }
    use mlx_rs::ops::indexing::IndexOp;
    let vlat = unpatchify(&video_rows.index(ncv as i32..), out_nf, out_lh, out_lw, g.video_latent_channels, dit.cfg.patch_size)?.as_dtype(Dtype::Float32).map_err(e)?;
    let alat = unpack_audio(&audio_rows.index(nca as i32..), pr.n_audio)?.as_dtype(Dtype::Float32).map_err(e)?;
    let mut latent_out_str: Option<String> = None;
    if let Some(ol) = kv.get("--out-latent") {
        let out_lat = expand(ol);
        ensure_parent_dir(&out_lat)?;
        let mut meta = serde_json::json!({
            "stage": stage, "height": out_h, "width": out_w, "num_frames": pr.num_frames,
            "num_latent_frames": out_nf, "num_audio_latents": pr.n_audio, "duration_seconds": p.duration,
            "fps": 24, "sample_rate": g.sample_rate, "prompt": cond.meta.get("prompt").cloned().unwrap_or_default(),
            "seed": p.seed, "steps": p.steps, "refine": refine.is_some(), "checkpoint": ckpt.display().to_string(),
            "sampler": p.sampler, "scheduler": p.scheduler, "producer": "h3-rs-poc/h3-gen",
            "video_dtype": "mlx.core.float32", "audio_dtype": "mlx.core.float32",
        });
        if let Some((p2, strength)) = &refine {
            meta["refine_audio"] = serde_json::json!(flags.contains("--refine-audio"));
            meta["refine_steps"] = serde_json::json!(p2.steps); meta["refine_strength"] = serde_json::json!(strength);
            meta["pass1_height"] = serde_json::json!(p.height); meta["pass1_width"] = serde_json::json!(p.width);
            meta["upscale"] = up_info.clone();
            if let Some(c) = &sol2 { meta["sol_tau2"] = serde_json::json!(c.describe()); }
        }
        if let Some(c) = &sol1 { meta["sol_tau1"] = serde_json::json!(c.describe()); }
        if let Some(c) = &vsa1 { meta["vsa_pass1"] = serde_json::json!(c.describe()); }
        if refine.is_some() {
            if let Some(c) = &vsa2 { meta["vsa_pass2"] = serde_json::json!(c.describe()); }
        }
        if !loras.is_empty() {
            meta["loras"] = serde_json::json!(loras.iter().map(|(p, s)| format!("{p}:{s}")).collect::<Vec<_>>());
        }
        if refine.is_some() && (!loras.is_empty() || !stage2_loras.is_empty()) {
            meta["refine_loras"] = serde_json::json!(stage2_loras.iter().map(|(p, s)| format!("{p}:{s}")).collect::<Vec<_>>());
        }
        let md: HashMap<String, String> = [("meta".to_string(), meta.to_string())].into_iter().collect();
        Array::save_safetensors([("video_latent", &vlat), ("audio_latent", &alat)], &md, &out_lat).map_err(e)?;
        println!("saved latents: {}  video {:?} audio {:?}", out_lat.display(), vlat.shape(), alat.shape());
        latent_out_str = Some(out_lat.display().to_string());
    }
    let peak = pass_peaks.iter().map(|x| x.1).fold(gb(memory::peak_memory().unwrap_or(0)), f64::max);
    let mean = step_s.iter().sum::<f64>() / step_s.len().max(1) as f64;
    let st = dit.stream_stats.borrow().clone();
    println!("RUST: {mean:.1}s per step, denoise {:.1}s, total {:.1}s, peak {peak:.2} GB (denoise), blocks streamed {} (shard opens {}, compiled {} eager {}, compiled fns {} traces {}, prefetched {:.1} MB)",
        step_s.iter().sum::<f64>(), t_all.elapsed().as_secs_f64(), st.blocks_loaded, st.shard_opens, st.compiled_calls, st.eager_calls, st.compiled_fns, st.traces, st.prefetched_bytes as f64 / 1e6);
    if let Some(pv) = &preview {
        println!("preview: {} images in {:.1}s ({:.2}s each) -> {}", pv.count.get(), pv.total_s.get(), pv.total_s.get() / pv.count.get().max(1) as f64, pv.dir.display());
    }
    if let Some(r) = kv.get("--report") {
        let rp = expand(r);
        ensure_parent_dir(&rp)?;
        let mut j = serde_json::json!({"step_seconds": step_s, "mean_step_seconds": mean, "peak_gb": peak, "total_seconds": t_all.elapsed().as_secs_f64(),
            "cache_seconds": cache_s, "seq_len": pr.layout.seq_len, "out_latent": latent_out_str,
            "out": kv.get("--out").map(|s| expand(s).display().to_string()),
            "out_dir": kv.get("--out-dir").map(|s| expand(s).display().to_string()),
            "pass_peaks_gb": pass_peaks.iter().map(|(k, v)| serde_json::json!({k.to_string(): v})).collect::<Vec<_>>(), "upscale": up_info,
            "compiled_calls": st.compiled_calls, "eager_calls": st.eager_calls, "compiled_fns": st.compiled_fns, "traces": st.traces, "sol": sol_stats, "vsa": vsa_stats});
        if let Some(pv) = &preview { j["preview"] = serde_json::json!({"images": pv.count.get(), "seconds": pv.total_s.get(), "dir": pv.dir.display().to_string()}); }
        std::fs::write(&rp, serde_json::to_string_pretty(&j)?)?;
    }
    if decode_on {
        // Free DiT, adaLN cache, preview models, LoRA, conditioning, and noise before VAE decoding.
        let sr = g.sample_rate as u32;
        drop(cache); drop(dit); drop(video_rows); drop(audio_rows);
        drop(preview); drop(lora1); drop(cond); drop(pr); drop(noise);
        memory::clear_cache().map_err(e)?;
        let (act, _, _) = h3_rust::nnx::mem();
        println!("== decode: DiT + adaLN cache released (mlx active {:.2} GB)", gb(act));
        decode(&kv, &ckpt, &vlat, &alat, sr, t_all)?;
    }
    Ok(())
}

/// One pass of the denoise loop (pipeline.__call__ step 6).
fn denoise(dit: &h3_rust::dit::MiniMaxH3DiT, pr: &Prepared, p: &GenParams, noise: &NoiseSource, cache: &[h3_rust::dit::Modulation], label: &str,
    pv: Option<(&h3_rust::preview::Preview, i32)>) -> Result<(Array, Array, Vec<f64>)> {
    use mlx_rs::ops::indexing::IndexOp;
    let mut video_rows = pr.video_rows.clone();
    let mut audio_rows = pr.audio_rows.clone();
    let mut step_s = vec![];
    let n = pr.vsched.timesteps.len();
    for i in 0..n {
        let t0 = Instant::now();
        let sol = dit.sol.borrow().clone();
        if let Some(rt) = &sol { rt.prepare_step(i, Some(pr.vsched.sigmas[i] as f64), Some(pr.vsched.shift), Some(n)); }
        let (vp, ap) = forward_step(dit, pr, &video_rows, &audio_rows, cache, i)?;
        // pipeline.py step_callback: x0 = x_t + (1 - t) * v on the generated rows, evaluated before the update
        let t = pr.vsched.timesteps[i] as f64;
        let run_preview = pv.map(|(prev, _)| prev.will_run(i, n)).unwrap_or(false);
        if i == 0 && !run_preview {
            if let Some((prev, _)) = pv { prev.pass.set(prev.pass.get() + 1); }
        }
        let x0 = if run_preview {
            let x = video_rows.index(pr.n_cond_v as i32..).as_dtype(Dtype::Float32).map_err(e)?
                .add(Array::from_f32((1.0 - t) as f32).multiply(vp.index(0).index(pr.n_cond_v as i32..).as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?).map_err(e)?;
            mlx_rs::transforms::eval([&x]).map_err(e)?;
            Some(x)
        } else { None };
        let (v, a) = sampler_step(pr, p, noise, i, &video_rows, &audio_rows, &vp, &ap)?;
        video_rows = v; audio_rows = a;
        let dt = t0.elapsed().as_secs_f64();
        step_s.push(dt);
        if let (Some((prev, c)), Some(x0)) = (pv, x0) {
            drop(vp); drop(ap);
            let lat = unpatchify(&x0, pr.nf, pr.lh, pr.lw, c, dit.cfg.patch_size)?;
            prev.callback(i, n, &lat, 1.0 - t)?;
            drop(lat); drop(x0);
            memory::clear_cache().map_err(e)?;
        }
        println!("{label}step {}/{n}: {dt:.1}s  (peak {:.2} GB, active {:.2} GB)", i + 1, gb(memory::peak_memory().unwrap_or(0)), gb(memory::active_memory().unwrap_or(0)));
        if let Some(rt) = &sol { rt.flush_step_log()?; }
    }
    Ok((video_rows, audio_rows, step_s))
}

/// pipeline.__call__ H3_VSA_V3_6: bind a Sol runtime for this canvas (seq >= min_tokens), else dense.
fn attach_sol(dit: &h3_rust::dit::MiniMaxH3DiT, cfg: Option<&h3_rust::sol::SolConfig>, pr: &Prepared) -> Result<()> {
    *dit.sol.borrow_mut() = None;
    let Some(cfg) = cfg else { return Ok(()) };
    let seq = pr.layout.seq_len as usize;
    if seq < cfg.min_tokens { println!("Sol-Attn: {seq} tokens < min_tokens {}; dense", cfg.min_tokens); return Ok(()); }
    let ps = dit.cfg.patch_size;
    let geo = h3_rust::sol::geometry_from_layout(seq, pr.nf as usize, pr.lh as usize, pr.lw as usize, (ps[0] as usize, ps[1] as usize, ps[2] as usize))?;
    println!("Sol-Attn: on tau={} tiles={}+{} dense_blocks={:?} (cube 4x4x4, prefix exact sink)", cfg.describe(), geo.n_prefix_tiles, geo.n_video_tiles,
        cfg.dense_blocks.iter().collect::<Vec<_>>());
    *dit.sol.borrow_mut() = Some(std::rc::Rc::new(h3_rust::sol::SolRuntime::new(cfg.clone(), geo)));
    Ok(())
}
fn detach_sol(dit: &h3_rust::dit::MiniMaxH3DiT, pass: &str) -> serde_json::Value {
    let rt = dit.sol.borrow_mut().take();
    match rt {
        None => serde_json::json!({"pass": pass, "on": false}),
        Some(rt) => {
            println!("Sol-Attn {pass}: {} sparse attention calls, {} dense (dense_blocks / tau=-inf / fallback)", rt.sol_calls.get(), rt.dense_calls.get());
            serde_json::json!({"pass": pass, "on": true, "sol_calls": rt.sol_calls.get(), "dense_calls": rt.dense_calls.get()})
        }
    }
}

fn attach_vsa(dit: &h3_rust::dit::MiniMaxH3DiT, cfg: Option<&h3_rust::vsa::VsaConfig>, pr: &Prepared) -> Result<()> {
    *dit.vsa.borrow_mut() = None;
    let Some(cfg) = cfg else { return Ok(()) };
    let seq = pr.layout.seq_len;
    if seq < cfg.min_tokens { println!("VSA: {seq} tokens < min_tokens {}; dense", cfg.min_tokens); return Ok(()); }
    let ps = dit.cfg.patch_size;
    let geo = h3_rust::sol::geometry_from_layout(seq, pr.nf as usize, pr.lh as usize, pr.lw as usize, (ps[0] as usize, ps[1] as usize, ps[2] as usize))?;
    println!("VSA: on {} tiles={}+{} dense_blocks={:?} gate_compress={}", cfg.describe(), geo.n_prefix_tiles, geo.n_video_tiles,
        cfg.dense_blocks.iter().collect::<Vec<_>>(), dit.cfg.gate_compress);
    *dit.vsa.borrow_mut() = Some(std::rc::Rc::new(h3_rust::vsa::VsaRuntime::new(cfg.clone(), geo)));
    Ok(())
}
fn detach_vsa(dit: &h3_rust::dit::MiniMaxH3DiT, pass: &str) -> serde_json::Value {
    let rt = dit.vsa.borrow_mut().take();
    match rt {
        None => serde_json::json!({"pass": pass, "on": false}),
        Some(rt) => {
            println!("VSA {pass}: {} sparse attention calls, {} dense (dense_blocks / min_tokens)", rt.vsa_calls.get(), rt.dense_calls.get());
            serde_json::json!({"pass": pass, "on": true, "vsa_calls": rt.vsa_calls.get(), "dense_calls": rt.dense_calls.get()})
        }
    }
}

/// --decode: the h3-decode path (video VAE -> u8 frames, audio VAE -> waveform) on the final latents.
fn decode(kv: &HashMap<String, String>, ckpt: &std::path::Path, vlat: &Array, alat: &Array, sample_rate: u32, t_all: Instant) -> Result<()> {
    use h3_rust::nnx::mem;
    memory::reset_peak_memory().map_err(e)?;
    let t = Instant::now();
    let dec = h3_rust::video_vae::VideoDecoder::load(&ckpt.join("video_vae"))?;
    let frames = dec.decode_normalized_u8(vlat)?;
    let v_s = t.elapsed().as_secs_f64();
    let v_peak = mem().1;
    println!("RUST video VAE (in h3-gen, {:?}): {v_s:.1}s -> {:?} | mlx peak {:.2} GB", dec.dtype, frames.shape(), gb(v_peak));
    drop(dec);
    memory::clear_cache().map_err(e)?;
    memory::reset_peak_memory().map_err(e)?;
    let t = Instant::now();
    let adec = h3_rust::audio_vae::AudioDecoder::load(&ckpt.join("audio_vae"))?;
    let wave = adec.decode_normalized(alat)?;
    wave.eval().map_err(e)?;
    let a_s = t.elapsed().as_secs_f64();
    let a_peak = mem().1;
    println!("RUST audio VAE (in h3-gen): {a_s:.1}s -> {:?} | mlx peak {:.2} GB", wave.shape(), gb(a_peak));
    drop(adec);
    if let Some(o) = kv.get("--decoded-out") {
        let o = expand(o);
        ensure_parent_dir(&o)?;
        let m: HashMap<String, String> = [("producer".to_string(), "h3-gen --decode (rust)".to_string())].into();
        Array::save_safetensors([("frames", &frames), ("waveform", &wave)], &m, &o).map_err(e)?;
        println!("saved decoded {}", o.display());
    }
    if let Some(dir) = kv.get("--out-dir") {
        let dir = expand(dir);
        let nf = h3_rust::media::write_png_dir_and_wav(&dir, &frames, Some(&wave), sample_rate)?;
        println!("wrote {nf} uncompressed PNGs + audio.wav -> {}", dir.display());
    }
    let write_mp4_out = kv.contains_key("--out") || (!kv.contains_key("--out-dir") && !kv.contains_key("--decoded-out"));
    if write_mp4_out {
        let mp4 = if let Some(o) = kv.get("--out") {
            expand(o)
        } else if let Some(ol) = kv.get("--out-latent") {
            expand(ol).with_extension("mp4")
        } else {
            expand("h3gen.mp4")
        };
        ensure_parent_dir(&mp4)?;
        h3_rust::media::write_mp4(&mp4, &frames, Some(&wave), 24, sample_rate)?;
        println!("wrote {} (+ {})", mp4.display(), mp4.with_extension("wav").display());
    }
    println!("RUST decode: video {v_s:.1}s (peak {:.2} GB), audio {a_s:.1}s (peak {:.2} GB); h3-gen total {:.1}s", gb(v_peak), gb(a_peak), t_all.elapsed().as_secs_f64());
    if let Some(r) = kv.get("--decode-report") {
        let rp = expand(r);
        ensure_parent_dir(&rp)?;
        std::fs::write(&rp, serde_json::to_string_pretty(&serde_json::json!({"video_s": v_s, "video_mlx_peak_bytes": v_peak, "audio_s": a_s, "audio_mlx_peak_bytes": a_peak, "total_s": t_all.elapsed().as_secs_f64()}))?)?;
    }
    Ok(())
}

fn parity(fx: &PathBuf, dit: &h3_rust::dit::MiniMaxH3DiT, pr: &Prepared, p: &GenParams, noise: &NoiseSource, cache: &[h3_rust::dit::Modulation]) -> Result<()> {
    let w = Weights::load_files(&[fx.clone()])?;
    let mut bad = 0usize;
    let mut exact = |name: &str, got: &Array, key: &str| -> Result<()> {
        let c = compare(name, got, &w.get(key)?)?;
        if c.exact < 1.0 { bad += 1; println!("  ^ NOT bit-exact"); }
        Ok(())
    };
    let a = &pr.arrays;
    exact("layout.position_ids", &a.position_ids, "position_ids")?;
    exact("layout.token_tags", &a.token_tags, "token_tags")?;
    exact("layout.video_indices", &a.video_indices, "video_indices")?;
    exact("layout.audio_indices", &a.audio_indices, "audio_indices")?;
    exact("layout.text_indices", &a.text_indices, "text_indices")?;
    exact("schedule.video_sigmas", &Array::from_slice(&pr.vsched.sigmas, &[pr.vsched.sigmas.len() as i32]), "video_sigmas")?;
    exact("schedule.audio_sigmas", &Array::from_slice(&pr.asched.sigmas, &[pr.asched.sigmas.len() as i32]), "audio_sigmas")?;
    exact("schedule.video_timesteps", &Array::from_slice(&pr.vsched.timesteps, &[pr.vsched.timesteps.len() as i32]), "video_timesteps")?;
    exact("timestep_table", &a.table, "timestep_table")?;
    for (i, pl) in a.plan.iter().enumerate() { exact(&format!("plan.{i}"), pl, &format!("plan.{i}"))?; }
    exact("noise.video_rows0", &pr.video_rows, "video_rows0")?;
    exact("noise.audio_rows0", &pr.audio_rows, "audio_rows0")?;
    drop(exact);
    let host_bad = bad;
    // Feed Python's own initial rows so the forward is compared even if the RNG differed.
    let v0 = w.get("video_rows0")?; let a0 = w.get("audio_rows0")?;
    let t0 = Instant::now();
    let (vp, ap) = forward_step(dit, pr, &v0, &a0, cache, 0)?;
    mlx_rs::transforms::eval([&vp, &ap]).map_err(e)?;
    let fwd = t0.elapsed().as_secs_f64();
    let peak = gb(memory::peak_memory().unwrap_or(0));
    let v_pred0 = w.get("video_pred0")?;
    let a_pred0 = w.get("audio_pred0")?;
    let v_rows1 = w.get("video_rows1")?;
    let a_rows1 = w.get("audio_rows1")?;
    let cv = compare("forward0.video_velocity", &vp, &v_pred0)?;
    let ca = compare("forward0.audio_velocity", &ap, &a_pred0)?;
    let mut fbad = 0;
    for c in [&cv, &ca] { if c.exact < 1.0 { fbad += 1; } }
    // step-0 sampler update from identical inputs (LCM reuses the already-loaded fixture weights)
    let step_noise = if p.sampler == "lcm" { NoiseSource::File(w) } else { NoiseSource::Seeded };
    let _ = noise;
    let (v1, a1) = sampler_step(pr, p, &step_noise, 0, &v0, &a0, &v_pred0, &a_pred0)?;
    let c1 = compare("step0.video_rows1", &v1, &v_rows1)?;
    let c2 = compare("step0.audio_rows1", &a1, &a_rows1)?;
    let sbad = (c1.exact < 1.0) as usize + (c2.exact < 1.0) as usize;
    let st = dit.stream_stats.borrow().clone();
    println!("rust forward0: {fwd:.1}s, peak {peak:.2} GB (since denoise start), blocks streamed {} shard opens {} compiled {} eager {}",
        st.blocks_loaded, st.shard_opens, st.compiled_calls, st.eager_calls);
    println!("PARITY host(layout/schedule/noise) {} | forward {} (worst max_rel {:.3e}) | sampler {}",
        if host_bad == 0 { "EXACT" } else { "DIFF" }, if fbad == 0 { "EXACT" } else { "DIFF" }, cv.max_rel.max(ca.max_rel), if sbad == 0 { "EXACT" } else { "DIFF" });
    let fwd_ok = cv.max_rel < 1e-2 && ca.max_rel < 1e-2;
    if host_bad > 0 { println!("note: host-side/noise mismatch above -> end-to-end runs should use --noise-from (python/dump_noise.py)"); }
    std::process::exit(if fwd_ok && sbad == 0 && host_bad == 0 { 0 } else if fwd_ok && sbad == 0 { 3 } else { 1 });
}

/// One forward (step 0) with per-stage fingerprints; compared against python/diag_forward.py JSON.
fn diag(kv: &HashMap<String, String>, refp: &PathBuf, dit: &h3_rust::dit::MiniMaxH3DiT, pr: &Prepared, cache: &[h3_rust::dit::Modulation]) -> Result<()> {
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(refp).with_context(|| format!("{}", refp.display()))?)?;
    let tensors = match kv.get("--diag-tensors") {
        Some(t) => {
            let p = expand(t);
            if !p.exists() { bail!("--diag-tensors file not found: {}", p.display()); }
            Some(Weights::load_files(&[p])?)
        }
        None => None,
    };
    let (v0, a0) = match &tensors {
        Some(w) if w.opt("video_rows0").is_some() => (w.get("video_rows0")?, w.get("audio_rows0")?),
        _ => (pr.video_rows.clone(), pr.audio_rows.clone()),
    };
    let ks = kv.get("--block-stages").map(|s| s.parse::<usize>()).transpose()?;
    let stop = kv.get("--stop-after-block").map(|s| s.parse::<usize>()).transpose()?;
    h3_rust::diag::enable(tensors, ks, stop);
    let t0 = Instant::now();
    let out = forward_step(dit, pr, &v0, &a0, cache, 0);
    let d = h3_rust::diag::take().unwrap();
    out?;
    println!("rust diag forward: {:.1}s, {} stages recorded", t0.elapsed().as_secs_f64(), d.stages.len());
    let py: HashMap<String, (String, String)> = r["stages"].as_array().map(|a| a.iter().map(|s| (
        s["name"].as_str().unwrap_or("").to_string(), (s["fp"].as_str().unwrap_or("").to_string(), s["dtype"].as_str().unwrap_or("").to_string()))).collect()).unwrap_or_default();
    let mut first: Option<String> = None;
    let (mut same, mut diff, mut missing) = (0, 0, 0);
    for st in &d.stages {
        let Some((pfp, pdt)) = py.get(&st.name) else { missing += 1; continue };
        let eq = *pfp == st.fp;
        if eq { same += 1 } else { diff += 1 }
        let sl = st.slice_max_abs.map(|x| format!(" first256rows max_abs {x:.3e}")).unwrap_or_default();
        let show = !eq || st.name.starts_with("block") && (st.name.contains('.') || st.name == "block0") || !st.name.starts_with("block");
        if show || first.is_none() && !eq {
            println!("  {:<18} {}  rust {:?} {:?} | python {}{}", st.name, if eq { "EXACT" } else { "DIFF " }, st.dtype, st.shape, pdt, sl);
        }
        if !eq && first.is_none() { first = Some(st.name.clone()); }
    }
    match &first {
        None => println!("DIAG: all {same} compared stages bit-exact (missing in python json: {missing})"),
        Some(f) => println!("DIAG: FIRST DIVERGENCE at stage '{f}' ({same} exact, {diff} differ, {missing} not in python json)"),
    }
    if let Some(o) = kv.get("--diag-out") {
        let op = expand(o);
        ensure_parent_dir(&op)?;
        std::fs::write(&op, serde_json::to_string_pretty(&serde_json::json!({"stages": d.stages, "first_divergence": first}))?)?;
    }
    std::process::exit(if first.is_none() { 0 } else { 1 });
}
