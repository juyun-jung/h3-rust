//! H3 LoRA runtime side path, op-for-op mirror of minimax_h3_mlx/lora.py (v4.3).
//!
//! Each matched Linear / QuantizedLinear gets low-rank residual terms (never merged, no dequant):
//!     acc = f32(y); x32 = f32(x); for (A, B, scale): acc = acc + scale * ((x32 @ A.T) @ B.T); y = acc.astype(y.dtype)
//! with scale = (alpha / rank) * strength. Works on the q8 base and with --low-ram streaming (terms are
//! re-attached to every streamed block, like the repo's streamer.bind hook). Off unless h3-gen --lora.
use anyhow::{anyhow, bail, Context, Result};
use mlx_rs::{Array, Dtype};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

const DIFFUSION_PREFIXES: [&str; 3] = ["diffusion_model.", "model.diffusion_model.", "unet."];
const KOHYA_FIXES: [(&str, &str); 13] = [
    ("token.refiner", "token_refiner"), ("video.patch.proj", "video_patch_proj"), ("audio.patch.proj", "audio_patch_proj"),
    ("condition.proj", "condition_proj"), ("time.embedder", "time_embedder"), ("proj.in", "proj_in"), ("proj.out", "proj_out"),
    ("qkv.proj", "qkv_proj"), ("out.proj", "out_proj"), ("adaln.proj", "adaln_proj"), ("video.out", "video_out"),
    ("audio.out", "audio_out"), ("final.layer", "final_layer"),
];
const SUFFIX_ROLES: [(&str, char); 9] = [
    ("lora_down.weight", 'A'), ("lora_up.weight", 'B'), ("lora_A.weight", 'A'), ("lora_B.weight", 'B'),
    ("lora_down", 'A'), ("lora_up", 'B'), ("lora_A", 'A'), ("lora_B", 'B'), ("alpha", 'a'),
];

/// One residual term: A [rank, in] f32, B [out, rank] f32, scale (python float -> f32 weak scalar).
#[derive(Clone)]
pub struct Term { pub a: Array, pub b: Array, pub scale: f32, /** scale as a graph input (compiled block) */ pub s: Option<Array> }

/// lora.parse_lora_spec: `PATH` or `PATH:STRENGTH` (strength 1.0 by default).
pub fn parse_spec(spec: &str) -> Result<(String, f64)> {
    let raw = spec.trim();
    if raw.is_empty() { bail!("LoRA spec is empty"); }
    if let Some((path, maybe)) = raw.rsplit_once(':') {
        if let Ok(s) = maybe.trim().parse::<f64>() {
            if path.is_empty() { bail!("LoRA path is empty in {spec:?}"); }
            return Ok((path.to_string(), s));
        }
    }
    Ok((raw.to_string(), 1.0))
}

/// lora.kohya_to_module_path: `lora_unet_blocks_0_mlp_fc1` -> `blocks.0.mlp.fc1`.
pub fn kohya_to_module_path(stem: &str) -> String {
    let mut s = stem;
    for p in ["lora_unet_", "lora_te_", "lora_"] { if let Some(r) = s.strip_prefix(p) { s = r; break; } }
    let mut d = s.replace('_', ".");
    for (a, b) in KOHYA_FIXES { d = d.replace(a, b); }
    d
}

pub fn split_lora_key(name: &str) -> Option<(String, char)> {
    for (suf, role) in SUFFIX_ROLES {
        let s = format!(".{suf}");
        if name.ends_with(&s) { return Some((name[..name.len() - s.len()].to_string(), role)); }
    }
    None
}

pub fn module_path_from_stem(stem: &str) -> String {
    let kohya = stem.starts_with("lora_unet_") || stem.starts_with("lora_te_")
        || (stem.starts_with("lora_") && !stem.contains('.'));
    if kohya { return kohya_to_module_path(stem); }
    for p in DIFFUSION_PREFIXES { if let Some(r) = stem.strip_prefix(p) { return r.to_string(); } }
    stem.to_string()
}

fn read_metadata(path: &Path) -> Result<HashMap<String, String>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let mut h = vec![0u8; u64::from_le_bytes(n) as usize];
    f.read_exact(&mut h)?;
    let v: serde_json::Value = serde_json::from_slice(&h)?;
    Ok(v.get("__metadata__").and_then(|m| m.as_object()).map(|m| m.iter()
        .map(|(k, v)| (k.clone(), v.as_str().map(String::from).unwrap_or_else(|| v.to_string()))).collect()).unwrap_or_default())
}

/// Parsed terms of one file, in lora.build_terms_from_state order (modules sorted).
pub struct FileTerms { pub path: PathBuf, pub strength: f64, pub terms: Vec<(String, Term, usize, f64)>, pub unmatched: Vec<String> }

/// lora.load_lora_terms + build_terms_from_state.
pub fn load_terms(path: &Path, strength: f64) -> Result<FileTerms> {
    if !path.is_file() { bail!("LoRA file not found: {}", path.display()); }
    let state = Array::load_safetensors(path).map_err(|x| anyhow!("load {}: {x:?}", path.display()))?;
    let meta = read_metadata(path).with_context(|| format!("header of {}", path.display()))?;
    let mut default_alpha: Option<f64> = None;
    for k in ["ss_network_alpha", "alpha", "network_alpha"] {
        if let Some(v) = meta.get(k) { if !v.is_empty() { if let Ok(x) = v.trim().parse::<f64>() { default_alpha = Some(x); break; } } }
    }
    let mut keys: Vec<&String> = state.keys().collect();
    keys.sort();
    let mut groups: BTreeMap<String, HashMap<char, String>> = BTreeMap::new();
    let mut unmatched = vec![];
    for k in keys {
        match split_lora_key(k) {
            None => unmatched.push(k.clone()),
            Some((stem, role)) => { groups.entry(module_path_from_stem(&stem)).or_default().insert(role, k.clone()); }
        }
    }
    // Pre-cast and batch-evaluate all alpha tensors once to avoid per-term GPU syncs.
    let mut alpha_arrays: Vec<(String, Array)> = vec![];
    for (module, slot) in &groups {
        if let Some(k) = slot.get(&'a') {
            alpha_arrays.push((module.clone(), state[k].as_dtype(Dtype::Float32).map_err(e)?));
        }
    }
    if !alpha_arrays.is_empty() {
        mlx_rs::transforms::eval(alpha_arrays.iter().map(|(_, a)| a)).map_err(e)?;
    }
    let alpha_map: HashMap<String, f64> = alpha_arrays.into_iter().map(|(m, v)| -> Result<(String, f64)> {
        let flat = v.reshape(&[-1]).map_err(e)?;
        let val = flat.as_slice::<f32>().first().copied().ok_or_else(|| anyhow!("empty alpha for {m}"))? as f64;
        Ok((m, val))
    }).collect::<Result<_>>()?;

    let mut terms = vec![];
    let mut to_eval: Vec<Array> = vec![];
    for (module, slot) in groups {
        let (Some(ak), Some(bk)) = (slot.get(&'A'), slot.get(&'B')) else { unmatched.extend(slot.into_values()); continue };
        let (mut a, mut b) = (state[ak].clone(), state[bk].clone());
        let (sa, sb) = (a.shape().to_vec(), b.shape().to_vec());
        if sa.len() != 2 || sb.len() != 2 { unmatched.extend(slot.into_values()); continue; }
        let std_match = sa[0] == sb[1];
        let tr_match = sa[1] == sb[0];
        let rank = if std_match && (!tr_match || sa[0] <= sa[1]) {
            sa[0]
        } else if tr_match {
            a = a.transpose().map_err(e)?; b = b.transpose().map_err(e)?; a.shape()[0]
        } else { unmatched.extend(slot.into_values()); continue };
        let alpha = if let Some(&v) = alpha_map.get(&module) {
            v
        } else if let Some(d) = default_alpha { d } else { rank as f64 };
        if rank < 1 { unmatched.extend(slot.into_values()); continue; }
        let scale = (alpha / rank as f64) * strength;
        // lora._to_mx: astype(float32)
        let a = a.as_dtype(Dtype::Float32).map_err(e)?;
        let b = b.as_dtype(Dtype::Float32).map_err(e)?;
        to_eval.push(a.clone());
        to_eval.push(b.clone());
        terms.push((module, Term { a, b, scale: scale as f32, s: None }, rank as usize, alpha));
    }
    if !to_eval.is_empty() {
        mlx_rs::transforms::eval(to_eval.iter()).map_err(e)?;
    }
    Ok(FileTerms { path: path.to_path_buf(), strength, terms, unmatched })
}

/// All terms of a LoRA list, grouped by module path (lora.apply_loras by_module; file order kept).
#[derive(Clone, Default)]
pub struct LoraSet { pub by_module: HashMap<String, Vec<Term>>, pub n_terms: usize, pub report: Vec<String> }

impl LoraSet {
    pub fn load(specs: &[(String, f64)]) -> Result<Self> {
        let mut s = LoraSet::default();
        for (p, st) in specs {
            let path = expand(p);
            let f = load_terms(&path, *st)?;
            if f.terms.is_empty() {
                let sample = if f.unmatched.is_empty() { "no LoRA keys".to_string() } else { f.unmatched.iter().take(8).cloned().collect::<Vec<_>>().join(", ") };
                bail!("LoRA {p}: zero keys matched the DiT (looked like: {sample})");
            }
            let extra = if f.unmatched.is_empty() { String::new() } else {
                let more = if f.unmatched.len() > 12 { format!(" (+{} more)", f.unmatched.len() - 12) } else { String::new() };
                format!(", unmatched {}: {}{more}", f.unmatched.len(), f.unmatched.iter().take(12).cloned().collect::<Vec<_>>().join(", "))
            };
            let ranks: std::collections::BTreeSet<usize> = f.terms.iter().map(|t| t.2).collect();
            s.report.push(format!("{p}: {} tensors, strength {st}{extra} (ranks {:?})", f.terms.len(), ranks));
            s.n_terms += f.terms.len();
            for (m, t, _, _) in f.terms { s.by_module.entry(m).or_default().push(t); }
        }
        Ok(s)
    }
    pub fn get(&self, path: &str) -> Vec<Term> { self.by_module.get(path).cloned().unwrap_or_default() }

    /// Pre-merge multiple LoRA terms targeting the same module into a single equivalent (A_cat, B_cat) pair:
    ///   sum_k ((x @ A_k^T) * s_k) @ B_k^T == (x @ [s_0*A_0; ...; s_{K-1}*A_{K-1}]^T) @ [B_0, ..., B_{K-1}]^T
    /// Reduces 2K matmuls + K adds down to 2 matmuls + 1 add regardless of how many LoRAs are stacked.
    pub fn fuse_multi_terms(&mut self) -> Result<usize> {
        let mut fused_modules = 0usize;
        let mut to_eval: Vec<Array> = Vec::new();
        for terms in self.by_module.values_mut() {
            if terms.len() <= 1 { continue; }
            let mut a_parts = Vec::with_capacity(terms.len());
            let mut b_parts = Vec::with_capacity(terms.len());
            for t in terms.iter() {
                let a_scaled = if (t.scale - 1.0).abs() > 1e-12 {
                    t.a.multiply(Array::from_f32(t.scale)).map_err(e)?
                } else {
                    t.a.clone()
                };
                a_parts.push(a_scaled);
                b_parts.push(t.b.clone());
            }
            let a_cat = mlx_rs::ops::concatenate(&a_parts, 0).map_err(e)?;
            let b_cat = mlx_rs::ops::concatenate(&b_parts, 1).map_err(e)?;
            to_eval.push(a_cat.clone());
            to_eval.push(b_cat.clone());
            *terms = vec![Term { a: a_cat, b: b_cat, scale: 1.0, s: None }];
            fused_modules += 1;
        }
        if !to_eval.is_empty() {
            mlx_rs::transforms::eval(to_eval.iter()).map_err(e)?;
        }
        Ok(fused_modules)
    }
}

fn expand(p: &str) -> PathBuf {
    if let Some(r) = p.strip_prefix("~/") { if let Ok(h) = std::env::var("HOME") { return PathBuf::from(h).join(r); } }
    PathBuf::from(p)
}

/// Default false = run LoRA side-path in the base compute dtype (bf16 on H3) for ~2x faster GEMM
/// and zero full-tensor fp32 copies. Set `H3_LORA_FP32=1` for strict fp32 parity diagnostics.
pub fn lora_fp32() -> bool {
    static FP32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FP32.get_or_init(|| std::env::var("H3_LORA_FP32").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false))
}

/// The side path of lora._patch_linear_class.wrapped, applied to a base output `y` of input `x`.
pub fn apply_terms(y: Array, x: &Array, terms: &[Term]) -> Result<Array> {
    if terms.is_empty() { return Ok(y); }
    let dt = if lora_fp32() { Dtype::Float32 } else { y.dtype() };
    let mut acc = if y.dtype() == dt { y.clone() } else { y.as_dtype(dt).map_err(e)? };
    let x_c = if x.dtype() == dt { x.clone() } else { x.as_dtype(dt).map_err(e)? };
    for t in terms {
        let a = if t.a.dtype() == dt { t.a.clone() } else { t.a.as_dtype(dt).map_err(e)? };
        let b = if t.b.dtype() == dt { t.b.clone() } else { t.b.as_dtype(dt).map_err(e)? };
        let sc = match &t.s {
            Some(s) => if s.dtype() == dt { s.clone() } else { s.as_dtype(dt).map_err(e)? },
            None => Array::from_f32(t.scale).as_dtype(dt).map_err(e)?,
        };
        let mid = x_c.matmul(a.transpose().map_err(e)?).map_err(e)?.multiply(&sc).map_err(e)?;
        let r = mid.matmul(b.transpose().map_err(e)?).map_err(e)?;
        acc = acc.add(&r).map_err(e)?;
    }
    if acc.dtype() == y.dtype() { Ok(acc) } else { acc.as_dtype(y.dtype()).map_err(e) }
}
