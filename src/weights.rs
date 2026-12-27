//! Safetensors weight store. Uses MLX's own lazy loader (`mlx_load_safetensors`, same as Python
//! `mx.load`): arrays are file-backed until first evaluated.
use anyhow::{anyhow, bail, Context, Result};
use mlx_rs::Array;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// minimax_h3_mlx/load.py FP32_PREFIXES (`_keep_in_fp32_modules`).
pub const FP32_PREFIXES: [&str; 6] = ["video_patch_proj.", "audio_patch_proj.", "time_embedder.", "adaln_t_table", "final_layer.video_out.", "final_layer.audio_out."];

pub struct Weights {
    pub map: HashMap<String, Array>,
}

impl Weights {
    pub fn load_files(paths: &[PathBuf]) -> Result<Self> {
        let mut map = HashMap::new();
        for p in paths {
            let m = Array::load_safetensors(p).map_err(|e| anyhow!("load {}: {e:?}", p.display()))?;
            map.extend(m);
        }
        Ok(Self { map })
    }
    pub fn get(&self, key: &str) -> Result<Array> {
        self.map.get(key).cloned().with_context(|| format!("missing tensor `{key}`"))
    }
    pub fn opt(&self, key: &str) -> Option<Array> {
        self.map.get(key).cloned()
    }
    /// load.py `is_fp32_key`: these modules are always run in float32; a checkpoint that stores them
    /// in bf16 is upcast at load (`tensor.astype(mx.float32)`). Returns how many were cast.
    pub fn upcast_fp32_keys(&mut self) -> usize {
        let mut n = 0;
        for (k, v) in self.map.iter_mut() {
            if FP32_PREFIXES.iter().any(|p| k.starts_with(p)) && v.dtype() != mlx_rs::Dtype::Float32 {
                if let Ok(c) = v.as_dtype(mlx_rs::Dtype::Float32) { *v = c; n += 1; }
            }
        }
        n
    }
    /// Drop every tensor whose key starts with `prefix` (low-ram eviction).
    pub fn evict_prefix(&mut self, prefix: &str) {
        self.map.retain(|k, _| !k.starts_with(prefix));
    }
}

/// Shards of a transformer directory, in `model.safetensors.index.json` order (load.py shard_paths).
pub fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)?;
        let wm = v["weight_map"].as_object().ok_or_else(|| anyhow!("bad index json"))?;
        let mut names: Vec<String> = wm.values().filter_map(|x| x.as_str().map(String::from)).collect();
        names.sort();
        names.dedup();
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
        .collect();
    v.sort();
    if v.is_empty() {
        bail!("no safetensors in {}", dir.display());
    }
    Ok(v)
}

/// Header-only read: key -> (dtype string, shape). Never touches tensor data.
pub fn read_header(path: &Path) -> Result<BTreeMap<String, (String, Vec<i64>)>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len) as usize;
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    let mut out = BTreeMap::new();
    let obj = v.as_object().ok_or_else(|| anyhow!("{}: header is not a JSON object", path.display()))?;
    for (k, t) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dt = t["dtype"].as_str().unwrap_or("?").to_string();
        let arr = t["shape"].as_array().ok_or_else(|| anyhow!("{}: tensor `{k}` missing shape array", path.display()))?;
        let shape: Vec<i64> = arr.iter()
            .map(|x| x.as_i64().ok_or_else(|| anyhow!("{}: tensor `{k}` has non-integer shape dim", path.display())))
            .collect::<Result<_>>()?;
        out.insert(k.clone(), (dt, shape));
    }
    Ok(out)
}

/// Header metadata (`__metadata__`), e.g. of an h3-cond/1 conditioning file.
pub fn read_metadata(path: &Path) -> Result<BTreeMap<String, String>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let mut buf = vec![0u8; u64::from_le_bytes(len) as usize];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    let mut out = BTreeMap::new();
    if let Some(m) = v.get("__metadata__").and_then(|m| m.as_object()) {
        for (k, x) in m {
            out.insert(k.clone(), x.as_str().unwrap_or("").to_string());
        }
    }
    Ok(out)
}

/// Header-only: key -> (absolute byte start, absolute byte end) of the tensor data in `path`.
pub fn read_offsets(path: &Path) -> Result<BTreeMap<String, (u64, u64)>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf)?;
    let v: serde_json::Value = serde_json::from_slice(&buf)?;
    let mut out = BTreeMap::new();
    for (k, t) in v.as_object().ok_or_else(|| anyhow!("bad header"))? {
        if k == "__metadata__" { continue; }
        let o = t["data_offsets"].as_array().ok_or_else(|| anyhow!("{k}: no data_offsets"))?;
        if o.len() < 2 { bail!("{k}: data_offsets has {} elements", o.len()); }
        let (a, b) = (
            o[0].as_u64().ok_or_else(|| anyhow!("{k}: bad start offset"))?,
            o[1].as_u64().ok_or_else(|| anyhow!("{k}: bad end offset"))?,
        );
        if b < a { bail!("{k}: data_offsets end ({b}) < start ({a})"); }
        out.insert(k.clone(), (8 + n + a, 8 + n + b));
    }
    Ok(out)
}

/// Per transformer block: the shard files holding `blocks.{i}.*` and the byte ranges of its
/// tensors (for the optional page-cache prefetch). Header-only.
pub struct BlockIndex {
    pub files: Vec<Vec<PathBuf>>,
    pub ranges: Vec<Vec<(PathBuf, u64, u64)>>,
}

pub fn block_index(shards: &[PathBuf], num_layers: usize) -> Result<BlockIndex> {
    let mut files = vec![Vec::<PathBuf>::new(); num_layers];
    let mut ranges = vec![Vec::new(); num_layers];
    for p in shards {
        for (k, (a, b)) in read_offsets(p)? {
            let Some(rest) = k.strip_prefix("blocks.") else { continue };
            let Some((i, _)) = rest.split_once('.') else { continue };
            let Ok(i) = i.parse::<usize>() else { continue };
            if i >= num_layers { continue; }
            if !files[i].contains(p) { files[i].push(p.clone()); }
            ranges[i].push((p.clone(), a, b));
        }
    }
    for (i, f) in files.iter().enumerate() {
        if f.is_empty() { bail!("block {i} not found in any shard (num_layers={num_layers})"); }
    }
    Ok(BlockIndex { files, ranges })
}

/// Read the byte ranges once into a scratch buffer (warms the OS page cache; data discarded).
pub fn prefetch_ranges(ranges: Vec<(PathBuf, u64, u64)>) -> std::thread::JoinHandle<u64> {
    std::thread::spawn(move || {
        use std::io::{Read, Seek, SeekFrom};
        let mut by_file: BTreeMap<PathBuf, Vec<(u64, u64)>> = BTreeMap::new();
        for (p, a, b) in ranges {
            if b > a { by_file.entry(p).or_default().push((a, b)); }
        }
        let mut buf = vec![0u8; 8 << 20];
        let mut total = 0u64;
        for (p, mut spans) in by_file {
            let Ok(mut f) = std::fs::File::open(&p) else { continue };
            spans.sort_unstable();
            // Coalesce overlapping/adjacent ranges so we issue fewer seeks/reads.
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
            for (a, b) in spans {
                if let Some(last) = merged.last_mut() {
                    if a <= last.1 { last.1 = last.1.max(b); continue; }
                }
                merged.push((a, b));
            }
            for (a, b) in merged {
                if f.seek(SeekFrom::Start(a)).is_err() { continue; }
                let mut left = b - a;
                while left > 0 {
                    let n = left.min(buf.len() as u64) as usize;
                    match f.read(&mut buf[..n]) { Ok(0) | Err(_) => break, Ok(k) => { left -= k as u64; total += k as u64; } }
                }
            }
        }
        total
    })
}
