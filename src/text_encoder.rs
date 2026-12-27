//! MiniMax-H3 conditioner: Qwen3-VL-32B truncated to 50 decoder layers (stage P2 + P5 integration),
//! op-for-op mirror of minimax_h3_mlx/text_encoder.py `MiniMaxH3TextEncoder.encode` on top of
//! mlx-vlm 0.7.12 `qwen3_vl/language.py` (Qwen3VLDecoderLayer, fused M-RoPE Metal kernel from
//! rope_utils.`_mrope_apply_kernel`, causal SDPA, `get_rope_index`, deepstack merge).
//! Output = hidden_states[50] BEFORE the final norm, bf16 (1, L, 5120).
//!
//! Differences in *execution* (not in math) from Python: the 50 q8 layers are streamed one at a time
//! (load -> run -> eval -> drop -> clear_cache) instead of being kept resident (~28 GB), and the
//! vision tower is dropped before the language layers run.
use crate::dit::Linear;
use crate::nnx::{e, rec};
use crate::png::RgbImage;
use crate::tokenizer::Tokenizer;
use crate::vision::{self, ProcessorConfig, VisionConfig, VisionTower};
use crate::weights::Weights;
use anyhow::{anyhow, bail, Context, Result};
use mlx_rs::{fast, ops, Array, Dtype};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

pub const TEXT_ENCODER_LAYER: usize = 50;
pub const TAG_TEXT: i32 = 1;
pub const TAG_VIDEO: i32 = 0;
const LM: &str = "language_model.model";

#[derive(Debug, Clone)]
pub struct TextEncoderConfig {
    pub hidden: i32, pub heads: i32, pub kv_heads: i32, pub head_dim: i32, pub eps: f32,
    pub rope_theta: f64, pub mrope_section: Vec<usize>, pub full_layers: usize,
    pub image_token_id: u32, pub vision_start_id: u32, pub vision_end_id: u32,
    pub group_size: i32, pub vision: VisionConfig,
}
impl TextEncoderConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?)?;
        let t = &v["text_config"];
        let i = |x: &serde_json::Value, d: i64| x.as_i64().unwrap_or(d);
        let rs = if t["rope_scaling"].is_object() { &t["rope_scaling"] } else { &t["rope_parameters"] };
        let mrope_section = rs["mrope_section"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_else(|| vec![24, 20, 20]);
        let heads = i(&t["num_attention_heads"], 64) as i32;
        let hidden = i(&t["hidden_size"], 5120) as i32;
        Ok(Self {
            hidden, heads,
            kv_heads: i(&t["num_key_value_heads"], heads as i64) as i32,
            head_dim: i(&t["head_dim"], (hidden / heads) as i64) as i32,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            rope_theta: t["rope_theta"].as_f64().or_else(|| rs["rope_theta"].as_f64()).unwrap_or(5_000_000.0),
            mrope_section,
            full_layers: i(&t["num_hidden_layers"], 64) as usize,
            image_token_id: i(&v["image_token_id"], 151655) as u32,
            vision_start_id: i(&v["vision_start_token_id"], 151652) as u32,
            vision_end_id: i(&v["vision_end_token_id"], 151653) as u32,
            group_size: i(&v["quantization"]["group_size"], 64) as i32,
            vision: VisionConfig::from_json(&v["vision_config"]),
        })
    }
}

/// A built H3 request (text_encoder.build_request).
pub struct Request {
    pub ids: Vec<u32>,
    pub tags: Vec<i32>,
    pub vision: Option<(Vec<f32>, Vec<[i32; 3]>)>,
}

pub struct TextEncoder {
    pub dir: PathBuf,
    pub assets: PathBuf,
    pub cfg: TextEncoderConfig,
    pub num_layers: usize,
    shards_by_key: HashMap<String, PathBuf>,
    pub all_shards: Vec<PathBuf>,
    tokenizer: Option<Tokenizer>,
    pub verbose: bool,
    /// Optional cap on vision processor `max_pixels` (e.g. final video canvas H*W).
    pub vision_max_pixels: Option<i64>,
}

/// QuantizedLinear (or dense Linear) for an `nn.quantize`d module: bits inferred from the packed shapes.
fn qlinear(w: &Weights, p: &str, group: i32) -> Result<Linear> {
    let wt = w.get(&format!("{p}.weight"))?;
    let in_features = match w.opt(&format!("{p}.scales")) { Some(s) => s.shape()[1] * group, None => wt.shape()[1] };
    Linear::load(w, p, in_features)
}

/// Floating tensors -> bf16 (text_encoder._load_weights: `tensor.astype(dtype)`), packed uint32 untouched.
fn cast_bf16(w: &mut Weights) -> Result<()> {
    for v in w.map.values_mut() {
        if matches!(v.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Float64) { *v = v.as_dtype(Dtype::Bfloat16).map_err(e)?; }
    }
    Ok(())
}

struct Layer {
    in_norm: Array, post_norm: Array, q_norm: Array, k_norm: Array,
    q: Linear, k: Linear, v: Linear, o: Linear, gate: Linear, up: Linear, down: Linear,
}

impl TextEncoder {
    /// `dir` = the text encoder (FL2VA/text_encoder); `assets` = the release root holding tokenizer/ and processor/.
    pub fn new(dir: &Path, assets: &Path) -> Result<Self> {
        let cfg = TextEncoderConfig::load(dir)?;
        if cfg.full_layers <= TEXT_ENCODER_LAYER {
            bail!("MiniMax-H3 conditions on hidden_states[{TEXT_ENCODER_LAYER}] but the checkpoint has only {} layers", cfg.full_layers);
        }
        let mut all_shards: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|x| x.ok().map(|x| x.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
        all_shards.sort();
        if all_shards.is_empty() { bail!("No safetensors in {}", dir.display()); }
        let mut shards_by_key = HashMap::new();
        let idx = dir.join("model.safetensors.index.json");
        if idx.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&idx)?)?;
            for (k, f) in v["weight_map"].as_object().ok_or_else(|| anyhow!("bad index"))? {
                if let Some(f) = f.as_str() { shards_by_key.insert(k.clone(), dir.join(f)); }
            }
        } else {
            for p in &all_shards { for k in crate::weights::read_header(p)?.into_keys() { shards_by_key.insert(k, p.clone()); } }
        }
        Ok(Self { dir: dir.to_path_buf(), assets: assets.to_path_buf(), cfg, num_layers: TEXT_ENCODER_LAYER, shards_by_key, all_shards, tokenizer: None, verbose: true, vision_max_pixels: None })
    }

    pub fn tokenizer(&mut self) -> Result<&Tokenizer> {
        if self.tokenizer.is_none() {
            let t = self.assets.join("tokenizer").join("tokenizer.json");
            let t = if t.exists() { t } else { self.dir.join("tokenizer.json") };
            self.tokenizer = Some(Tokenizer::load(&t)?);
        }
        Ok(self.tokenizer.as_ref().unwrap())
    }

    /// Tensors whose key starts with `prefix`, opened from only the shards that hold them, floats cast to bf16.
    fn tensors(&self, prefix: &str) -> Result<Weights> {
        let files: BTreeSet<PathBuf> = self.shards_by_key.iter().filter(|(k, _)| k.starts_with(prefix)).map(|(_, f)| f.clone()).collect();
        if files.is_empty() { bail!("no tensors `{prefix}*` in {}", self.dir.display()); }
        let files: Vec<PathBuf> = files.into_iter().collect();
        let mut w = Weights::load_files(&files)?;
        w.map.retain(|k, _| k.starts_with(prefix));
        cast_bf16(&mut w)?;
        Ok(w)
    }

    /// text_encoder.build_request: per image `"<Picture i>: "` (TEXT) + vision block (VIDEO), then the prompt.
    pub fn build_request(&mut self, prompt: &str, images: &[RgbImage]) -> Result<Request> {
        let (start, pad, end) = (self.cfg.vision_start_id, self.cfg.image_token_id, self.cfg.vision_end_id);
        let mut ids = vec![]; let mut tags = vec![];
        let mut vision_inputs = None;
        if !images.is_empty() {
            let mut pcfg = ProcessorConfig::load(&self.assets.join("processor"))?;
            if let Ok(v) = std::env::var("H3_VISION_MAX_PIXELS") {
                if let Ok(n) = v.parse::<i64>() {
                    if n > 0 { pcfg.max_pixels = n.max(pcfg.min_pixels); }
                }
            } else if let Some(cap) = self.vision_max_pixels {
                if cap > 0 && cap < pcfg.max_pixels {
                    pcfg.max_pixels = cap.max(pcfg.min_pixels);
                }
            }
            let (pv, grids) = vision::preprocess(images, &pcfg)?;
            let merge = (pcfg.merge_size * pcfg.merge_size) as i32;
            let tok = self.tokenizer()?;
            for (i, g) in grids.iter().enumerate() {
                let n = (g[0] * g[1] * g[2]) / merge;
                let label = tok.encode(&format!("<Picture {}>: ", i + 1))?;
                tags.extend(std::iter::repeat_n(TAG_TEXT, label.len()));
                ids.extend(label);
                ids.push(start); ids.extend(std::iter::repeat_n(pad, n as usize)); ids.push(end);
                tags.extend(std::iter::repeat_n(TAG_VIDEO, n as usize + 2));
            }
            vision_inputs = Some((pv, grids));
        }
        let p = self.tokenizer()?.encode(prompt)?;
        tags.extend(std::iter::repeat_n(TAG_TEXT, p.len()));
        ids.extend(p);
        Ok(Request { ids, tags, vision: vision_inputs })
    }

    /// QuantizedEmbedding: dequantize(w[ids], s[ids], b[ids]) -> (1, L, hidden) in the scales dtype.
    fn embed(&self, ids: &[u32]) -> Result<Array> {
        let w = self.tensors(&format!("{LM}.embed_tokens."))?;
        let ida = Array::from_slice(&ids.iter().map(|&x| x as i32).collect::<Vec<_>>(), &[1, ids.len() as i32]);
        let wt = w.get(&format!("{LM}.embed_tokens.weight"))?;
        let out = match w.opt(&format!("{LM}.embed_tokens.scales")) {
            Some(s) => {
                let b = w.get(&format!("{LM}.embed_tokens.biases"))?;
                let g = self.cfg.group_size;
                let bits = wt.shape()[1] * 32 / (s.shape()[1] * g);
                let wr = wt.take_axis(&ida, 0).map_err(e)?;
                let sr = s.take_axis(&ida, 0).map_err(e)?;
                let br = b.take_axis(&ida, 0).map_err(e)?;
                ops::dequantize(&wr, &sr, Some(&br), ops::DequantizeOptions { mode: ops::QuantizationMode::Affine, group_size: Some(g), bits: Some(bits) }).map_err(e)?
            }
            None => wt.take_axis(&ida, 0).map_err(e)?,
        };
        out.eval().map_err(e)?;
        Ok(out)
    }

    fn load_layer(&self, i: usize) -> Result<Layer> {
        let p = format!("{LM}.layers.{i}");
        let w = self.tensors(&format!("{p}."))?;
        let g = self.cfg.group_size;
        Ok(Layer {
            in_norm: w.get(&format!("{p}.input_layernorm.weight"))?,
            post_norm: w.get(&format!("{p}.post_attention_layernorm.weight"))?,
            q_norm: w.get(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: w.get(&format!("{p}.self_attn.k_norm.weight"))?,
            q: qlinear(&w, &format!("{p}.self_attn.q_proj"), g)?,
            k: qlinear(&w, &format!("{p}.self_attn.k_proj"), g)?,
            v: qlinear(&w, &format!("{p}.self_attn.v_proj"), g)?,
            o: qlinear(&w, &format!("{p}.self_attn.o_proj"), g)?,
            gate: qlinear(&w, &format!("{p}.mlp.gate_proj"), g)?,
            up: qlinear(&w, &format!("{p}.mlp.up_proj"), g)?,
            down: qlinear(&w, &format!("{p}.mlp.down_proj"), g)?,
        })
    }

    fn layer_forward(&self, l: &Layer, x: &Array, rope: &Rope) -> Result<Array> {
        let c = &self.cfg;
        let (b, n) = (x.shape()[0], x.shape()[1]);
        let h = fast::rms_norm(x, Some(&l.in_norm), c.eps).map_err(e)?;
        let perm = [0, 2, 1, 3];
        let q = l.q.forward(&h)?.reshape(&[b, n, c.heads, c.head_dim]).map_err(e)?;
        let q = fast::rms_norm(&q, Some(&l.q_norm), c.eps).map_err(e)?.transpose_axes(&perm).map_err(e)?;
        let k = l.k.forward(&h)?.reshape(&[b, n, c.kv_heads, c.head_dim]).map_err(e)?;
        let k = fast::rms_norm(&k, Some(&l.k_norm), c.eps).map_err(e)?.transpose_axes(&perm).map_err(e)?;
        let v = l.v.forward(&h)?.reshape(&[b, n, c.kv_heads, c.head_dim]).map_err(e)?.transpose_axes(&perm).map_err(e)?;
        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;
        let scale = (c.head_dim as f64).powf(-0.5) as f32;
        let o = if n > 1 {
            fast::scaled_dot_product_attention(&q, &k, &v, scale, fast::ScaledDotProductAttentionMask::Causal, None).map_err(e)?
        } else {
            fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None).map_err(e)?
        };
        let o = o.transpose_axes(&perm).map_err(e)?.reshape(&[b, n, -1]).map_err(e)?;
        let hh = x.add(l.o.forward(&o)?).map_err(e)?;
        let m = fast::rms_norm(&hh, Some(&l.post_norm), c.eps).map_err(e)?;
        let act = mlx_rs::nn::silu(l.gate.forward(&m)?).map_err(e)?.multiply(l.up.forward(&m)?).map_err(e)?;
        hh.add(l.down.forward(&act)?).map_err(e)
    }

    /// text_encoder.encode: request -> (embeds (1, L, hidden) bf16, tags).
    pub fn encode(&mut self, prompt: &str, images: &[RgbImage]) -> Result<(Array, Vec<i32>)> {
        let req = self.build_request(prompt, images)?;
        if crate::nnx::dump_on() {
            let n = req.ids.len() as i32;
            rec("te.ids", &Array::from_slice(&req.ids.iter().map(|&x| x as i32).collect::<Vec<_>>(), &[n]));
            rec("te.tags", &Array::from_slice(&req.tags, &[n]));
        }
        let emb = self.encode_request(&req)?;
        Ok((emb, req.tags))
    }

    pub fn encode_request(&self, req: &Request) -> Result<Array> {
        let c = &self.cfg;
        let l = req.ids.len();
        if l == 0 { bail!("empty request (no tokens)"); }
        let t0 = std::time::Instant::now();
        let mut h = self.embed(&req.ids)?;
        rec("te.embed", &h);
        let mut deep: Vec<Array> = vec![];
        let mut pad_pos: Vec<i32> = vec![];
        let mut grids: Vec<[i32; 3]> = vec![];
        if let Some((pv, g)) = &req.vision {
            grids = g.clone();
            let w = self.tensors("vision_tower.")?;
            let tower = VisionTower::load(&w, c.vision.clone())?;
            mlx_rs::transforms::eval(w.map.values()).map_err(e)?;
            let patch_dim = c.vision.in_channels * c.vision.temporal_patch * c.vision.patch * c.vision.patch;
            let n = pv.len() as i32 / patch_dim;
            let pv32 = Array::from_slice(pv, &[n, patch_dim]);
            rec("vis.pixel_values", &pv32);
            let pva = pv32.as_dtype(Dtype::Bfloat16).map_err(e)?;
            let (hidden, ds) = tower.forward(&pva, &grids)?;
            mlx_rs::transforms::eval(std::iter::once(&hidden).chain(ds.iter())).map_err(e)?;
            drop(tower); drop(w);
            mlx_rs::memory::clear_cache().map_err(e)?;
            pad_pos = req.ids.iter().enumerate().filter(|(_, t)| **t == c.image_token_id).map(|(i, _)| i as i32).collect();
            if pad_pos.len() as i32 != hidden.shape()[0] {
                bail!("{} image tokens but {} patch embeddings", pad_pos.len(), hidden.shape()[0]);
            }
            // inputs_embeds[:, positions, :] = hidden.astype(inputs_embeds.dtype)[None]
            h = scatter_rows(&h, &pad_pos, &hidden.as_dtype(h.dtype()).map_err(e)?)?;
            rec("te.inputs_embeds", &h);
            deep = ds;
            if self.verbose { eprintln!("[text encoder] vision tower: {} patches -> {} rows, {:.1}s", n, pad_pos.len(), t0.elapsed().as_secs_f64()); }
        }
        let _ = mlx_rs::memory::set_cache_limit(0);
        let rope = Rope::new(c, &req.ids, if grids.is_empty() { None } else { Some(&grids) })?;
        rec("te.position_ids", &rope.position_ids);
        for i in 0..self.num_layers {
            if crate::diag::stopped() { break; }
            let layer = self.load_layer(i)?;
            h = self.layer_forward(&layer, &h, &rope)?;
            if i < deep.len() {
                // _deepstack_process: h[pad positions] += deepstack[i]
                let idx = Array::from_slice(&pad_pos, &[pad_pos.len() as i32]);
                let cur = h.take_axis(&idx, 1).map_err(e)?;
                let upd = cur.add(deep[i].expand_dims(0).map_err(e)?).map_err(e)?;
                h = scatter_rows(&h, &pad_pos, &upd.squeeze_axes(&[0]).map_err(e)?)?;
            }
            h.eval().map_err(e)?;
            rec(&format!("te.layer{i}"), &h);
            drop(layer);
            mlx_rs::memory::clear_cache().map_err(e)?;
            if self.verbose && (i + 1) % 10 == 0 { eprintln!("[text encoder] layer {}/{} ({:.1}s)", i + 1, self.num_layers, t0.elapsed().as_secs_f64()); }
        }
        mlx_rs::memory::clear_cache().map_err(e)?;
        Ok(h)
    }
}

/// `h[:, pos, :] = rows` for (1, L, D) `h` and (len(pos), D) `rows` by an exact gather over [h; rows].
fn scatter_rows(h: &Array, pos: &[i32], rows: &Array) -> Result<Array> {
    let l = h.shape()[1];
    let mut idx: Vec<i32> = (0..l).collect();
    for (k, &p) in pos.iter().enumerate() { idx[p as usize] = l + k as i32; }
    let all = ops::concatenate(&[h.squeeze_axes(&[0]).map_err(e)?, rows.clone()], 0).map_err(e)?;
    all.take_axis(Array::from_slice(&idx, &[l]), 0).map_err(e)?.expand_dims(0).map_err(e)
}

// ------------------------------------------------------------------------------------------------
/// get_rope_index (+ the interleaved M-RoPE position selector) and the fused apply.
#[allow(dead_code)]
pub struct Rope {
    pub position_ids: Array, pub ndim: usize, inv_freq: Array, selector: Array, rotary_dim: i32,
    #[cfg(not(feature = "metal"))]
    cos: Array,
    #[cfg(not(feature = "metal"))]
    sin: Array,
}

/// LanguageModel.get_rope_index for one row without attention mask -> (3, L) positions.
pub fn rope_index_3d(ids: &[u32], grids: &[[i32; 3]], image_id: u32, vision_start: u32, merge: i32) -> Vec<[i32; 3]> {
    let n = ids.len();
    let mut out: Vec<[i32; 3]> = Vec::with_capacity(n);
    let image_nums = ids.windows(2).filter(|w| w[0] == vision_start && w[1] == image_id).count();
    let mut st = 0usize;
    let mut next = 0i32; // llm_pos_ids_list[-1].max() + 1
    for gi in 0..image_nums {
        let ed = (st..n).find(|&i| ids[i] == image_id).unwrap_or(n);
        let g = grids[gi];
        let (t, h, w) = (g[0], g[1] / merge, g[2] / merge);
        let text_len = ed - st;
        let st_idx = next;
        for k in 0..text_len as i32 { out.push([st_idx + k; 3]); }
        let base = text_len as i32 + st_idx;
        let mut mx = i32::MIN;
        for ti in 0..t { for hi in 0..h { for wi in 0..w {
            let p = [ti + base, hi + base, wi + base];
            mx = mx.max(p[0]).max(p[1]).max(p[2]);
            out.push(p);
        } } }
        next = mx + 1;
        st = ed + (t * h * w) as usize;
    }
    if st < n {
        for k in 0..(n - st) as i32 { out.push([next + k; 3]); }
    }
    out
}

impl Rope {
    pub fn new(c: &TextEncoderConfig, ids: &[u32], grids: Option<&[[i32; 3]]>) -> Result<Self> {
        let l = ids.len() as i32;
        let dim = c.head_dim;
        // compute_inv_freq: 1 / (base ** (arange(0, dim, 2) f32 / dim))
        let ar = Array::arange::<_, f32>(0, dim, 2).map_err(e)?.divide(Array::from_int(dim)).map_err(e)?;
        let inv_freq = Array::from_f32(1.0).divide(ops::power(Array::from_f32(c.rope_theta as f32), &ar).map_err(e)?).map_err(e)?;
        let half = (dim / 2) as usize;
        let mut sel = vec![0i32; half];
        for (d, off) in [(1usize, 1usize), (2, 2)] {
            let lim = (c.mrope_section.get(d).copied().unwrap_or(0) * 3).min(half);
            let mut i = off;
            while i < lim { sel[i] = d as i32; i += 3; }
        }
        let selector = Array::from_slice(&sel, &[half as i32]);
        let (position_ids, ndim) = match grids {
            None => (Array::arange::<_, i32>(None, l, None).map_err(e)?.reshape(&[1, l]).map_err(e)?, 2),
            Some(g) => {
                let p = rope_index_3d(ids, g, c.image_token_id, c.vision_start_id, c.vision.merge);
                if p.len() != ids.len() { bail!("rope index length {} != {}", p.len(), ids.len()); }
                let mut flat = vec![0i32; 3 * p.len()];
                for (t, v) in p.iter().enumerate() { for a in 0..3 { flat[a * p.len() + t] = v[a]; } }
                (Array::from_slice(&flat, &[3, 1, l]), 3)
            }
        };
        #[cfg(not(feature = "metal"))]
        let (cos, sin) = {
            let angle = if ndim == 2 {
                position_ids.as_dtype(Dtype::Float32).map_err(e)?.expand_dims(-1).map_err(e)?.multiply(&inv_freq).map_err(e)?
            } else {
                let p = position_ids.take_axis(&selector, 0).map_err(e)?.transpose_axes(&[1, 2, 0]).map_err(e)?;
                p.as_dtype(Dtype::Float32).map_err(e)?.multiply(&inv_freq).map_err(e)?
            };
            let c0 = angle.cos().map_err(e)?.expand_dims(1).map_err(e)?;
            let s0 = angle.sin().map_err(e)?.expand_dims(1).map_err(e)?;
            let cos = ops::concatenate(&[c0.clone(), c0], -1).map_err(e)?;
            let sin = ops::concatenate(&[s0.clone(), s0], -1).map_err(e)?;
            mlx_rs::transforms::eval([&inv_freq, &selector, &position_ids, &cos, &sin]).map_err(e)?;
            (cos, sin)
        };
        #[cfg(feature = "metal")]
        mlx_rs::transforms::eval([&inv_freq, &selector, &position_ids]).map_err(e)?;
        Ok(Self {
            position_ids, ndim, inv_freq, selector, rotary_dim: dim,
            #[cfg(not(feature = "metal"))]
            cos,
            #[cfg(not(feature = "metal"))]
            sin,
        })
    }

    pub fn apply(&self, x: &Array) -> Result<Array> {
        #[cfg(feature = "metal")]
        { return self.apply_kernel(x); }
        #[cfg(not(feature = "metal"))]
        { return self.apply_reference(x); }
    }

    /// rope_utils._mrope_apply (pure MLX; the Linux CPU build uses this, the Mac uses the kernel).
    #[cfg(not(feature = "metal"))]
    fn apply_reference(&self, x: &Array) -> Result<Array> {
        let xf = x.as_dtype(Dtype::Float32).map_err(e)?;
        let hd = *xf.shape().last().unwrap();
        let (x_rot, x_pass) = if self.rotary_dim < hd {
            let parts = xf.split_at_indices(&[self.rotary_dim], -1).map_err(e)?;
            (parts[0].clone(), Some(parts[1].clone()))
        } else {
            (xf, None)
        };
        let hv = x_rot.split_equal(2, -1).map_err(e)?;
        let rot = ops::concatenate(&[hv[1].negative().map_err(e)?, hv[0].clone()], -1).map_err(e)?;
        let out = x_rot.multiply(&self.cos).map_err(e)?.add(rot.multiply(&self.sin).map_err(e)?).map_err(e)?;
        let out = match x_pass {
            Some(pass) => ops::concatenate(&[out, pass], -1).map_err(e)?,
            None => out,
        };
        out.as_dtype(x.dtype()).map_err(e)
    }

    #[cfg(feature = "metal")]
    fn apply_kernel(&self, x: &Array) -> Result<Array> {
        use mlx_rs::fast::{MetalKernelApplyOptions, MetalKernelOutput, TemplateArg};
        let k = mrope_kernel(self.rotary_dim, self.ndim)?;
        let sh = x.shape().to_vec();
        let half = self.rotary_dim / 2;
        let slots = half + sh[3] - self.rotary_dim;
        let work = sh[0] * sh[1] * sh[2] * slots;
        let dt = x.dtype();
        // SAFETY: rope_utils._fast_mrope_apply launch: one thread per (b, h, t, slot), every output element written.
        let out = unsafe {
            k.apply(&[x, &self.position_ids, &self.inv_freq, &self.selector], &[MetalKernelOutput { shape: sh.clone(), dtype: dt }],
                (work, 1, 1), (256, 1, 1),
                MetalKernelApplyOptions { template_args: vec![("T".into(), TemplateArg::Dtype(dt))], ..Default::default() })
        }.map_err(e)?;
        out.into_iter().next().ok_or_else(|| anyhow!("mrope kernel returned nothing"))
    }
}

#[cfg(feature = "metal")]
thread_local! {
    static MROPE: std::cell::RefCell<HashMap<(i32, usize), std::rc::Rc<mlx_rs::fast::MetalKernel>>> = std::cell::RefCell::new(HashMap::new());
}

/// rope_utils._mrope_apply_kernel(rotary_dim, position_ndim, "half_split"), source text verbatim.
#[cfg(feature = "metal")]
fn mrope_kernel(rotary_dim: i32, ndim: usize) -> Result<std::rc::Rc<mlx_rs::fast::MetalKernel>> {
    use mlx_rs::fast::{MetalKernel, MetalKernelOptions};
    if let Some(k) = MROPE.with_borrow(|m| m.get(&(rotary_dim, ndim)).cloned()) { return Ok(k); }
    let (position_expr, selector_source) = if ndim == 2 {
        ("position_ids[b * q_len + t]", "")
    } else {
        ("position_ids[(axis * q_bsz + b) * q_len + t]", "int axis = int(position_selector[freq_idx]);")
    };
    let pair_source = format!(r#"
        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        {selector_source}
        float pos = static_cast<float>({position_expr});
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        "#);
    let half = rotary_dim / 2;
    let source = format!(r#"
        uint elem = thread_position_in_grid.x;

        const int half_dim = {half};
        const int q_bsz = x_shape[0];
        const int q_heads = x_shape[1];
        const int q_len = x_shape[2];
        const int q_dim = x_shape[3];
        const int slots = half_dim + q_dim - {rotary_dim};
        const int work_size = q_bsz * q_heads * q_len * slots;

        if (elem >= uint(work_size)) {{
            return;
        }}

        int local = int(elem);
        int slot = local % slots;
        int tmp = local / slots;
        int t = tmp % q_len;
        tmp = tmp / q_len;
        int h = tmp % q_heads;
        int b = tmp / q_heads;
        int base = ((b * q_heads + h) * q_len + t) * q_dim;

        if (slot >= half_dim) {{
            int pass_d = {rotary_dim} + slot - half_dim;
            int pass_idx = base + pass_d;
            x_out[pass_idx] = x[pass_idx];
            return;
        }}

        {pair_source}

        int idx = base + d;
        float xv = static_cast<float>(x[idx]);
        float xp = static_cast<float>(x[base + pair_d]);
        x_out[idx] = static_cast<T>(xv * c - xp * s);
        x_out[base + pair_d] = static_cast<T>(xp * c + xv * s);
    "#);
    let name = format!("mrope_apply_half_split_{rotary_dim}_{ndim}d");
    let k = MetalKernel::new(&name, &["x", "position_ids", "inv_freq", "position_selector"], &["x_out"], &source,
        MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false }).map_err(e)?;
    let k = std::rc::Rc::new(k);
    MROPE.with_borrow_mut(|m| m.insert((rotary_dim, ndim), k.clone()));
    Ok(k)
}
