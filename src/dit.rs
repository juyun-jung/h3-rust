//! MiniMax-H3 DiT forward on mlx-rs, op-for-op mirror of minimax_h3_mlx/dit.py (dense path).
//!
//! Key names are the original checkpoint names (blocks.{i}.attn.qkv_proj ...). Quantized layers
//! are MLX affine `QuantizedLinear` layout: `weight` (uint32 packed, [out, in*bits/32]),
//! `scales` / `biases` ([out, in/group]), optional float `bias`.
use crate::config::{DiTConfig, QuantRecipe, MODALITY_NUM};
use crate::weights::Weights;
use anyhow::{anyhow, bail, Result};
use mlx_rs::ops::indexing::take_axis;
use mlx_rs::ops::{self, QuantizationMode, QuantizedMatmulOptions};
use mlx_rs::{fast, Array, Dtype};

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

/// A Python float scalar applied to an array of dtype `dt` (MLX weak-scalar semantics).
fn scalar(v: f32, dt: Dtype) -> Result<Array> { Array::from_f32(v).as_dtype(dt).map_err(e) }

pub fn silu(x: &Array) -> Result<Array> {
    x.multiply(ops::sigmoid(x).map_err(e)?).map_err(e)
}

// ------------------------------------------------------------------------------------------------
pub struct Linear {
    pub weight: Array,
    pub bias: Option<Array>,
    /// (scales, biases, group_size, bits) when quantized.
    pub quant: Option<(Array, Array, i32, i32)>,
    /// LoRA side-path terms (lora.py `_h3_lora_terms`); empty = plain layer (default).
    pub lora: std::cell::RefCell<Vec<crate::lora::Term>>,
}

impl Linear {
    pub fn load(w: &Weights, prefix: &str, in_features: i32) -> Result<Self> {
        let weight = w.get(&format!("{prefix}.weight"))?;
        let bias = w.opt(&format!("{prefix}.bias"));
        let quant = match w.opt(&format!("{prefix}.scales")) {
            None => None,
            Some(scales) => {
                let biases = w.get(&format!("{prefix}.biases"))?;
                let cols = weight.shape()[1];
                let groups = scales.shape()[1];
                if in_features % groups != 0 || (cols * 32) % in_features != 0 {
                    bail!("{prefix}: cannot infer quantization from weight {:?} scales {:?} in={in_features}",
                        weight.shape(), scales.shape());
                }
                Some((scales, biases, in_features / groups, cols * 32 / in_features))
            }
        };
        Ok(Self { weight, bias, quant, lora: Default::default() })
    }

    /// dit.py `param_dtype`: scales carry the compute dtype of a quantized layer.
    pub fn param_dtype(&self) -> Dtype {
        match &self.quant { Some((s, ..)) => s.dtype(), None => self.weight.dtype() }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let y = self.forward_base(x)?;
        let t = self.lora.borrow();
        if t.is_empty() { return Ok(y); }
        crate::lora::apply_terms(y, x, &t)
    }

    pub fn set_lora(&self, terms: Vec<crate::lora::Term>) { *self.lora.borrow_mut() = terms; }

    fn forward_base(&self, x: &Array) -> Result<Array> {
        match &self.quant {
            Some((scales, biases, group, bits)) => {
                let y = ops::quantized_matmul(x, &self.weight, scales, Some(biases), QuantizedMatmulOptions {
                    mode: QuantizationMode::Affine, group_size: Some(*group), bits: Some(*bits), transpose: true,
                }).map_err(e)?;
                match &self.bias { Some(b) => y.add(b).map_err(e), None => Ok(y) }
            }
            None => {
                let wt = self.weight.transpose().map_err(e)?;
                match &self.bias {
                    Some(b) => ops::addmm(b, x, &wt, None, None).map_err(e),
                    None => x.matmul(&wt).map_err(e),
                }
            }
        }
    }
}

pub struct RmsNorm { pub weight: Array, pub eps: f32 }
impl RmsNorm {
    pub fn load(w: &Weights, prefix: &str, eps: f64) -> Result<Self> {
        Ok(Self { weight: w.get(&format!("{prefix}.weight"))?, eps: eps as f32 })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> { fast::rms_norm(x, Some(&self.weight), self.eps).map_err(e) }
}

// ------------------------------------------------------------------------------------------------
pub fn timestep_embedding(t: &Array, dim: i32) -> Result<Array> {
    let half = dim / 2;
    let ar = Array::arange::<_, f32>(None, half, None).map_err(e)?;
    let exponent = Array::from_f32(-(10000.0f64.ln()) as f32).multiply(&ar).map_err(e)?;
    let exponent = exponent.divide(Array::from_f32(half as f32)).map_err(e)?;
    let emb = exponent.exp().map_err(e)?;
    let tt = t.as_dtype(Dtype::Float32).map_err(e)?.expand_dims(1).map_err(e)?;
    let emb = tt.multiply(emb.expand_dims(0).map_err(e)?).map_err(e)?;
    ops::concatenate(&[emb.cos().map_err(e)?, emb.sin().map_err(e)?], -1).map_err(e)
}

pub fn curve_timestep_condition(table: &Array, t: &Array) -> Result<Array> {
    let grid = table.shape()[0];
    let pos = ops::clip(t.as_dtype(Dtype::Float32).map_err(e)?, (0.0f32, 1.0f32)).map_err(e)?
        .multiply(Array::from_f32((grid - 1) as f32)).map_err(e)?;
    let lower = ops::minimum(pos.floor().map_err(e)?.as_dtype(Dtype::Int32).map_err(e)?, Array::from_int(grid - 2)).map_err(e)?;
    let frac = pos.subtract(lower.as_dtype(Dtype::Float32).map_err(e)?).map_err(e)?.expand_dims(1).map_err(e)?;
    let tab = table.as_dtype(Dtype::Float32).map_err(e)?;
    let lo = take_axis(&tab, &lower, 0).map_err(e)?;
    let hi = take_axis(&tab, lower.add(Array::from_int(1)).map_err(e)?, 0).map_err(e)?;
    lo.add(hi.subtract(&lo).map_err(e)?.multiply(frac).map_err(e)?).map_err(e)
}

/// RotaryPosEmbed3D: position_ids (S,3) -> cos, sin (S, 6n).
pub fn rope(cfg: &DiTConfig, position_ids: &Array) -> Result<(Array, Array)> {
    let n = cfg.rope_inv_freq_len;
    let ar = Array::arange::<_, f32>(0, 2 * n, 2).map_err(e)?.divide(Array::from_f32((2 * n) as f32)).map_err(e)?;
    let inv = Array::from_f32(1.0).divide(ops::power(Array::from_f32(cfg.rope_theta as f32), &ar).map_err(e)?).map_err(e)?;
    let pos = position_ids.as_dtype(Dtype::Float32).map_err(e)?;
    let s = pos.shape()[0];
    let freqs = pos.expand_dims(-1).map_err(e)?.multiply(inv.reshape(&[1, 1, -1]).map_err(e)?).map_err(e)?;
    // concatenate([f[:,0], f[:,1], f[:,2]], -1) == row-major reshape (S, 3n)
    let freqs = freqs.reshape(&[s, 3 * n]).map_err(e)?;
    let freqs = ops::concatenate(&[freqs.clone(), freqs], -1).map_err(e)?;
    Ok((freqs.cos().map_err(e)?, freqs.sin().map_err(e)?))
}

pub fn apply_rotary(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let rd = *cos.shape().last().unwrap();
    let hd = *x.shape().last().unwrap();
    let parts = ops::split_at_indices(x, &[rd], -1).map_err(e)?;
    let (x_rot, x_pass) = (&parts[0], &parts[1]);
    let dt = x.dtype();
    let prep = |a: &Array| -> Result<Array> {
        let a = if a.dtype() == dt { a.clone() } else { a.as_dtype(dt).map_err(e)? };
        if a.ndim() == 4 { Ok(a) } else { a.reshape(&[1, 1, -1, rd]).map_err(e) }
    };
    let (cos, sin) = (prep(cos)?, prep(sin)?);
    let h = ops::split_at_indices(x_rot, &[rd / 2], -1).map_err(e)?;
    let rotated = ops::concatenate(&[h[1].negative().map_err(e)?, h[0].clone()], -1).map_err(e)?;
    let out = x_rot.multiply(&cos).map_err(e)?.add(rotated.multiply(&sin).map_err(e)?).map_err(e)?;
    if hd == rd { return Ok(out); }
    ops::concatenate(&[out, x_pass.clone()], -1).map_err(e)
}

// ------------------------------------------------------------------------------------------------
/// Sol-Attn context for one attention call: Eager = dit.Attention's runtime check per block;
/// Traced = inside a compiled Sol block (inputs as arrays, density written to the cell).
#[derive(Clone, Copy)]
pub enum SolCtx<'a> {
    Eager(&'a crate::sol::SolRuntime, usize),
    Traced(&'a crate::sol::SolArgs, &'a std::cell::RefCell<Option<Array>>),
    Vsa(&'a crate::vsa::VsaRuntime, usize),
    VsaTraced(&'a crate::vsa::VsaArgs),
}

pub struct Attention {
    pub heads: i32, pub head_dim: i32, pub scale: f32,
    pub qkv_proj: Linear, pub q_norm: RmsNorm, pub k_norm: RmsNorm, pub out_proj: Linear,
    pub to_gate_compress: Option<Linear>,
}
impl Attention {
    pub fn load(w: &Weights, p: &str, c: &DiTConfig) -> Result<Self> {
        let to_gate_compress = if w.opt(&format!("{p}.to_gate_compress.weight")).is_some() {
            Some(Linear::load(w, &format!("{p}.to_gate_compress"), c.hidden_size)?)
        } else { None };
        Ok(Self {
            heads: c.num_attention_heads, head_dim: c.attention_head_dim,
            scale: (c.attention_head_dim as f64).powf(-0.5) as f32,
            qkv_proj: Linear::load(w, &format!("{p}.qkv_proj"), c.hidden_size)?,
            q_norm: RmsNorm::load(w, &format!("{p}.q_norm"), c.qk_norm_eps)?,
            k_norm: RmsNorm::load(w, &format!("{p}.k_norm"), c.qk_norm_eps)?,
            out_proj: Linear::load(w, &format!("{p}.out_proj"), c.inner_dim())?,
            to_gate_compress,
        })
    }
    pub fn forward(&self, x: &Array, rotary: Option<(&Array, &Array)>, mask: Option<&Array>) -> Result<Array> {
        self.forward_ex(x, rotary, mask, None)
    }
    /// `sol`: (runtime, block_index) - dit.Attention's Sol branch (B == 1, no mask, block not in
    /// dense_blocks, finite tau); otherwise, and on a kernel fallback, the dense SDPA call.
    pub fn forward_ex(&self, x: &Array, rotary: Option<(&Array, &Array)>, mask: Option<&Array>, sol: Option<SolCtx<'_>>) -> Result<Array> {
        let (b, s) = (x.shape()[0], x.shape()[1]);
        // per-head interleaved rows: (..., heads, 3, head_dim)
        let qkv = self.qkv_proj.forward(x)?.reshape(&[b, s, self.heads, 3, self.head_dim]).map_err(e)?;
        let p = ops::split_equal(&qkv, 3, 3).map_err(e)?;
        let sq = |a: &Array| a.squeeze_axes(&[3]).map_err(e);
        let (q, k, v) = (sq(&p[0])?, sq(&p[1])?, sq(&p[2])?);
        let perm = [0, 2, 1, 3];
        let mut q = self.q_norm.forward(&q)?.transpose_axes(&perm).map_err(e)?;
        let mut k = self.k_norm.forward(&k)?.transpose_axes(&perm).map_err(e)?;
        let v = v.transpose_axes(&perm).map_err(e)?;
        if let Some((c, sn)) = rotary {
            q = apply_rotary(&q, c, sn)?;
            k = apply_rotary(&k, c, sn)?;
        }
        let scale64 = (self.head_dim as f64).powf(-0.5);
        let sparse = match sol {
            Some(SolCtx::Vsa(rt, bi)) if mask.is_none() && b == 1 && rt.use_for(bi, s as usize) => {
                let gate = match &self.to_gate_compress {
                    Some(g) => Some(g.forward(x)?.reshape(&[b, s, self.heads, self.head_dim]).map_err(e)?.transpose_axes(&perm).map_err(e)?),
                    None => None,
                };
                Some(rt.attention(&q, &k, &v, scale64, gate.as_ref())?)
            }
            Some(SolCtx::Vsa(rt, _)) if mask.is_none() && b == 1 => { rt.dense_calls.set(rt.dense_calls.get() + 1); None }
            Some(SolCtx::VsaTraced(args)) => {
                let gate = match &self.to_gate_compress {
                    Some(g) => Some(g.forward(x)?.reshape(&[b, s, self.heads, self.head_dim]).map_err(e)?.transpose_axes(&perm).map_err(e)?),
                    None => None,
                };
                Some(args.attention(&q, &k, &v, scale64, gate.as_ref(), true)?)
            }
            Some(SolCtx::Eager(rt, bi)) if mask.is_none() && b == 1 && rt.use_for(bi, s as usize) =>
                rt.attention(&q, &k, &v, scale64)?,
            Some(SolCtx::Eager(rt, _)) if mask.is_none() && b == 1 => { rt.dense_calls.set(rt.dense_calls.get() + 1); None }
            // compiled block: the caller already decided this block is a Sol block
            Some(SolCtx::Traced(args, dens)) => {
                if !crate::sol::kernel_verified(q.dtype()) { bail!("Sol kernel not verified for {:?}", q.dtype()); }
                let (o, d) = args.attention(&q, &k, &v, scale64)?;
                *dens.borrow_mut() = Some(d);
                Some(o)
            }
            _ => None,
        };
        let out = match (sparse, mask) {
            (Some(o), _) => o,
            (None, Some(m)) => fast::scaled_dot_product_attention(&q, &k, &v, self.scale, m, None).map_err(e)?,
            (None, None) => fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None, None).map_err(e)?,
        };
        let out = out.transpose_axes(&perm).map_err(e)?.reshape(&[b, s, self.heads * self.head_dim]).map_err(e)?;
        self.out_proj.forward(&out.as_dtype(x.dtype()).map_err(e)?)
    }
}

pub struct FeedForward { pub fc1: Linear, pub fc2: Linear, pub ffn: i32 }
impl FeedForward {
    pub fn load(w: &Weights, p: &str, c: &DiTConfig) -> Result<Self> {
        Ok(Self {
            fc1: Linear::load(w, &format!("{p}.fc1"), c.hidden_size)?,
            fc2: Linear::load(w, &format!("{p}.fc2"), c.ffn_hidden_size)?,
            ffn: c.ffn_hidden_size,
        })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let fused = self.fc1.forward(x)?;
        let gv = ops::split_at_indices(&fused, &[self.ffn], -1).map_err(e)?;
        self.fc2.forward(&silu(&gv[0])?.multiply(&gv[1]).map_err(e)?)
    }
}

/// Six modulation tables (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp),
/// each (T*MODALITY_NUM, hidden).
pub type Modulation = Vec<Array>;

pub struct AdaLn { pub linear: Linear, pub hidden: i32, pub apply_silu: bool }
impl AdaLn {
    pub fn forward(&self, temb: &Array) -> Result<Modulation> {
        let h = if self.apply_silu { silu(temb)? } else { temb.clone() };
        let h = self.linear.forward(&h.as_dtype(self.linear.param_dtype()).map_err(e)?)?
            .reshape(&[-1, 6 * self.hidden]).map_err(e)?;
        ops::split_equal(&h, 6, -1).map_err(e)
    }
}

pub struct TransformerBlock {
    pub norm1: RmsNorm, pub attn: Attention, pub norm2: RmsNorm, pub mlp: FeedForward,
    pub adaln_proj: Option<AdaLn>,
}
type LinearKey = (bool, Option<(i32, i32)>, usize);
type ChunkQkvKey = (LinearKey, bool, LinearKey);
type ChunkMlpKey = (LinearKey, LinearKey, LinearKey);

#[derive(Default)]
pub struct ChunkCompiledCache {
    qkv: std::collections::HashMap<ChunkQkvKey, CompiledBlock>,
    mlp: std::collections::HashMap<ChunkMlpKey, CompiledBlock>,
}

fn pack_linear(l: &Linear, lora_override: Option<&[crate::lora::Term]>, out: &mut Vec<Array>) -> LinearKey {
    out.push(l.weight.clone());
    let has_bias = if let Some(b) = &l.bias { out.push(b.clone()); true } else { false };
    let qspec = if let Some((s, b, g, bits)) = &l.quant {
        out.push(s.clone());
        out.push(b.clone());
        Some((*g, *bits))
    } else { None };
    let n_lora = if let Some(terms) = lora_override {
        for t in terms {
            out.push(t.a.clone());
            out.push(t.b.clone());
            out.push(match &t.s { Some(s) => s.clone(), None => Array::from_f32(t.scale) });
        }
        terms.len()
    } else {
        let terms = l.lora.borrow();
        for t in terms.iter() {
            out.push(t.a.clone());
            out.push(t.b.clone());
            out.push(match &t.s { Some(s) => s.clone(), None => Array::from_f32(t.scale) });
        }
        terms.len()
    };
    (has_bias, qspec, n_lora)
}

fn unpack_linear(args: &[Array], cur: &mut usize, key: LinearKey) -> Linear {
    let (has_bias, qspec, n_lora) = key;
    let weight = args[*cur].clone(); *cur += 1;
    let bias = if has_bias { let b = args[*cur].clone(); *cur += 1; Some(b) } else { None };
    let quant = qspec.map(|(g, bits)| {
        let s = args[*cur].clone(); *cur += 1;
        let b = args[*cur].clone(); *cur += 1;
        (s, b, g, bits)
    });
    let mut terms = Vec::with_capacity(n_lora);
    for _ in 0..n_lora {
        let a = args[*cur].clone(); *cur += 1;
        let b = args[*cur].clone(); *cur += 1;
        let s = args[*cur].clone(); *cur += 1;
        terms.push(crate::lora::Term { a, b, scale: 0.0, s: Some(s) });
    }
    Linear { weight, bias, quant, lora: std::cell::RefCell::new(terms) }
}

fn make_compiled_chunk_qkv(cfg: DiTConfig, key: ChunkQkvKey) -> CompiledBlock {
    let (qkv_key, need_gate, gate_key) = key;
    let f = move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
        let ex = |x: anyhow::Error| mlx_rs::error::Exception::custom(x.to_string());
        let (x_c, idx_c, m0, m1, cos_c, sin_c) = (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5]);
        let norm1 = RmsNorm { weight: args[6].clone(), eps: cfg.norm_eps as f32 };
        let q_norm = RmsNorm { weight: args[7].clone(), eps: cfg.qk_norm_eps as f32 };
        let k_norm = RmsNorm { weight: args[8].clone(), eps: cfg.qk_norm_eps as f32 };
        let mut cur = 9;
        let qkv_proj = unpack_linear(args, &mut cur, qkv_key);
        let gate_proj = if need_gate { Some(unpack_linear(args, &mut cur, gate_key)) } else { None };

        let (b, clen) = (x_c.shape()[0], x_c.shape()[1]);
        let perm = [0, 2, 1, 3];
        let shift_msa = take_axis(m0, idx_c, 0)?;
        let scale_msa = take_axis(m1, idx_c, 0)?;
        let one = scalar(1.0, scale_msa.dtype()).map_err(ex)?;
        let h_c = norm1.forward(x_c).map_err(ex)?.multiply(one.add(&scale_msa)?)?.add(&shift_msa)?;
        let qkv_c = qkv_proj.forward(&h_c).map_err(ex)?
            .reshape(&[b, clen, cfg.num_attention_heads, 3, cfg.attention_head_dim])?;
        let p = ops::split_equal(&qkv_c, 3, 3)?;
        let (q_c, k_c, v_c) = (p[0].squeeze_axes(&[3])?, p[1].squeeze_axes(&[3])?, p[2].squeeze_axes(&[3])?);
        let q_c = apply_rotary(&q_norm.forward(&q_c).map_err(ex)?.transpose_axes(&perm)?, cos_c, sin_c).map_err(ex)?;
        let k_c = apply_rotary(&k_norm.forward(&k_c).map_err(ex)?.transpose_axes(&perm)?, cos_c, sin_c).map_err(ex)?;
        let v_c = v_c.transpose_axes(&perm)?;
        if let Some(gp) = gate_proj {
            let g_c = gp.forward(&h_c).map_err(ex)?
                .reshape(&[b, clen, cfg.num_attention_heads, cfg.attention_head_dim])?
                .transpose_axes(&perm)?;
            Ok(vec![q_c, k_c, v_c, g_c])
        } else {
            Ok(vec![q_c, k_c, v_c])
        }
    };
    let mut c = mlx_rs::transforms::compile::compile(f, false);
    Box::new(move |a: &[Array]| c(a))
}

fn make_compiled_chunk_mlp(cfg: DiTConfig, key: ChunkMlpKey) -> CompiledBlock {
    let (out_key, fc1_key, fc2_key) = key;
    let f = move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
        let ex = |x: anyhow::Error| mlx_rs::error::Exception::custom(x.to_string());
        let (x_c, ao_c, idx_c, m2, m3, m4, m5) = (&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6]);
        let norm2 = RmsNorm { weight: args[7].clone(), eps: cfg.norm_eps as f32 };
        let mut cur = 8;
        let out_proj = unpack_linear(args, &mut cur, out_key);
        let fc1 = unpack_linear(args, &mut cur, fc1_key);
        let fc2 = unpack_linear(args, &mut cur, fc2_key);

        let (b, clen) = (x_c.shape()[0], x_c.shape()[1]);
        let perm = [0, 2, 1, 3];
        let ao = ao_c.transpose_axes(&perm)?
            .reshape(&[b, clen, cfg.num_attention_heads * cfg.attention_head_dim])?
            .as_dtype(x_c.dtype())?;
        let gate_msa = take_axis(m2, idx_c, 0)?;
        let x_mid = x_c.add(gate_msa.multiply(out_proj.forward(&ao).map_err(ex)?)?)?;

        let shift_mlp = take_axis(m3, idx_c, 0)?;
        let scale_mlp = take_axis(m4, idx_c, 0)?;
        let gate_mlp = take_axis(m5, idx_c, 0)?;
        let one = scalar(1.0, scale_mlp.dtype()).map_err(ex)?;
        let h_c = norm2.forward(&x_mid).map_err(ex)?.multiply(one.add(&scale_mlp)?)?.add(&shift_mlp)?;
        let fused = fc1.forward(&h_c).map_err(ex)?;
        let gv = ops::split_at_indices(&fused, &[cfg.ffn_hidden_size], -1)?;
        let act = silu(&gv[0]).map_err(ex)?.multiply(&gv[1])?;
        let mlp = fc2.forward(&act).map_err(ex)?;
        Ok(vec![x_mid.add(gate_mlp.multiply(&mlp)?)?])
    };
    let mut c = mlx_rs::transforms::compile::compile(f, false);
    Box::new(move |a: &[Array]| c(a))
}

impl TransformerBlock {
    pub fn load(w: &Weights, p: &str, c: &DiTConfig) -> Result<Self> {
        let adaln_proj = if w.opt(&format!("{p}.adaln_proj.linear.weight")).is_some() {
            Some(AdaLn {
                linear: Linear::load(w, &format!("{p}.adaln_proj.linear"), c.time_embed_dim)?,
                hidden: c.hidden_size, apply_silu: !c.uses_adaln_curve(),
            })
        } else { None };
        Ok(Self {
            norm1: RmsNorm::load(w, &format!("{p}.norm1"), c.norm_eps)?,
            attn: Attention::load(w, &format!("{p}.attn"), c)?,
            norm2: RmsNorm::load(w, &format!("{p}.norm2"), c.norm_eps)?,
            mlp: FeedForward::load(w, &format!("{p}.mlp"), c)?,
            adaln_proj,
        })
    }
    pub fn forward(&self, x: &Array, m: &[Array], idx: &Array, rotary: (&Array, &Array), mask: Option<&Array>) -> Result<Array> {
        self.forward_ex(x, m, idx, rotary, mask, None)
    }
    pub fn forward_ex(&self, x: &Array, m: &[Array], idx: &Array, rotary: (&Array, &Array), mask: Option<&Array>, sol: Option<SolCtx<'_>>) -> Result<Array> {
        let g = |i: usize| take_axis(&m[i], idx, 0).map_err(e);
        let one = |a: &Array| scalar(1.0, a.dtype())?.add(a).map_err(e);
        let (shift_msa, scale_msa, gate_msa) = (g(0)?, g(1)?, g(2)?);
        let h = self.norm1.forward(x)?;
        let h = h.multiply(one(&scale_msa)?).map_err(e)?.add(&shift_msa).map_err(e)?;
        drop(shift_msa); drop(scale_msa);
        let x = x.add(gate_msa.multiply(self.attn.forward_ex(&h, Some(rotary), mask, sol)?).map_err(e)?).map_err(e)?;
        drop(gate_msa); drop(h);
        let (shift_mlp, scale_mlp, gate_mlp) = (g(3)?, g(4)?, g(5)?);
        let h = self.norm2.forward(&x)?;
        let h = h.multiply(one(&scale_mlp)?).map_err(e)?.add(&shift_mlp).map_err(e)?;
        drop(shift_mlp); drop(scale_mlp);
        x.add(gate_mlp.multiply(self.mlp.forward(&h)?).map_err(e)?).map_err(e)
    }

    /// Low-RAM sequence-chunked block forward for long sequences (e.g. 768p S≈37,726):
    /// Splits pre-SDPA (norm1 + AdaLN + qkv_proj + q/k norm + RoPE) and fused post-SDPA + MLP
    /// into `chunk_size` token slices with per-chunk `mlx::compile` kernel fusion and 1-deep
    /// `async_eval` pipelining to keep GPU utilization high while cutting peak RAM ~3x.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunked(
        &self, x: &Array, m: &[Array], idx: &Array, rotary: (&Array, &Array), mask: Option<&Array>,
        sol: Option<SolCtx<'_>>, chunk_size: i32, clear_cache: bool,
        cfg: &DiTConfig, compiled_chunks: Option<&std::cell::RefCell<ChunkCompiledCache>>,
        padded_lora: Option<&std::collections::HashMap<&'static str, Vec<crate::lora::Term>>>,
    ) -> Result<Array> {
        use mlx_rs::ops::indexing::IndexOp;
        let (b, s) = (x.shape()[0], x.shape()[1]);
        let one = |a: &Array| scalar(1.0, a.dtype())?.add(a).map_err(e);
        let perm = [0, 2, 1, 3];
        let need_gate = matches!(sol, Some(SolCtx::Vsa(rt, bi)) if mask.is_none() && b == 1 && rt.use_for(bi, s as usize))
            && self.attn.to_gate_compress.is_some();
        let can_compile = compiled_chunks.is_some();
        let lora_for = |name: &'static str| -> Option<&[crate::lora::Term]> {
            padded_lora.map(|m| m.get(name).map(|v| v.as_slice()).unwrap_or(&[]))
        };

        // Pre-pack static block weights (+ LoRA terms if any) once for compiled chunk calls
        let mut qkv_w_tail: Vec<Array> = Vec::new();
        let qkv_key: Option<ChunkQkvKey> = if can_compile {
            qkv_w_tail.push(self.norm1.weight.clone());
            qkv_w_tail.push(self.attn.q_norm.weight.clone());
            qkv_w_tail.push(self.attn.k_norm.weight.clone());
            let qk = pack_linear(&self.attn.qkv_proj, lora_for("attn.qkv_proj"), &mut qkv_w_tail);
            let gk = if need_gate {
                pack_linear(self.attn.to_gate_compress.as_ref().unwrap(), lora_for("attn.to_gate_compress"), &mut qkv_w_tail)
            } else { (false, None, 0) };
            Some((qk, need_gate, gk))
        } else { None };

        // Stage A1: Chunked norm1 + AdaLN + qkv_proj + q/k norm + RoPE (+ optional VSA gate)
        // Uses 1-deep async_eval pipelining so GPU never drains between chunks.
        let n_chunks = ((s + chunk_size - 1) / chunk_size) as usize;
        let mut qs = Vec::with_capacity(n_chunks);
        let mut ks = Vec::with_capacity(n_chunks);
        let mut vs = Vec::with_capacity(n_chunks);
        let mut gates = if need_gate { Vec::with_capacity(n_chunks) } else { Vec::new() };
        let mut prev_a1: Option<Vec<Array>> = None;
        let mut s0 = 0;
        while s0 < s {
            let s1 = (s0 + chunk_size).min(s);
            let clen = s1 - s0;
            let x_c = x.index((.., s0..s1, ..));
            let idx_c = idx.index(s0..s1);
            let cos_c = rotary.0.index((.., .., s0..s1, ..));
            let sin_c = rotary.1.index((.., .., s0..s1, ..));
            let cur: Vec<Array> = if let Some(key) = qkv_key {
                let mut args = Vec::with_capacity(6 + qkv_w_tail.len());
                args.push(x_c); args.push(idx_c); args.push(m[0].clone()); args.push(m[1].clone());
                args.push(cos_c); args.push(sin_c);
                args.extend(qkv_w_tail.iter().cloned());
                let mut cc = compiled_chunks.unwrap().borrow_mut();
                let f = cc.qkv.entry(key).or_insert_with(|| make_compiled_chunk_qkv(cfg.clone(), key));
                f(&args).map_err(e)?
            } else {
                let shift_msa = take_axis(&m[0], &idx_c, 0).map_err(e)?;
                let scale_msa = take_axis(&m[1], &idx_c, 0).map_err(e)?;
                let h_c = self.norm1.forward(&x_c)?;
                let h_c = h_c.multiply(one(&scale_msa)?).map_err(e)?.add(&shift_msa).map_err(e)?;
                let qkv_c = self.attn.qkv_proj.forward(&h_c)?.reshape(&[b, clen, self.attn.heads, 3, self.attn.head_dim]).map_err(e)?;
                let p = ops::split_equal(&qkv_c, 3, 3).map_err(e)?;
                let sq = |a: &Array| a.squeeze_axes(&[3]).map_err(e);
                let (q_c, k_c, v_c) = (sq(&p[0])?, sq(&p[1])?, sq(&p[2])?);
                let q_c = apply_rotary(&self.attn.q_norm.forward(&q_c)?.transpose_axes(&perm).map_err(e)?, &cos_c, &sin_c)?;
                let k_c = apply_rotary(&self.attn.k_norm.forward(&k_c)?.transpose_axes(&perm).map_err(e)?, &cos_c, &sin_c)?;
                let v_c = v_c.transpose_axes(&perm).map_err(e)?;
                if need_gate {
                    let g_c = self.attn.to_gate_compress.as_ref().unwrap().forward(&h_c)?
                        .reshape(&[b, clen, self.attn.heads, self.attn.head_dim]).map_err(e)?
                        .transpose_axes(&perm).map_err(e)?;
                    vec![q_c, k_c, v_c, g_c]
                } else {
                    vec![q_c, k_c, v_c]
                }
            };
            mlx_rs::transforms::async_eval(cur.iter()).map_err(e)?;
            if let Some(p) = prev_a1.replace(cur) {
                mlx_rs::transforms::eval(p.iter()).map_err(e)?;
                let mut it = p.into_iter();
                qs.push(it.next().unwrap()); ks.push(it.next().unwrap()); vs.push(it.next().unwrap());
                if let Some(g) = it.next() { gates.push(g); }
            }
            s0 = s1;
        }
        if let Some(p) = prev_a1 {
            mlx_rs::transforms::eval(p.iter()).map_err(e)?;
            let mut it = p.into_iter();
            qs.push(it.next().unwrap()); ks.push(it.next().unwrap()); vs.push(it.next().unwrap());
            if let Some(g) = it.next() { gates.push(g); }
        }
        drop(qkv_w_tail);

        // Concatenate Q, K, V with 1-deep async_eval pipelining (no 3x GPU drain stalls)
        let q = if qs.len() == 1 { qs.pop().unwrap() } else { ops::concatenate(&qs, 2).map_err(e)? };
        mlx_rs::transforms::async_eval([&q]).map_err(e)?;
        let k = if ks.len() == 1 { ks.pop().unwrap() } else { ops::concatenate(&ks, 2).map_err(e)? };
        mlx_rs::transforms::async_eval([&k]).map_err(e)?;
        q.eval().map_err(e)?; drop(qs);
        let v = if vs.len() == 1 { vs.pop().unwrap() } else { ops::concatenate(&vs, 2).map_err(e)? };
        mlx_rs::transforms::async_eval([&v]).map_err(e)?;
        k.eval().map_err(e)?; drop(ks);
        let gate = if need_gate {
            let g = if gates.len() == 1 { gates.pop().unwrap() } else { ops::concatenate(&gates, 2).map_err(e)? };
            mlx_rs::transforms::async_eval([&g]).map_err(e)?;
            v.eval().map_err(e)?; drop(vs);
            g.eval().map_err(e)?; drop(gates);
            Some(g)
        } else {
            v.eval().map_err(e)?; drop(vs);
            None
        };

        // Stage A2: Attention (VSA / Sol / Dense SDPA), then immediately free Q, K, V
        let scale64 = (self.attn.head_dim as f64).powf(-0.5);
        let sparse = match sol {
            Some(SolCtx::Vsa(rt, bi)) if mask.is_none() && b == 1 && rt.use_for(bi, s as usize) => {
                Some(rt.attention(&q, &k, &v, scale64, gate.as_ref())?)
            }
            Some(SolCtx::Vsa(rt, _)) if mask.is_none() && b == 1 => { rt.dense_calls.set(rt.dense_calls.get() + 1); None }
            Some(SolCtx::Eager(rt, bi)) if mask.is_none() && b == 1 && rt.use_for(bi, s as usize) => {
                rt.attention(&q, &k, &v, scale64)?
            }
            Some(SolCtx::Eager(rt, _)) if mask.is_none() && b == 1 => { rt.dense_calls.set(rt.dense_calls.get() + 1); None }
            _ => None,
        };
        let attn_out = match (sparse, mask) {
            (Some(o), _) => o,
            (None, Some(m)) => fast::scaled_dot_product_attention(&q, &k, &v, self.attn.scale, m, None).map_err(e)?,
            (None, None) => fast::scaled_dot_product_attention(&q, &k, &v, self.attn.scale, None, None).map_err(e)?,
        };
        attn_out.eval().map_err(e)?;
        drop(q); drop(k); drop(v); drop(gate);

        // Pre-pack Stage A3+B weights (+ LoRA terms if any) once for compiled chunk calls
        let mut mlp_w_tail: Vec<Array> = Vec::new();
        let mlp_key: Option<ChunkMlpKey> = if can_compile {
            mlp_w_tail.push(self.norm2.weight.clone());
            let ok = pack_linear(&self.attn.out_proj, lora_for("attn.out_proj"), &mut mlp_w_tail);
            let f1k = pack_linear(&self.mlp.fc1, lora_for("mlp.fc1"), &mut mlp_w_tail);
            let f2k = pack_linear(&self.mlp.fc2, lora_for("mlp.fc2"), &mut mlp_w_tail);
            Some((ok, f1k, f2k))
        } else { None };

        // Stage A3 + B fused per chunk with compiled kernel + 1-deep async_eval pipelining!
        let mut out_chunks = Vec::with_capacity(n_chunks);
        let mut prev_b: Option<Array> = None;
        let mut s0 = 0;
        while s0 < s {
            let s1 = (s0 + chunk_size).min(s);
            let clen = s1 - s0;
            let x_c = x.index((.., s0..s1, ..));
            let idx_c = idx.index(s0..s1);
            let ao_slice = attn_out.index((.., .., s0..s1, ..));
            let out_c = if let Some(key) = mlp_key {
                let mut args = Vec::with_capacity(7 + mlp_w_tail.len());
                args.push(x_c); args.push(ao_slice); args.push(idx_c);
                args.push(m[2].clone()); args.push(m[3].clone()); args.push(m[4].clone()); args.push(m[5].clone());
                args.extend(mlp_w_tail.iter().cloned());
                let mut cc = compiled_chunks.unwrap().borrow_mut();
                let f = cc.mlp.entry(key).or_insert_with(|| make_compiled_chunk_mlp(cfg.clone(), key));
                f(&args).map_err(e)?.into_iter().next().unwrap()
            } else {
                let ao_c = ao_slice
                    .transpose_axes(&perm).map_err(e)?
                    .reshape(&[b, clen, self.attn.heads * self.attn.head_dim]).map_err(e)?
                    .as_dtype(x.dtype()).map_err(e)?;
                let gate_msa = take_axis(&m[2], &idx_c, 0).map_err(e)?;
                let x_mid = x_c.add(gate_msa.multiply(self.attn.out_proj.forward(&ao_c)?).map_err(e)?).map_err(e)?;
                let shift_mlp = take_axis(&m[3], &idx_c, 0).map_err(e)?;
                let scale_mlp = take_axis(&m[4], &idx_c, 0).map_err(e)?;
                let gate_mlp = take_axis(&m[5], &idx_c, 0).map_err(e)?;
                let h_c = self.norm2.forward(&x_mid)?;
                let h_c = h_c.multiply(one(&scale_mlp)?).map_err(e)?.add(&shift_mlp).map_err(e)?;
                x_mid.add(gate_mlp.multiply(self.mlp.forward(&h_c)?).map_err(e)?).map_err(e)?
            };
            mlx_rs::transforms::async_eval([&out_c]).map_err(e)?;
            if let Some(p) = prev_b.replace(out_c) {
                p.eval().map_err(e)?;
                out_chunks.push(p);
            }
            s0 = s1;
        }
        if let Some(p) = prev_b {
            p.eval().map_err(e)?;
            out_chunks.push(p);
        }
        drop(mlp_w_tail);
        drop(attn_out);
        let out = if out_chunks.len() == 1 { out_chunks.pop().unwrap() } else { ops::concatenate(&out_chunks, 1).map_err(e)? };
        // Dispatch final concat asynchronously so caller can overlap loading block i+1's lazy handles on CPU.
        if clear_cache {
            out.eval().map_err(e)?;
            drop(out_chunks);
            mlx_rs::memory::clear_cache().map_err(e)?;
        } else {
            mlx_rs::transforms::async_eval([&out]).map_err(e)?;
            drop(out_chunks);
        }
        Ok(out)
    }
    /// Linear sub-modules by path relative to the block (adaln_proj.linear only while it is loaded).
    pub fn linears(&self) -> Vec<(&'static str, &Linear)> {
        let mut v: Vec<(&'static str, &Linear)> = vec![("attn.qkv_proj", &self.attn.qkv_proj), ("attn.out_proj", &self.attn.out_proj),
            ("mlp.fc1", &self.mlp.fc1), ("mlp.fc2", &self.mlp.fc2)];
        if let Some(g) = &self.attn.to_gate_compress { v.push(("attn.to_gate_compress", g)); }
        if let Some(a) = &self.adaln_proj { v.push(("adaln_proj.linear", &a.linear)); }
        v
    }
    /// Same math as `forward`, eager, recording every sub-stage (mac_diag_forward.sh --block-stages).
    pub fn forward_diag(&self, k: usize, x: &Array, m: &[Array], idx: &Array, rotary: (&Array, &Array), mask: Option<&Array>) -> Result<Array> {
        use crate::diag::record;
        let g = |i: usize| take_axis(&m[i], idx, 0).map_err(e);
        let (shift_msa, scale_msa, gate_msa) = (g(0)?, g(1)?, g(2)?);
        let (shift_mlp, scale_mlp, gate_mlp) = (g(3)?, g(4)?, g(5)?);
        let one = |a: &Array| scalar(1.0, a.dtype())?.add(a).map_err(e);
        let h = self.norm1.forward(x)?; record(&format!("block{k}.norm1"), &h)?;
        let h = h.multiply(one(&scale_msa)?).map_err(e)?.add(&shift_msa).map_err(e)?; record(&format!("block{k}.mod1"), &h)?;
        let a = self.attn.forward(&h, Some(rotary), mask)?; record(&format!("block{k}.attn"), &a)?;
        let x = x.add(gate_msa.multiply(a).map_err(e)?).map_err(e)?; record(&format!("block{k}.x_attn"), &x)?;
        let h = self.norm2.forward(&x)?; record(&format!("block{k}.norm2"), &h)?;
        let h = h.multiply(one(&scale_mlp)?).map_err(e)?.add(&shift_mlp).map_err(e)?; record(&format!("block{k}.mod2"), &h)?;
        let f = self.mlp.forward(&h)?; record(&format!("block{k}.mlp"), &f)?;
        x.add(gate_mlp.multiply(f).map_err(e)?).map_err(e)
    }
}

pub struct RefinerBlock { pub norm1: RmsNorm, pub attn: Attention, pub norm2: RmsNorm, pub mlp: FeedForward }

/// Packed-sequence inputs, exactly the `MiniMaxH3DiT.__call__` arguments.
pub struct PackedInputs<'a> {
    pub video_latents: &'a Array, pub audio_latents: &'a Array, pub text_embeds: &'a Array,
    pub timestep: &'a Array, pub timestep_indices: &'a Array, pub token_tags: &'a Array,
    pub position_ids: &'a Array, pub video_indices: &'a Array, pub audio_indices: &'a Array,
    pub text_indices: &'a Array,
}

/// Where block weights come from: resident (all loaded) or streamed per block (--low-ram).
pub enum BlockSource {
    Resident(Vec<TransformerBlock>),
    /// Only the shard(s) holding block i are opened for block i (header + lazy mmap'd arrays).
    Streamed { index: crate::weights::BlockIndex, opts: StreamOpts },
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StreamOpts {
    /// Read block i+1's bytes on a helper thread while block i computes (page-cache warm-up).
    pub prefetch: bool,
    /// One mx.compile'd block graph with the block weights as inputs (block_streaming.py's
    /// `mx.compile(shared, inputs=shared)`); this is what Python --low-ram runs on the dense path.
    pub compile: bool,
    /// MLX buffer cache: set_cache_limit(0) when streaming is attached (attach_low_ram) and
    /// clear_cache() after every block.
    pub clear_cache: bool,
}

type CompiledBlock = Box<dyn FnMut(&[Array]) -> std::result::Result<Vec<Array>, mlx_rs::error::Exception>>;

pub struct MiniMaxH3DiT {
    pub cfg: DiTConfig,
    pub video_patch_proj: Linear, pub audio_patch_proj: Linear, pub condition_proj: Linear,
    pub time_in: Option<(Linear, Linear)>, pub adaln_t_table: Option<Array>,
    pub refiner: Vec<RefinerBlock>, pub refiner_final_norm: RmsNorm,
    pub blocks: BlockSource,
    pub final_norm: RmsNorm, pub final_adaln: Linear, pub video_out: Linear, pub audio_out: Linear,
    /// Set after a ModulationCache exists (adaln.drop_adaln_weights): streamed binds skip adaln_proj.
    pub skip_adaln: std::cell::Cell<bool>,
    /// Compiled block functions keyed by (has_mask, vsa_sig, input names).
    compiled: std::cell::RefCell<std::collections::HashMap<(bool, String, Vec<String>), CompiledBlock>>,
    /// Compiled per-chunk functions (QKV+RoPE and fused post-Attn+MLP) for long-sequence low-ram mode.
    chunk_compiled: std::cell::RefCell<ChunkCompiledCache>,
    /// Distinct (names, input shapes) signatures fed to the compiled functions = MLX traces.
    traces: std::cell::RefCell<std::collections::HashSet<String>>,
    /// How LoRA terms enter the compiled block (h3-gen --lora-compile / --lora-no-compile).
    pub lora_compile: std::cell::Cell<LoraCompile>,
    /// Pre-padded per-block LoRA inputs for LoraCompile::Pad (built and evaluated once in apply_loras).
    lora_padded: std::cell::RefCell<Vec<Vec<(String, Array)>>>,
    /// Active LoRA list (h3-gen --lora); None = no side path, the default.
    lora: std::cell::RefCell<Option<std::rc::Rc<crate::lora::LoraSet>>>,
    pub stream_stats: std::cell::RefCell<StreamStats>,
    /// Sol-Attn runtime for the current pass (h3-gen --sol-tau1 / --sol-tau2); None = dense.
    pub sol: std::cell::RefCell<Option<std::rc::Rc<crate::sol::SolRuntime>>>,
    /// Sol blocks inside the compiled block graph (default); false = eager Sol blocks (--sol-no-compile).
    pub sol_compile: std::cell::Cell<bool>,
    /// VSA runtime for the current pass (h3-gen --vsa / --vsaf / --refine-vsa); None = dense/Sol.
    pub vsa: std::cell::RefCell<Option<std::rc::Rc<crate::vsa::VsaRuntime>>>,
}

#[derive(Debug, Default, Clone)]
pub struct StreamStats { pub blocks_loaded: usize, pub shard_opens: usize, pub prefetched_bytes: u64, pub compiled_calls: usize, pub eager_calls: usize, pub compiled_fns: usize, pub traces: usize }

/// LoRA with the streamed compiled block: Eager = old path (repo behaviour, `_compiled_block = False`);
/// Shape = exact per-block terms as inputs (one function per slot layout, MLX retraces per distinct rank
/// set); Pad = every block's terms zero-padded to the per-module max rank / slot count (one trace).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraCompile { Eager, Shape, Pad }

/// Block Linear modules a LoRA may touch inside the compiled block (adaln_proj is never called there).
pub const BLOCK_LORA_MODULES: [&str; 5] = ["attn.qkv_proj", "attn.out_proj", "attn.to_gate_compress", "mlp.fc1", "mlp.fc2"];

impl MiniMaxH3DiT {
    /// `low_ram`: keep only non-block tensors resident; blocks are re-read from the mmap'd shards
    /// one at a time inside `forward` (block_streaming.py equivalent).
    pub fn load(w: &Weights, cfg: DiTConfig, q: &QuantRecipe, low_ram: bool, shards: &[std::path::PathBuf]) -> Result<Self> {
        Self::load_with(w, cfg, q, low_ram, shards, StreamOpts { prefetch: false, compile: false, clear_cache: true })
    }

    pub fn load_with(w: &Weights, cfg: DiTConfig, _q: &QuantRecipe, low_ram: bool, shards: &[std::path::PathBuf], opts: StreamOpts) -> Result<Self> {
        if cfg.gate_compress { eprintln!("note: to_gate_compress present (VSA gates loaded; active with --vsa / --vsaf / --refine-vsa)"); }
        let c = &cfg;
        let time_in = if c.uses_adaln_curve() { None } else {
            Some((Linear::load(w, "time_embedder.proj_in", c.timestep_input_dim)?,
                  Linear::load(w, "time_embedder.proj_out", c.time_embed_hidden_size)?))
        };
        let adaln_t_table = if c.uses_adaln_curve() { Some(w.get("adaln_t_table")?) } else { None };
        let mut refiner = vec![];
        for i in 0..c.token_refiner_num_layers {
            let p = format!("token_refiner.blocks.{i}");
            refiner.push(RefinerBlock {
                norm1: RmsNorm::load(w, &format!("{p}.norm1"), c.norm_eps)?,
                attn: Attention::load(w, &format!("{p}.attn"), c)?,
                norm2: RmsNorm::load(w, &format!("{p}.norm2"), c.norm_eps)?,
                mlp: FeedForward::load(w, &format!("{p}.mlp"), c)?,
            });
        }
        let blocks = if low_ram {
            // Keep a bounded 512 MiB Metal buffer pool so temporary per-block activation/dequant buffers
            // are recycled across all 50 blocks without OS vm_allocate churn, then cleared once per step.
            if opts.clear_cache { mlx_rs::memory::set_cache_limit(512 << 20).map_err(e)?; }
            BlockSource::Streamed { index: crate::weights::block_index(shards, c.num_layers as usize)?, opts }
        } else {
            let mut v = vec![];
            for i in 0..c.num_layers { v.push(TransformerBlock::load(w, &format!("blocks.{i}"), c)?); }
            BlockSource::Resident(v)
        };
        Ok(Self {
            video_patch_proj: Linear::load(w, "video_patch_proj", c.video_patch_dim())?,
            audio_patch_proj: Linear::load(w, "audio_patch_proj", c.audio_latents_dim)?,
            condition_proj: Linear::load(w, "condition_proj", c.text_dim)?,
            time_in, adaln_t_table, refiner,
            refiner_final_norm: RmsNorm::load(w, "token_refiner.final_norm", c.final_norm_eps)?,
            blocks,
            final_norm: RmsNorm::load(w, "final_layer.norm", c.final_norm_eps)?,
            final_adaln: Linear::load(w, "final_layer.adaln_proj.linear", c.time_embed_dim)?,
            video_out: Linear::load(w, "final_layer.video_out", c.hidden_size)?,
            audio_out: Linear::load(w, "final_layer.audio_out", c.hidden_size)?,
            cfg,
            skip_adaln: std::cell::Cell::new(false),
            compiled: std::cell::RefCell::new(Default::default()),
            chunk_compiled: std::cell::RefCell::new(Default::default()),
            traces: std::cell::RefCell::new(Default::default()),
            lora_compile: std::cell::Cell::new(LoraCompile::Pad),
            lora_padded: std::cell::RefCell::new(Vec::new()),
            lora: std::cell::RefCell::new(None),
            stream_stats: std::cell::RefCell::new(StreamStats::default()),
            sol: std::cell::RefCell::new(None),
            sol_compile: std::cell::Cell::new(true),
            vsa: std::cell::RefCell::new(None),
        })
    }

    pub fn timestep_condition(&self, t: &Array) -> Result<Array> {
        if let Some(tab) = &self.adaln_t_table { return curve_timestep_condition(tab, t); }
        let (pi, po) = self.time_in.as_ref().unwrap();
        let s = timestep_embedding(t, self.cfg.timestep_input_dim)?;
        po.forward(&silu(&pi.forward(&s)?)?)
    }

    fn token_refiner(&self, mut x: Array) -> Result<Array> {
        for b in &self.refiner {
            x = x.add(b.attn.forward(&b.norm1.forward(&x)?, None, None)?).map_err(e)?;
            x = x.add(b.mlp.forward(&b.norm2.forward(&x)?)?).map_err(e)?;
        }
        self.refiner_final_norm.forward(&x)
    }

    /// AdaLN ModulationCache (adaln.py): per block, the six tables cast to `dtype`.
    pub fn build_modulation_cache(&self, temb: &Array, dtype: Dtype) -> Result<Vec<Modulation>> {
        let mut out = Vec::with_capacity(self.cfg.num_layers as usize);
        match &self.blocks {
            BlockSource::Resident(v) => {
                for blk in v {
                    let a = blk.adaln_proj.as_ref().ok_or_else(|| anyhow!("adaln_proj missing"))?;
                    let t: Modulation = a.forward(temb)?.into_iter().map(|x| x.as_dtype(dtype).map_err(e)).collect::<Result<_>>()?;
                    mlx_rs::transforms::eval(t.iter()).map_err(e)?;
                    out.push(t);
                }
            }
            BlockSource::Streamed { index, opts } => {
                // Only load adaln_proj.* (ignoring skip_adaln so repeat calls work, and without prefetching attn/mlp).
                let set = self.lora.borrow().clone();
                for i in 0..self.cfg.num_layers as usize {
                    let mut w = Weights::load_files(&index.files[i])?;
                    let pre = format!("blocks.{i}.adaln_proj.");
                    w.map.retain(|k, _| k.starts_with(&pre));
                    let lin = Linear::load(&w, &format!("blocks.{i}.adaln_proj.linear"), self.cfg.time_embed_dim)?;
                    if let Some(s) = &set {
                        lin.set_lora(s.get(&format!("blocks.{i}.adaln_proj.linear")));
                    }
                    let adaln = AdaLn { linear: lin, hidden: self.cfg.hidden_size, apply_silu: !self.cfg.uses_adaln_curve() };
                    let t: Modulation = adaln.forward(temb)?.into_iter().map(|x| x.as_dtype(dtype).map_err(e)).collect::<Result<_>>()?;
                    mlx_rs::transforms::eval(t.iter()).map_err(e)?;
                    out.push(t);
                    drop(adaln);
                    drop(w);
                    if opts.clear_cache { mlx_rs::memory::clear_cache().map_err(e)?; }
                }
            }
        }
        Ok(out)
    }

    /// Visit every block, streaming its weights in and dropping them afterwards when low-ram.
    /// `f` returns the async-submitted output tensor (if any) so block `i+1`'s lazy safetensors handles
    /// can be opened on CPU while the GPU finishes block `i`'s tail concat.
    fn for_each_block(&self, mut f: impl FnMut(usize, &TransformerBlock) -> Result<Option<Array>>) -> Result<()> {
        match &self.blocks {
            BlockSource::Resident(v) => { for (i, b) in v.iter().enumerate() { let _ = f(i, b)?; } }
            BlockSource::Streamed { index, opts } => {
                let n = self.cfg.num_layers as usize;
                let mut pending: Option<std::thread::JoinHandle<u64>> = None;
                let mut next_blk: Option<TransformerBlock> = if n > 0 { Some(self.load_block(0, &index.files[0])?) } else { None };
                for i in 0..n {
                    if let Some(h) = pending.take() { self.stream_stats.borrow_mut().prefetched_bytes += h.join().unwrap_or(0); }
                    if crate::diag::stopped() { break; }
                    let blk = match next_blk.take() {
                        Some(b) => b,
                        None => self.load_block(i, &index.files[i])?,
                    };
                    if opts.prefetch && i + 1 < n {
                        pending = Some(crate::weights::prefetch_ranges(index.ranges[i + 1].clone()));
                    }
                    let async_out = f(i, &blk)?;
                    // Overlap CPU lazy safetensors open for block i+1 while GPU finishes block i's tail concat.
                    if async_out.is_some() && i + 1 < n && !crate::diag::enabled() {
                        next_blk = Some(self.load_block(i + 1, &index.files[i + 1])?);
                    }
                    if let Some(out) = async_out {
                        out.eval().map_err(e)?;
                    }
                    drop(blk);
                }
                if let Some(h) = pending.take() { let _ = h.join(); }
                if opts.clear_cache { mlx_rs::memory::clear_cache().map_err(e)?; }
            }
        }
        Ok(())
    }

    /// Raw tensors of block i (keys `blocks.{i}.*`), opened from only the shards that hold it.
    fn block_tensors(&self, i: usize, files: &[std::path::PathBuf]) -> Result<Weights> {
        let mut w = Weights::load_files(files)?;
        let pre = format!("blocks.{i}.");
        let skip = self.skip_adaln.get();
        w.map.retain(|k, _| k.starts_with(&pre) && !(skip && k[pre.len()..].starts_with("adaln_proj.")));
        let mut st = self.stream_stats.borrow_mut();
        st.blocks_loaded += 1; st.shard_opens += files.len();
        Ok(w)
    }

    fn load_block(&self, i: usize, files: &[std::path::PathBuf]) -> Result<TransformerBlock> {
        let w = self.block_tensors(i, files)?;
        let blk = TransformerBlock::load(&w, &format!("blocks.{i}"), &self.cfg)?;
        // lora.py streamer.bind hook: rebind this block's side-path terms
        if let Some(set) = self.lora.borrow().as_ref() {
            for (name, l) in blk.linears() { l.set_lora(set.get(&format!("blocks.{i}.{name}"))); }
        }
        Ok(blk)
    }

    /// Non-block Linear modules by checkpoint / module path.
    pub fn named_linears(&self) -> Vec<(String, &Linear)> {
        let mut v: Vec<(String, &Linear)> = vec![
            ("video_patch_proj".into(), &self.video_patch_proj), ("audio_patch_proj".into(), &self.audio_patch_proj),
            ("condition_proj".into(), &self.condition_proj),
            ("final_layer.adaln_proj.linear".into(), &self.final_adaln),
            ("final_layer.video_out".into(), &self.video_out), ("final_layer.audio_out".into(), &self.audio_out),
        ];
        if let Some((pi, po)) = &self.time_in { v.push(("time_embedder.proj_in".into(), pi)); v.push(("time_embedder.proj_out".into(), po)); }
        for (i, b) in self.refiner.iter().enumerate() {
            for (n, l) in [("attn.qkv_proj", &b.attn.qkv_proj), ("attn.out_proj", &b.attn.out_proj), ("mlp.fc1", &b.mlp.fc1), ("mlp.fc2", &b.mlp.fc2)] {
                v.push((format!("token_refiner.blocks.{i}.{n}"), l));
            }
        }
        v
    }

    pub fn lora_active(&self) -> bool { self.lora.borrow().is_some() }

    /// lora.apply_loras: attach a LoRA list (clears any previous one). Streamed blocks get their terms
    /// when they are loaded; the compiled shared-block graph is not used while a LoRA is attached
    /// (repo: `_compiled_block = False`), exactly like the Python --low-ram path.
    pub fn apply_loras(&self, mut set: crate::lora::LoraSet) -> Result<String> {
        self.clear_loras();
        let streamed = matches!(self.blocks, BlockSource::Streamed { .. });
        let mut known: std::collections::HashSet<String> = self.named_linears().into_iter().map(|x| x.0).collect();
        if let BlockSource::Resident(v) = &self.blocks {
            for (i, b) in v.iter().enumerate() { for (n, _) in b.linears() { known.insert(format!("blocks.{i}.{n}")); } }
        }
        let mut modules: Vec<String> = set.by_module.keys().cloned().collect();
        modules.sort();
        let (mut attached, mut missing) = (0usize, vec![]);
        let is_valid_streamed_block = |m: &str| -> bool {
            let Some(rest) = m.strip_prefix("blocks.") else { return false };
            let Some((idx_s, rel)) = rest.split_once('.') else { return false };
            let Ok(idx) = idx_s.parse::<i32>() else { return false };
            idx >= 0 && idx < self.cfg.num_layers && (BLOCK_LORA_MODULES.contains(&rel) || rel == "adaln_proj.linear" || rel == "attn.to_gate_compress")
        };
        for m in &modules {
            let n = set.by_module[m].len();
            if known.contains(m) || (streamed && is_valid_streamed_block(m)) { attached += n; } else { missing.push(m.clone()); }
        }
        if attached == 0 {
            bail!("LoRA: zero modules matched the loaded DiT (parsed: {})", set.by_module.keys().take(8).cloned().collect::<Vec<_>>().join(", "));
        }
        let fused_mods = set.fuse_multi_terms()?;
        for (n, l) in self.named_linears() { l.set_lora(set.get(&n)); }
        if let BlockSource::Resident(v) = &self.blocks {
            for (i, b) in v.iter().enumerate() { for (n, l) in b.linears() { l.set_lora(set.get(&format!("blocks.{i}.{n}"))); } }
        }
        let miss = if missing.is_empty() { String::new() } else {
            let more = if missing.len() > 12 { format!(" (+{} more)", missing.len() - 12) } else { String::new() };
            format!("; not in this DiT: {}{more}", missing.iter().take(12).cloned().collect::<Vec<_>>().join(", "))
        };
        let mut pad: std::collections::HashMap<String, Vec<(i32, i32, i32)>> = Default::default();
        for (m, terms) in &set.by_module {
            let Some(rest) = m.strip_prefix("blocks.") else { continue };
            let Some((_, rel)) = rest.split_once('.') else { continue };
            if !BLOCK_LORA_MODULES.contains(&rel) { continue; }
            let v = pad.entry(rel.to_string()).or_default();
            for (j, t) in terms.iter().enumerate() {
                let (r, inf, outf) = (t.a.shape()[0], t.a.shape()[1], t.b.shape()[0]);
                if j >= v.len() { v.push((r, inf, outf)); } else { v[j].0 = v[j].0.max(r); }
            }
        }
        // Pre-pad per-block LoRA tensors once in target dtype (bf16 by default, fp32 if H3_LORA_FP32=1).
        let lora_dt = if crate::lora::lora_fp32() { Dtype::Float32 } else { Dtype::Bfloat16 };
        let mut zero_slots: std::collections::HashMap<(String, usize), (Array, Array, Array)> = Default::default();
        let mut to_eval: Vec<Array> = vec![];
        for (m, slots) in &pad {
            for (j, &(r, inf, outf)) in slots.iter().enumerate() {
                let za = ops::zeros_dtype(&[r, inf], lora_dt).map_err(e)?;
                let zb = ops::zeros_dtype(&[outf, r], lora_dt).map_err(e)?;
                let zs = Array::from_f32(0.0).as_dtype(lora_dt).map_err(e)?;
                to_eval.push(za.clone()); to_eval.push(zb.clone());
                zero_slots.insert((m.clone(), j), (za, zb, zs));
            }
        }
        let mut padded_blocks = Vec::with_capacity(self.cfg.num_layers as usize);
        for i in 0..self.cfg.num_layers as usize {
            let mut blk_args = vec![];
            for m in BLOCK_LORA_MODULES {
                let Some(slots) = pad.get(m) else { continue };
                let terms = set.get(&format!("blocks.{i}.{m}"));
                for (j, &(r, inf, outf)) in slots.iter().enumerate() {
                    let (a, b, s) = match terms.get(j) {
                        Some(t) => {
                            let tr = t.a.shape()[0];
                            let ta = if t.a.dtype() == lora_dt { t.a.clone() } else { t.a.as_dtype(lora_dt).map_err(e)? };
                            let tb = if t.b.dtype() == lora_dt { t.b.clone() } else { t.b.as_dtype(lora_dt).map_err(e)? };
                            let (a, b) = if tr == r {
                                if ta.dtype() != t.a.dtype() { to_eval.push(ta.clone()); to_eval.push(tb.clone()); }
                                (ta, tb)
                            } else {
                                let za = ops::zeros_dtype(&[r - tr, inf], lora_dt).map_err(e)?;
                                let zb = ops::zeros_dtype(&[outf, r - tr], lora_dt).map_err(e)?;
                                let a = ops::concatenate(&[ta, za], 0).map_err(e)?;
                                let b = ops::concatenate(&[tb, zb], 1).map_err(e)?;
                                to_eval.push(a.clone()); to_eval.push(b.clone());
                                (a, b)
                            };
                            (a, b, Array::from_f32(t.scale).as_dtype(lora_dt).map_err(e)?)
                        }
                        None => zero_slots[&(m.to_string(), j)].clone(),
                    };
                    blk_args.push((format!("~lora/{m}/{j}/a"), a));
                    blk_args.push((format!("~lora/{m}/{j}/b"), b));
                    blk_args.push((format!("~lora/{m}/{j}/s"), s));
                }
            }
            padded_blocks.push(blk_args);
        }
        if !to_eval.is_empty() { mlx_rs::transforms::eval(to_eval.iter()).map_err(e)?; }
        *self.lora_padded.borrow_mut() = padded_blocks;
        let fused_note = if fused_mods > 0 { format!(" (pre-merged {fused_mods} multi-LoRA modules)") } else { String::new() };
        let msg = format!("LoRA: {} -> {attached} attachments{fused_note}{miss}", set.report.join("; "));
        *self.lora.borrow_mut() = Some(std::rc::Rc::new(set));
        Ok(msg)
    }

    /// Pre-padded LoRA terms grouped by relative module name for block `i` (Pad mode, zero retracing).
    fn block_padded_lora_map(&self, i: usize) -> Option<std::collections::HashMap<&'static str, Vec<crate::lora::Term>>> {
        if !self.lora_active() || self.lora_compile.get() != LoraCompile::Pad { return None; }
        let padded = self.lora_padded.borrow();
        let entries = padded.get(i)?;
        let mut map: std::collections::HashMap<&'static str, Vec<crate::lora::Term>> = Default::default();
        // Entries are emitted in triplets: ("~lora/{m}/{j}/a", a), ("~lora/{m}/{j}/b", b), ("~lora/{m}/{j}/s", s)
        for chunk in entries.chunks_exact(3) {
            let rest = chunk[0].0.strip_prefix("~lora/")?;
            let rel = BLOCK_LORA_MODULES.iter().copied().find(|m| rest.starts_with(m))?;
            map.entry(rel).or_default().push(crate::lora::Term {
                a: chunk[0].1.clone(),
                b: chunk[1].1.clone(),
                scale: 0.0,
                s: Some(chunk[2].1.clone()),
            });
        }
        Some(map)
    }

    /// lora.clear_loras: drop every side-path term (compiled graph allowed again).
    pub fn clear_loras(&self) {
        *self.lora.borrow_mut() = None;
        self.lora_padded.borrow_mut().clear();
        for (_, l) in self.named_linears() { l.set_lora(vec![]); }
        if let BlockSource::Resident(v) = &self.blocks { for b in v { for (_, l) in b.linears() { l.set_lora(vec![]); } } }
    }

    /// LoRA inputs of block i for the compiled block: per module and term slot `~lora/{m}/{j}/{a,b,s}`
    /// (A [r,in] f32, B [out,r] f32, scale 0-d f32). Pad mode uses the pre-padded tensors built once in apply_loras.
    fn block_lora_args(&self, i: usize) -> Result<Vec<(String, Array)>> {
        let guard = self.lora.borrow();
        let Some(set) = guard.as_ref() else { return Ok(vec![]) };
        if self.lora_compile.get() == LoraCompile::Pad {
            return Ok(self.lora_padded.borrow().get(i).cloned().unwrap_or_default());
        }
        let mut out = vec![];
        for m in BLOCK_LORA_MODULES {
            for (j, t) in set.get(&format!("blocks.{i}.{m}")).into_iter().enumerate() {
                out.push((format!("~lora/{m}/{j}/a"), t.a));
                out.push((format!("~lora/{m}/{j}/b"), t.b));
                out.push((format!("~lora/{m}/{j}/s"), Array::from_f32(t.scale)));
            }
        }
        Ok(out)
    }

    /// Streamed + compiled block stack: dispatches block `i` via `async_eval` so CPU safetensors header
    /// parsing & input packing for block `i + 1` overlap with GPU execution of block `i`.
    fn run_streamed_compiled(&self, mut x: Array, cache: &[Modulation], adaln_idx: &Array, rot: (&Array, &Array), mask: Option<&Array>) -> Result<Array> {
        let BlockSource::Streamed { index, opts } = &self.blocks else { bail!("not streamed") };
        let n_layers = self.cfg.num_layers as usize;
        let t_step = std::time::Instant::now();
        let mut pending: Option<std::thread::JoinHandle<u64>> = None;
        let mut prefetched_w: Option<Weights> = if n_layers > 0 { Some(self.block_tensors(0, &index.files[0])?) } else { None };
        if opts.prefetch && n_layers > 1 {
            pending = Some(crate::weights::prefetch_ranges(index.ranges[1].clone()));
        }
        for i in 0..n_layers {
            let w = match prefetched_w.take() {
                Some(w) => w,
                None => self.block_tensors(i, &index.files[i])?,
            };
            if crate::diag::block_stages() == Some(i) {
                let blk = TransformerBlock::load(&w, &format!("blocks.{i}"), &self.cfg)?;
                drop(w);
                x = blk.forward_diag(i, &x, &cache[i], adaln_idx, rot, mask)?;
                x.eval().map_err(e)?;
                crate::diag::record(&format!("block{i}"), &x)?;
                if crate::diag::stop_after(i) { break; }
                continue;
            }
            let pre = format!("blocks.{i}.");
            let mut rel: Vec<(String, Array)> = w.map.iter().map(|(k, v)| (k[pre.len()..].to_string(), v.clone())).collect();
            rel.sort_by(|a, b| a.0.cmp(&b.0));
            let mut names: Vec<String> = rel.iter().map(|r| r.0.clone()).collect();
            drop(w);
            let lora_args = self.block_lora_args(i)?;
            names.extend(lora_args.iter().map(|x| x.0.clone()));
            let seq = x.shape()[1] as usize;
            let vsa_rt = self.vsa.borrow().clone();
            let sol_rt = self.sol.borrow().clone();
            let mut vsa_args: Vec<(String, Array)> = vec![];
            let mut vsa_meta: Option<crate::vsa::VsaTraceMeta> = None;
            let mut sol_args: Vec<(String, Array)> = vec![];
            if let Some(vrt) = &vsa_rt {
                if mask.is_none() && x.shape()[0] == 1 && vrt.use_for(i, seq) {
                    let va = vrt.args_for_compile(self.cfg.attention_head_dim as usize);
                    vsa_meta = Some(va.meta);
                    vsa_args = vec![("~vsa/gather".into(), va.gather), ("~vsa/inv".into(), va.inv),
                        ("~vsa/inv_vid".into(), va.inv_vid), ("~vsa/bl".into(), va.bl)];
                } else {
                    vrt.dense_calls.set(vrt.dense_calls.get() + 1);
                }
            } else if let Some(rt) = &sol_rt {
                if mask.is_none() && x.shape()[0] == 1 && rt.use_for(i, seq) && crate::sol::kernel_available(x.dtype()) {
                    let a = rt.args()?;
                    sol_args = vec![("~sol/gather".into(), a.gather), ("~sol/inv".into(), a.inv), ("~sol/bl".into(), a.bl),
                        ("~sol/neigh".into(), a.neigh), ("~sol/tau".into(), a.tau)];
                } else { rt.dense_calls.set(rt.dense_calls.get() + 1); }
            }
            names.extend(vsa_args.iter().map(|x| x.0.clone()));
            names.extend(sol_args.iter().map(|x| x.0.clone()));
            let has_mask = mask.is_some();
            let vsa_sig = vsa_meta.as_ref().map(|m| m.sig()).unwrap_or_default();
            let key = (has_mask, vsa_sig.clone(), names.clone());
            let mut sig = format!("m={has_mask}|v={vsa_sig}|{}|x{:?}", names.join(","), x.shape());
            for (_, a) in lora_args.iter().chain(&vsa_args).chain(&sol_args) { sig.push_str(&format!("{:?}", a.shape())); }
            self.traces.borrow_mut().insert(sig);
            let mut fns = self.compiled.borrow_mut();
            if !fns.contains_key(&key) {
                fns.insert(key.clone(), make_compiled(self.cfg.clone(), names.clone(), has_mask, vsa_meta));
            }
            let mut args: Vec<Array> = Vec::with_capacity(15 + rel.len());
            args.push(x.clone());
            args.extend(cache[i].iter().cloned());
            args.push(adaln_idx.clone()); args.push(rot.0.clone()); args.push(rot.1.clone());
            if let Some(m) = mask { args.push(m.clone()); }
            args.extend(rel.into_iter().map(|r| r.1));
            args.extend(lora_args.into_iter().map(|r| r.1));
            let is_vsa = !vsa_args.is_empty();
            let is_sol = !sol_args.is_empty();
            args.extend(vsa_args.into_iter().map(|r| r.1));
            args.extend(sol_args.into_iter().map(|r| r.1));
            let out = (fns.get_mut(&key).unwrap())(&args).map_err(e)?;
            let nf = fns.len();
            drop(fns);
            if std::env::var("H3_DEBUG_COMPILE").is_ok() && !is_sol && !is_vsa {
                let mut wm = Weights { map: std::collections::HashMap::new() };
                for (k, a) in names.iter().zip(&args[10 + mask.is_some() as usize..]) { wm.map.insert(format!("b.{k}"), a.clone()); }
                let blk = TransformerBlock::load(&wm, "b", &self.cfg)?;
                let eg = blk.forward(&x, &cache[i], adaln_idx, rot, mask)?;
                let d = eg.subtract(&out[0]).map_err(e)?.abs().map_err(e)?.max(None).map_err(e)?.as_dtype(mlx_rs::Dtype::Float32).map_err(e)?;
                println!("debug block {i}: compiled vs eager max_abs {:?} names={}", d.item_exact::<f32>(), names.len());
            }
            let mut it = out.into_iter();
            x = it.next().ok_or_else(|| anyhow!("compiled block returned nothing"))?;
            let mut dens_eval = None;
            if is_vsa {
                vsa_rt.as_ref().unwrap().vsa_calls.set(vsa_rt.as_ref().unwrap().vsa_calls.get() + 1);
            } else if is_sol {
                let rt = sol_rt.as_ref().unwrap();
                if let Some(d) = it.next() {
                    if crate::sol::sol_log_enabled() { dens_eval = Some(d.clone()); rt.note_density(d); }
                }
                rt.sol_calls.set(rt.sol_calls.get() + 1);
            }
            // Dispatch GPU work non-blockingly, then overlap loading block i+1's lazy safetensors handles on CPU!
            if let Some(d) = &dens_eval { mlx_rs::transforms::async_eval([&x, d]).map_err(e)?; }
            else { mlx_rs::transforms::async_eval([&x]).map_err(e)?; }
            if i + 1 < n_layers && !crate::diag::enabled() {
                if let Some(h) = pending.take() { self.stream_stats.borrow_mut().prefetched_bytes += h.join().unwrap_or(0); }
                prefetched_w = Some(self.block_tensors(i + 1, &index.files[i + 1])?);
                if opts.prefetch && i + 2 < n_layers {
                    pending = Some(crate::weights::prefetch_ranges(index.ranges[i + 2].clone()));
                }
            }
            if let Some(d) = dens_eval { mlx_rs::transforms::eval([&x, &d]).map_err(e)?; }
            else { x.eval().map_err(e)?; }
            drop(args);
            { let mut st = self.stream_stats.borrow_mut(); st.compiled_calls += 1; st.compiled_fns = nf; st.traces = self.traces.borrow().len(); }
            println!("[dit] block {}/{} ({:.1}s)", i + 1, n_layers, t_step.elapsed().as_secs_f64());
            crate::diag::record(&format!("block{i}"), &x)?;
            if crate::diag::stop_after(i) { break; }
        }
        if let Some(h) = pending.take() { self.stream_stats.borrow_mut().prefetched_bytes += h.join().unwrap_or(0); }
        if opts.clear_cache { mlx_rs::memory::clear_cache().map_err(e)?; }
        Ok(x)
    }

    pub fn forward(&self, inp: &PackedInputs, modulation_cache: Option<&[Modulation]>, mask: Option<&Array>) -> Result<(Array, Array)> {
        self.forward_ex(inp, modulation_cache, mask, None)
    }

    pub fn forward_ex(&self, inp: &PackedInputs, modulation_cache: Option<&[Modulation]>, mask: Option<&Array>, pdd: Option<crate::pdd::PddContext>) -> Result<(Array, Array)> {
        let seq_len = inp.position_ids.shape()[0];
        use crate::diag::record;
        let rot = rope(&self.cfg, inp.position_ids)?;
        record("rope.cos", &rot.0)?; record("rope.sin", &rot.1)?;
        let video = self.video_patch_proj.forward(&inp.video_latents.as_dtype(self.video_patch_proj.param_dtype()).map_err(e)?)?;
        let audio = self.audio_patch_proj.forward(&inp.audio_latents.as_dtype(self.audio_patch_proj.param_dtype()).map_err(e)?)?;
        let text = self.condition_proj.forward(&inp.text_embeds.as_dtype(self.condition_proj.param_dtype()).map_err(e)?)?;
        record("video_embed", &video)?; record("audio_embed", &audio)?; record("text_proj", &text)?;
        let text = self.token_refiner(text)?;
        record("text_refined", &text)?;
        let dt = text.dtype();
        let (b, d) = (text.shape()[0], text.shape()[2]);

        // x = zeros; x[:, text_idx] = text; x[:, video_idx] = video; x[:, audio_idx] = audio
        // done as concat + gather with a host-built source index (pure copies, bit-exact).
        let (ti_a, vi_a, ai_a) = (
            inp.text_indices.as_dtype(Dtype::Int32).map_err(e)?,
            inp.video_indices.as_dtype(Dtype::Int32).map_err(e)?,
            inp.audio_indices.as_dtype(Dtype::Int32).map_err(e)?,
        );
        mlx_rs::transforms::eval([&ti_a, &vi_a, &ai_a]).map_err(e)?;
        let (ti, vi, ai) = (ti_a.as_slice::<i32>(), vi_a.as_slice::<i32>(), ai_a.as_slice::<i32>());
        let (nt, nv, na) = (ti.len() as i32, vi.len() as i32, ai.len() as i32);
        let zero_row = nt + nv + na;
        let mut src = vec![zero_row; seq_len as usize];
        for (j, &r) in ti.iter().enumerate() { src[r as usize] = j as i32; }
        for (j, &r) in vi.iter().enumerate() { src[r as usize] = nt + j as i32; }
        for (j, &r) in ai.iter().enumerate() { src[r as usize] = nt + nv + j as i32; }
        let zeros = ops::zeros_dtype(&[b, 1, d], dt).map_err(e)?;
        let cat = ops::concatenate(&[text, video.as_dtype(dt).map_err(e)?, audio.as_dtype(dt).map_err(e)?, zeros], 1).map_err(e)?;
        let mut x = take_axis(&cat, Array::from_slice(&src, &[seq_len]), 1).map_err(e)?;
        // Materialize packed hidden state and drop fp32/bf16 projection buffers (~1 GB at 768p) before entering blocks.
        if matches!(self.blocks, BlockSource::Streamed { .. }) && seq_len > 8192 {
            x.eval().map_err(e)?;
            drop(cat); drop(video); drop(audio);
            mlx_rs::memory::clear_cache().map_err(e)?;
        }

        // Pre-cast and reshape rotary tables once per step instead of 100x inside Attention.
        let rd = rot.0.shape()[1];
        let rot = (
            rot.0.as_dtype(dt).map_err(e)?.reshape(&[1, 1, -1, rd]).map_err(e)?,
            rot.1.as_dtype(dt).map_err(e)?.reshape(&[1, 1, -1, rd]).map_err(e)?,
        );

        record("x0", &x)?;
        let temb = self.timestep_condition(inp.timestep)?;
        record("temb", &temb)?;
        let adaln_idx = inp.timestep_indices.multiply(Array::from_int(MODALITY_NUM)).map_err(e)?
            .add(ops::maximum(inp.token_tags, Array::from_int(0)).map_err(e)?).map_err(e)?;

        let streamed = matches!(self.blocks, BlockSource::Streamed { .. });
        let stream_clear_cache = matches!(&self.blocks, BlockSource::Streamed { opts, .. } if opts.clear_cache);
        let chunk_size: Option<i32> = if !streamed {
            None
        } else if let Ok(v) = std::env::var("H3_CHUNK_TOKENS") {
            let n: i32 = v.parse().unwrap_or(0);
            if n > 0 { Some(n) } else { None }
        } else if seq_len > 8192 {
            Some(4096)
        } else {
            None
        };
        let stream_compile = matches!(&self.blocks, BlockSource::Streamed { opts, .. } if opts.compile);
        let chunk_compile = stream_compile && !(self.lora_active() && self.lora_compile.get() == LoraCompile::Eager);
        let default_cache_mb = if chunk_size.unwrap_or(0) >= 6144 { 512 } else { 256 };
        let chunk_cache_mb: usize = std::env::var("H3_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(default_cache_mb);
        if let Some(cs) = chunk_size {
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let ldt = if crate::lora::lora_fp32() { "f32" } else { "bf16" };
                println!("[low-ram] seq_len={seq_len}: chunked block path (chunk={cs}, compile={chunk_compile}, cache_limit={chunk_cache_mb} MiB, lora={ldt}) enabled");
            }
            if stream_clear_cache {
                mlx_rs::memory::set_cache_limit(chunk_cache_mb << 20).map_err(e)?;
                mlx_rs::memory::clear_cache().map_err(e)?;
            }
        }
        let vsa_rt = self.vsa.borrow().clone();
        let sol_rt = self.sol.borrow().clone();
        let use_compiled = chunk_size.is_none()
            && stream_compile && modulation_cache.is_some()
            && !(self.lora_active() && self.lora_compile.get() == LoraCompile::Eager)
            && !(sol_rt.is_some() && !self.sol_compile.get());
        if use_compiled {
            x = self.run_streamed_compiled(x, modulation_cache.unwrap(), &adaln_idx, (&rot.0, &rot.1), mask)?;
        } else {
            let n_layers = self.cfg.num_layers as usize;
            let t_step = std::time::Instant::now();
            self.for_each_block(|i, blk| {
            if crate::diag::stopped() { return Ok(None); }
            let m = match modulation_cache {
                Some(c) => c[i].clone(),
                None => blk.adaln_proj.as_ref().ok_or_else(|| anyhow!("block {i}: no adaln_proj and no cache"))?.forward(&temb)?,
            };
            let sctx = vsa_rt.as_deref().map(|r| SolCtx::Vsa(r, i))
                .or_else(|| sol_rt.as_deref().map(|r| SolCtx::Eager(r, i)));
            let mut async_tail: Option<Array> = None;
            x = if crate::diag::block_stages() == Some(i) { blk.forward_diag(i, &x, &m, &adaln_idx, (&rot.0, &rot.1), mask)? }
                else if let Some(cs) = chunk_size {
                    let cc = if chunk_compile { Some(&self.chunk_compiled) } else { None };
                    let per_blk_clear = stream_clear_cache && chunk_cache_mb == 0;
                    let padded = if chunk_compile { self.block_padded_lora_map(i) } else { None };
                    let out = blk.forward_chunked(&x, &m, &adaln_idx, (&rot.0, &rot.1), mask, sctx, cs, per_blk_clear, &self.cfg, cc, padded.as_ref())?;
                    if !per_blk_clear { async_tail = Some(out.clone()); }
                    out
                }
                else { blk.forward_ex(&x, &m, &adaln_idx, (&rot.0, &rot.1), mask, sctx)? };
            if streamed {
                if let Some(d) = sol_rt.as_deref().and_then(|r| r.last_density()) {
                    mlx_rs::transforms::eval([&x, &d]).map_err(e)?;
                    async_tail = None;
                } else if chunk_size.is_none() {
                    x.eval().map_err(e)?;
                }
                let mut st = self.stream_stats.borrow_mut();
                if chunk_size.is_some() && chunk_compile {
                    st.compiled_calls += 1;
                    let cc = self.chunk_compiled.borrow();
                    st.compiled_fns = cc.qkv.len() + cc.mlp.len();
                } else {
                    st.eager_calls += 1;
                }
            } // block_streaming.py: mx.eval(x) per block
            if streamed {
                println!("[dit] block {}/{} ({:.1}s)", i + 1, n_layers, t_step.elapsed().as_secs_f64());
            }
            record(&format!("block{i}"), &x)?;
            crate::diag::stop_after(i);
            Ok(async_tail)
        })?; }
        if crate::diag::stopped() { return Ok((x.clone(), x)); }

        // final_layer.norm_out
        let act = if self.cfg.uses_adaln_curve() { temb.clone() } else { silu(&temb)? };
        let h = self.final_adaln.forward(&act.as_dtype(self.final_adaln.param_dtype()).map_err(e)?)?;
        let ss = ops::split_at_indices(&h, &[self.cfg.hidden_size], -1).map_err(e)?;
        let shift = take_axis(&ss[0], inp.timestep_indices, 0).map_err(e)?;
        let scale = take_axis(&ss[1], inp.timestep_indices, 0).map_err(e)?;
        let xn = self.final_norm.forward(&x)?;
        let xn = xn.multiply(scalar(1.0, scale.dtype())?.add(&scale).map_err(e)?).map_err(e)?.add(&shift).map_err(e)?;
        record("final_norm", &xn)?;
        let hv = take_axis(&xn, inp.video_indices, 1).map_err(e)?.as_dtype(self.video_out.param_dtype()).map_err(e)?;
        let ha = take_axis(&xn, inp.audio_indices, 1).map_err(e)?.as_dtype(self.audio_out.param_dtype()).map_err(e)?;
        if self.cfg.pdd_steps > 1 {
            use crate::pdd::{head_span, project_bank, validate_stream_pair};
            let c = pdd.ok_or_else(|| anyhow!("PDD requires current/next video+audio sigmas and shifts from the sampler."))?;
            let n = self.cfg.pdd_steps as i64;
            let (start, stop) = head_span(n, c.sv, c.svn, c.shift_v)?;
            validate_stream_pair(&c)?;
            let v = project_bank(&self.video_out, &hv, n, start, stop, c.shift_v)?;
            let a = project_bank(&self.audio_out, &ha, n, start, stop, c.shift_a)?;
            record("video_out", &v)?; record("audio_out", &a)?;
            return Ok((v, a));
        }
        let v = self.video_out.forward(&hv)?;
        let a = self.audio_out.forward(&ha)?;
        record("video_out", &v)?; record("audio_out", &a)?;
        Ok((v, a))
    }
}

/// The compiled block graph: args = [x, 6 modulation tables, adaln_idx, cos, sin, (mask), weights...]
fn make_compiled(cfg: DiTConfig, names: Vec<String>, has_mask: bool, vsa_meta: Option<crate::vsa::VsaTraceMeta>) -> CompiledBlock {
    let f = move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
        let off = 10 + has_mask as usize;
        let mut wm = Weights { map: std::collections::HashMap::new() };
        for (k, a) in names.iter().zip(&args[off..]) { wm.map.insert(format!("b.{k}"), a.clone()); }
        let ex = |x: anyhow::Error| mlx_rs::error::Exception::custom(x.to_string());
        let blk = TransformerBlock::load(&wm, "b", &cfg).map_err(ex)?;
        for (rel, l) in blk.linears() {
            let mut terms = vec![];
            for j in 0.. {
                let g = |k: &str| wm.map.get(&format!("b.~lora/{rel}/{j}/{k}")).cloned();
                let (Some(a), Some(b), Some(s)) = (g("a"), g("b"), g("s")) else { break };
                terms.push(crate::lora::Term { a, b, scale: 0.0, s: Some(s) });
            }
            if !terms.is_empty() { l.set_lora(terms); }
        }
        let m = if has_mask { Some(&args[10]) } else { None };
        if let Some(meta) = &vsa_meta {
            let gv = |k: &str| wm.map.get(&format!("b.~vsa/{k}")).cloned();
            if let (Some(gather), Some(inv), Some(inv_vid), Some(bl)) = (gv("gather"), gv("inv"), gv("inv_vid"), gv("bl")) {
                let va = crate::vsa::VsaArgs { gather, inv, inv_vid, bl, meta: meta.clone() };
                let y = blk.forward_ex(&args[0], &args[1..7], &args[7], (&args[8], &args[9]), m, Some(SolCtx::VsaTraced(&va))).map_err(ex)?;
                return Ok(vec![y]);
            }
        }
        let g = |k: &str| wm.map.get(&format!("b.~sol/{k}")).cloned();
        if let (Some(gather), Some(inv), Some(bl), Some(neigh), Some(tau)) = (g("gather"), g("inv"), g("bl"), g("neigh"), g("tau")) {
            let sa = crate::sol::SolArgs { gather, inv, bl, neigh, tau, tau_host: None };
            let dens = std::cell::RefCell::new(None);
            let y = blk.forward_ex(&args[0], &args[1..7], &args[7], (&args[8], &args[9]), m, Some(SolCtx::Traced(&sa, &dens))).map_err(ex)?;
            let d = dens.into_inner().ok_or_else(|| mlx_rs::error::Exception::custom("sol density missing"))?;
            return Ok(vec![y, d]);
        }
        Ok(vec![blk.forward(&args[0], &args[1..7], &args[7], (&args[8], &args[9]), m).map_err(ex)?])
    };
    let mut c = mlx_rs::transforms::compile::compile(f, false);
    Box::new(move |a: &[Array]| c(a))
}
