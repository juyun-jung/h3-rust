//! Opt-in MiniMax-H3 Video Sparse Attention (VSA) on mlx-rs, porting `minimax_h3_mlx/vsa.py`
//! and `vsa_simd.py` (FastVideo / ComfyUI 10Eros-Max compatible), with zero-copy `[1, H, N, D]` /
//! `[H, n_tiles, TILE, D]` tiling, Metal `h3_sol_block_sums` tile pooling (avoiding fp32 full-sequence
//! upcasts and `[S+1]` zero-row concats), and `mx.compile` block-fusion support.
use crate::sol::{Geometry, BLOCK};
use anyhow::{anyhow, bail, Result};
#[cfg(feature = "metal")]
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::{self, indexing::take_axis};
use mlx_rs::{fast, Array, Dtype};
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
#[cfg(feature = "metal")]
use std::rc::Rc;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

pub const DEFAULT_VSA_KEEP: f64 = 0.10;
pub const DEFAULT_VSA_MIN_TOKENS: usize = crate::sol::MIN_TOKENS;
pub const DEFAULT_VSA_DENSE_BLOCKS: &str = crate::sol::DEFAULT_DENSE_BLOCKS;
const GATHER_TARGET_BYTES: usize = 2usize << 30;
const GATHER_MIN_BYTES: usize = 256usize << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsaBackend { Reference, Simd }

impl VsaBackend {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "reference" | "ref" => Ok(Self::Reference),
            "simd" => Ok(Self::Simd),
            x => bail!("--vsa-backend must be reference|simd, got {x:?}"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self { Self::Reference => "reference", Self::Simd => "simd" }
    }
}

#[derive(Debug, Clone)]
pub struct VsaConfig {
    pub keep: f64,
    pub dense_blocks: BTreeSet<usize>,
    pub min_tokens: usize,
    pub backend: VsaBackend,
    pub query_chunk: Option<usize>,
}

impl VsaConfig {
    pub fn new(keep: f64, dense_blocks: BTreeSet<usize>, min_tokens: usize, backend: VsaBackend) -> Result<Self> {
        if !keep.is_finite() || keep <= 0.0 || keep > 1.0 {
            bail!("--vsa-keep must be in (0, 1], got {keep}");
        }
        Ok(Self { keep, dense_blocks, min_tokens, backend, query_chunk: None })
    }
    pub fn describe(&self) -> String {
        format!("backend={} keep={:.3} (sparsity {:.1}%) min_tokens={}", self.backend.as_str(), self.keep, (1.0 - self.keep) * 100.0, self.min_tokens)
    }
}

pub fn compute_topk(keep: f64, n_blocks: usize) -> usize {
    if n_blocks == 0 { return 0; }
    ((keep * n_blocks as f64).ceil() as usize).clamp(1, n_blocks)
}

fn gather_query_chunk(heads: usize, dim: usize, k_sel: usize, tile: usize, n_q: usize, override_chunk: Option<usize>) -> usize {
    if n_q == 0 { return 1; }
    if let Some(c) = override_chunk { return c.clamp(1, n_q); }
    let per_q = (4usize).saturating_mul(heads).saturating_mul(k_sel.max(1)).saturating_mul(tile).saturating_mul(dim);
    if per_q == 0 { return n_q; }
    let budget = GATHER_TARGET_BYTES.max(GATHER_MIN_BYTES);
    (budget / per_q).clamp(1, n_q)
}

/// Static scalar/layout metadata captured by a compiled VSA block.
#[derive(Debug, Clone)]
pub struct VsaTraceMeta {
    pub keep: f64,
    pub backend: VsaBackend,
    pub all_tiles_full: bool,
    pub pref: usize,
    pub n_prefix: usize,
    pub n_video: usize,
    pub query_chunk: Option<usize>,
}

impl VsaTraceMeta {
    pub fn sig(&self) -> String {
        format!("vsa:{}:{}:{}:{}:{}:{}:{:?}",
            self.backend.as_str(), self.keep.to_bits(), self.all_tiles_full as u8,
            self.pref, self.n_prefix, self.n_video, self.query_chunk)
    }
}

/// Array inputs + metadata for VSA attention (usable both eagerly and inside `mx.compile`).
pub struct VsaArgs {
    /// Gather index `[n_tiles * 64]` with `-1 -> 0` (no `[S+1]` concat needed).
    pub gather: Array,
    /// Full inverse permutation `[seq_len]`.
    pub inv: Array,
    /// Video-only inverse permutation `[seq_len - pref]` (`inv[pref..] - n_prefix * 64`).
    pub inv_vid: Array,
    /// Valid row count per tile `[n_tiles]`.
    pub bl: Array,
    pub meta: VsaTraceMeta,
}

pub struct VsaRuntime {
    pub config: VsaConfig,
    pub geo: Geometry,
    gather: Array,
    inv: Array,
    inv_vid: Array,
    bl: Array,
    pub all_tiles_full: bool,
    pub vsa_calls: Cell<usize>,
    pub dense_calls: Cell<usize>,
}

impl VsaRuntime {
    pub fn new(config: VsaConfig, geo: Geometry) -> Self {
        let g = geo.gather_index(); // maps -1 -> 0
        let all_tiles_full = geo.block_len.iter().all(|&l| l as usize == BLOCK);
        let pref = geo.prefix_len;
        let vid_inv: Vec<i32> = geo.inv[pref..].iter().map(|&pos| pos - (geo.n_prefix_tiles * BLOCK) as i32).collect();
        Self {
            gather: Array::from_slice(&g, &[g.len() as i32]),
            inv: Array::from_slice(&geo.inv, &[geo.inv.len() as i32]),
            inv_vid: Array::from_slice(&vid_inv, &[vid_inv.len() as i32]),
            bl: Array::from_slice(&geo.block_len, &[geo.block_len.len() as i32]),
            all_tiles_full,
            config,
            geo,
            vsa_calls: Cell::new(0),
            dense_calls: Cell::new(0),
        }
    }

    pub fn use_for(&self, block_index: usize, seq_len: usize) -> bool {
        seq_len >= self.config.min_tokens && !self.config.dense_blocks.contains(&block_index)
    }

    /// Pre-warm Metal kernels before entering `mx.compile` tracing, and return `VsaArgs`.
    pub fn args_for_compile(&self, head_dim: usize) -> VsaArgs {
        let _ = crate::sol::sum_kernel_available();
        let mut backend = self.config.backend;
        if backend == VsaBackend::Simd && (!simd_supported(BLOCK, head_dim) || !simd_available()) {
            backend = VsaBackend::Reference;
        }
        VsaArgs {
            gather: self.gather.clone(),
            inv: self.inv.clone(),
            inv_vid: self.inv_vid.clone(),
            bl: self.bl.clone(),
            meta: VsaTraceMeta {
                keep: self.config.keep,
                backend,
                all_tiles_full: self.all_tiles_full,
                pref: self.geo.prefix_len,
                n_prefix: self.geo.n_prefix_tiles,
                n_video: self.geo.n_video_tiles,
                query_chunk: self.config.query_chunk,
            },
        }
    }

    /// Eager entry: `q, k, v` are `[1, H, S, D]`; optional `gate` is `[1, H, S, D]` (or `[S, H, D]`).
    pub fn attention(&self, q: &Array, k: &Array, v: &Array, scale: f64, gate: Option<&Array>) -> Result<Array> {
        let a = self.args_for_compile(q.shape()[3] as usize);
        let out = a.attention(q, k, v, scale, gate, false)?;
        self.vsa_calls.set(self.vsa_calls.get() + 1);
        Ok(out)
    }
}

impl VsaArgs {
    /// Runs directly on `[1, H, S, D]` Q/K/V without transposing to/from `[S, H, D]`.
    /// `gate` may be `[1, H, S, D]` or `[S, H, D]`.
    pub fn attention(&self, q: &Array, k: &Array, v: &Array, scale: f64, gate: Option<&Array>, traced: bool) -> Result<Array> {
        use mlx_rs::ops::indexing::IndexOp;
        let sh = q.shape();
        let (heads, seq_len, dim) = (sh[1] as usize, sh[2] as usize, sh[3] as usize);
        let dt = q.dtype();
        let pref = self.meta.pref;
        let n_prefix = self.meta.n_prefix;
        let n_video = self.meta.n_video;
        let n_tiles = n_prefix + n_video;
        let tile = BLOCK;
        let n_pad = n_tiles * tile;

        // 1. Prefix queries attend densely over all keys directly in [1, H, S, D] (zero transposes).
        let prefix_out = if pref > 0 {
            let qp = q.index((.., .., ..pref as i32, ..));
            fast::scaled_dot_product_attention(&qp, k, v, scale as f32, None, None).map_err(e)?
        } else {
            ops::zeros_dtype(&[1, heads as i32, 0, dim as i32], dt).map_err(e)?
        };
        if n_video == 0 {
            if pref == seq_len { return Ok(prefix_out); }
            let tail = ops::zeros_dtype(&[1, heads as i32, (seq_len - pref) as i32, dim as i32], dt).map_err(e)?;
            return if pref > 0 { ops::concatenate(&[prefix_out, tail], 2).map_err(e) } else { Ok(tail) };
        }

        // 2. Gather along axis 2 -> contiguous [1, H, N, D], which is layout-identical to [H, n_tiles, TILE, D]!
        let q4 = take_axis(q, &self.gather, 2).map_err(e)?;
        let k4 = take_axis(k, &self.gather, 2).map_err(e)?;
        let v4 = take_axis(v, &self.gather, 2).map_err(e)?;

        // 3. Tile mean pooling in fp32 via Metal `h3_sol_block_sums` (no fp32 full-sequence copies!).
        let denom = ops::maximum(self.bl.as_dtype(Dtype::Float32).map_err(e)?, Array::from_f32(1.0)).map_err(e)?
            .reshape(&[1, n_tiles as i32, 1]).map_err(e)?;
        let (q_pool, k_pool, v_pool_opt) = if crate::sol::sum_kernel_available() {
            let ip = Array::from_slice(&[heads as i32, n_pad as i32, n_tiles as i32], &[3]);
            let sums = crate::sol::run_sum(&q4, &k4, &v4, &self.bl, &ip, vec![1, heads as i32, n_tiles as i32, dim as i32])?;
            let qp = sums[0].squeeze_axes(&[0]).map_err(e)?.divide(&denom).map_err(e)?;
            let kp = sums[1].squeeze_axes(&[0]).map_err(e)?.divide(&denom).map_err(e)?;
            let vp = if gate.is_some() {
                Some(sums[2].squeeze_axes(&[0]).map_err(e)?.divide(&denom).map_err(e)?)
            } else { None };
            (qp, kp, vp)
        } else {
            // Pure-MLX masked sum fallback when Metal block_sums kernel is unavailable.
            let offs = Array::arange::<_, i32>(None, tile as i32, None).map_err(e)?.reshape(&[1, 1, tile as i32, 1]).map_err(e)?;
            let valid = offs.lt(self.bl.reshape(&[1, n_tiles as i32, 1, 1]).map_err(e)?).map_err(e)?.as_dtype(Dtype::Float32).map_err(e)?;
            let pool = |x4: &Array| -> Result<Array> {
                x4.reshape(&[heads as i32, n_tiles as i32, tile as i32, dim as i32]).map_err(e)?
                    .as_dtype(Dtype::Float32).map_err(e)?.multiply(&valid).map_err(e)?
                    .sum_axis(2, false).map_err(e)?.divide(&denom).map_err(e)
            };
            let vp = if gate.is_some() { Some(pool(&v4)?) } else { None };
            (pool(&q4)?, pool(&k4)?, vp)
        };

        let q_pool_v = q_pool.index((.., n_prefix as i32.., ..));
        let scores = q_pool_v.matmul(k_pool.transpose_axes(&[0, 2, 1]).map_err(e)?).map_err(e)?
            .multiply(Array::from_f32(scale as f32)).map_err(e)?;
        let block_idx = select_block_indices(&scores, n_prefix, n_video, self.meta.keep)?;
        let k_sel = block_idx.shape()[2] as usize;

        // Zero-copy views as [H, n_tiles, TILE, D]
        let q_h = q4.reshape(&[heads as i32, n_tiles as i32, tile as i32, dim as i32]).map_err(e)?;
        let k_h = k4.reshape(&[heads as i32, n_tiles as i32, tile as i32, dim as i32]).map_err(e)?;
        let v_h = v4.reshape(&[heads as i32, n_tiles as i32, tile as i32, dim as i32]).map_err(e)?;

        // 4. Video sparse attention -> [1, H, n_video * TILE, D]
        let video_h = if self.meta.backend == VsaBackend::Simd && simd_supported(tile, dim) && (traced || simd_available()) {
            match run_simd_v2(&q_h, &k_h, &v_h, &block_idx, &self.bl, n_prefix, n_video, tile, scale) {
                Ok(out_h) => {
                    out_h.index((.., n_prefix as i32.., .., ..))
                        .reshape(&[1, heads as i32, (n_video * tile) as i32, dim as i32]).map_err(e)?
                        .as_dtype(dt).map_err(e)?
                }
                Err(err) if !traced => {
                    warn_simd_once(&format!("VSA Metal SIMD kernel failed ({err:#}); falling back to reference backend"));
                    disable_simd();
                    self.gather_sdpa_video(&q_h, &k_h, &v_h, &block_idx, heads, dim, scale, n_prefix, n_video, n_tiles, k_sel, dt, traced)?
                }
                Err(err) => return Err(err),
            }
        } else {
            self.gather_sdpa_video(&q_h, &k_h, &v_h, &block_idx, heads, dim, scale, n_prefix, n_video, n_tiles, k_sel, dt, traced)?
        };

        // 5. Untile video rows directly in [1, H, ., D] and concatenate with prefix_out.
        let seq_out = if pref > 0 {
            let vid_out = take_axis(&video_h, &self.inv_vid, 2).map_err(e)?;
            ops::concatenate(&[prefix_out, vid_out], 2).map_err(e)?
        } else {
            take_axis(&video_h, &self.inv, 2).map_err(e)?
        };

        // 6. Optional `to_gate_compress` coarse branch.
        let seq_out = if let Some(g) = gate {
            let g4 = if g.ndim() == 3 {
                // [S, H, D] -> [1, H, S, D]
                g.transpose_axes(&[1, 0, 2]).map_err(e)?.expand_dims(0).map_err(e)?
            } else {
                g.clone()
            };
            let g_tiled = take_axis(&g4, &self.gather, 2).map_err(e)?
                .reshape(&[1, heads as i32, n_tiles as i32, tile as i32, dim as i32]).map_err(e)?;
            let all_scores = q_pool.matmul(k_pool.transpose_axes(&[0, 2, 1]).map_err(e)?).map_err(e)?
                .multiply(Array::from_f32(scale as f32)).map_err(e)?;
            let attn = ops::softmax_axis(&all_scores, -1, None).map_err(e)?;
            let v_pool = v_pool_opt.unwrap();
            let coarse = attn.matmul(&v_pool).map_err(e)? // [H, n_tiles, D]
                .reshape(&[1, heads as i32, n_tiles as i32, 1, dim as i32]).map_err(e)?.as_dtype(dt).map_err(e)?;
            let gated = g_tiled.multiply(&coarse).map_err(e)?
                .reshape(&[1, heads as i32, n_pad as i32, dim as i32]).map_err(e)?;
            let gated_seq = take_axis(&gated, &self.inv, 2).map_err(e)?;
            seq_out.add(&gated_seq).map_err(e)?
        } else {
            seq_out
        };

        seq_out.as_dtype(dt).map_err(e)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_sdpa_video(
        &self, q_h: &Array, k_h: &Array, v_h: &Array, block_idx: &Array,
        heads: usize, dim: usize, scale: f64, n_prefix: usize, n_video: usize, n_tiles: usize, k_sel: usize, dt: Dtype, traced: bool,
    ) -> Result<Array> {
        use mlx_rs::ops::indexing::IndexOp;
        let tile = BLOCK;
        let q_video = q_h.index((.., n_prefix as i32.., .., ..));
        let k_rows = k_h.reshape(&[(heads * n_tiles) as i32, (tile * dim) as i32]).map_err(e)?;
        let v_rows = v_h.reshape(&[(heads * n_tiles) as i32, (tile * dim) as i32]).map_err(e)?;
        let head_off = Array::arange::<_, i32>(None, heads as i32, None).map_err(e)?
            .multiply(Array::from_int(n_tiles as i32)).map_err(e)?
            .reshape(&[heads as i32, 1, 1]).map_err(e)?;
        let tile_offsets = if self.meta.all_tiles_full {
            None
        } else {
            Some(Array::arange::<_, i32>(None, tile as i32, None).map_err(e)?.reshape(&[1, 1, 1, tile as i32]).map_err(e)?)
        };

        let chunk = gather_query_chunk(heads, dim, k_sel, tile, n_video, self.meta.query_chunk);
        let mut chunks: Vec<Array> = Vec::with_capacity(n_video.div_ceil(chunk));
        let mut start = 0usize;
        while start < n_video {
            let end = (start + chunk).min(n_video);
            let nc = end - start;
            let idx = block_idx.index((.., start as i32..end as i32, ..));
            let flat = idx.add(&head_off).map_err(e)?.reshape(&[-1]).map_err(e)?;
            let gk = take_axis(&k_rows, &flat, 0).map_err(e)?.reshape(&[1, (heads * nc) as i32, (k_sel * tile) as i32, dim as i32]).map_err(e)?;
            let gv = take_axis(&v_rows, &flat, 0).map_err(e)?.reshape(&[1, (heads * nc) as i32, (k_sel * tile) as i32, dim as i32]).map_err(e)?;
            let qb = q_video.index((.., start as i32..end as i32, .., ..))
                .reshape(&[1, (heads * nc) as i32, tile as i32, dim as i32]).map_err(e)?;
            let mask = if let Some(offs) = &tile_offsets {
                let sel_sizes = take_axis(&self.bl, &idx.reshape(&[-1]).map_err(e)?, 0).map_err(e)?
                    .reshape(&[heads as i32, nc as i32, k_sel as i32, 1]).map_err(e)?;
                let valid = offs.lt(&sel_sizes).map_err(e)?
                    .reshape(&[1, (heads * nc) as i32, 1, (k_sel * tile) as i32]).map_err(e)?;
                Some(valid)
            } else {
                None
            };
            let out = match &mask {
                Some(m) => fast::scaled_dot_product_attention(&qb, &gk, &gv, scale as f32, m, None).map_err(e)?,
                None => fast::scaled_dot_product_attention(&qb, &gk, &gv, scale as f32, None, None).map_err(e)?,
            };
            let out = out.squeeze_axes(&[0]).map_err(e)?.reshape(&[heads as i32, nc as i32, tile as i32, dim as i32]).map_err(e)?;
            if !traced { out.eval().map_err(e)?; }
            chunks.push(out);
            start = end;
        }
        let video = if chunks.len() > 1 { ops::concatenate(&chunks, 1).map_err(e)? } else { chunks.pop().unwrap() };
        video.reshape(&[1, heads as i32, (n_video * tile) as i32, dim as i32]).map_err(e)?
            .as_dtype(dt).map_err(e)
    }
}

fn select_block_indices(scores: &Array, n_prefix: usize, n_video: usize, keep: f64) -> Result<Array> {
    use mlx_rs::ops::indexing::IndexOp;
    let sh = scores.shape();
    let (heads, n_q) = (sh[0], sh[1]);
    let k = compute_topk(keep, n_video);
    if n_video == 0 {
        let ar = Array::arange::<_, i32>(None, n_prefix as i32, None).map_err(e)?;
        return ops::broadcast_to(&ar, &[heads, n_q, n_prefix as i32]).map_err(e);
    }
    let vid = if k >= n_video {
        let ar = Array::arange::<_, i32>(None, n_video as i32, None).map_err(e)?;
        ops::broadcast_to(&ar, &[heads, n_q, n_video as i32]).map_err(e)?
    } else {
        let vs = scores.index((.., .., n_prefix as i32..));
        let neg = vs.negative().map_err(e)?;
        let part = ops::argpartition_axis(&neg, (k - 1) as i32, -1).map_err(e)?;
        part.index((.., .., ..k as i32)).as_dtype(Dtype::Int32).map_err(e)?
    };
    let vid = vid.add(Array::from_int(n_prefix as i32)).map_err(e)?;
    if n_prefix > 0 {
        let ar = Array::arange::<_, i32>(None, n_prefix as i32, None).map_err(e)?;
        let pref = ops::broadcast_to(&ar, &[heads, n_q, n_prefix as i32]).map_err(e)?;
        ops::concatenate(&[pref, vid], -1).map_err(e)
    } else {
        Ok(vid)
    }
}

// ------------------------------------------------------------------------------------------------
// Metal SIMD-group MMA kernel (v2)

const SIMD_THREADS: i32 = 128;
const SIMD_ROWS_PER_GROUP: usize = 32;
const SIMD_HEADER: &str = "#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";

pub fn simd_supported(tile: usize, dim: usize) -> bool {
    (tile == 64 || tile == 128) && dim == 128
}

thread_local! {
    static SIMD_WARNED: Cell<bool> = const { Cell::new(false) };
    static SIMD_DISABLED: Cell<bool> = const { Cell::new(false) };
    #[cfg(feature = "metal")]
    static SIMD_KERNEL: RefCell<Option<std::result::Result<Rc<MetalKernel>, String>>> = const { RefCell::new(None) };
}

fn warn_simd_once(msg: &str) {
    if !SIMD_WARNED.get() {
        SIMD_WARNED.set(true);
        eprintln!("warning: {msg}");
    }
}
fn disable_simd() { SIMD_DISABLED.set(true); }

pub fn simd_available() -> bool {
    if SIMD_DISABLED.get() { return false; }
    #[cfg(feature = "metal")]
    { simd_kernel().is_ok() }
    #[cfg(not(feature = "metal"))]
    { false }
}

#[cfg(feature = "metal")]
fn simd_kernel() -> Result<Rc<MetalKernel>> {
    SIMD_KERNEL.with(|cell| {
        if let Some(res) = cell.borrow().as_ref() {
            return res.clone().map_err(|s| anyhow!("{s}"));
        }
        let built = MetalKernel::new(
            "h3_vsa_simdgroup_mma_v2",
            &["q", "k", "v", "block_idx", "block_num", "vbs", "meta_i", "meta_f"],
            &["out"],
            include_str!("vsa_kernels/simd_v2.metal"),
            MetalKernelOptions { header: SIMD_HEADER.to_string(), ..Default::default() },
        ).map(Rc::new).map_err(|x| format!("VSA SIMD kernel compile failed: {x:?}"));
        *cell.borrow_mut() = Some(built.clone());
        built.map_err(|s| anyhow!("{s}"))
    })
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn run_simd_v2(
    q_h: &Array, k_h: &Array, v_h: &Array, block_idx: &Array, block_len: &Array,
    n_prefix: usize, n_video: usize, tile: usize, scale: f64,
) -> Result<Array> {
    let kern = simd_kernel()?;
    let sh = q_h.shape();
    let (heads, n_tiles, dim) = (sh[0], sh[1], sh[3]);
    let k_sel = block_idx.shape()[2];
    let idx_s = if k_sel > 1 { ops::sort_axis(block_idx, -1).map_err(e)? } else { block_idx.clone() };
    let block_num = ops::full::<i32>(&[heads, n_video as i32], Array::from_int(k_sel)).map_err(e)?;
    // MLX `contiguous()` is an O(1) no-op when already row-contiguous (e.g. from take_axis),
    // and materializes broadcast views like `ops::full` (`block_num`) required by raw Metal indexing.
    let q = q_h.contiguous().map_err(e)?;
    let k = k_h.contiguous().map_err(e)?;
    let v = v_h.contiguous().map_err(e)?;
    let idx_c = idx_s.as_dtype(Dtype::Int32).map_err(e)?.contiguous().map_err(e)?;
    let bn_c = block_num.contiguous().map_err(e)?;
    let bl_c = block_len.as_dtype(Dtype::Int32).map_err(e)?.contiguous().map_err(e)?;
    let meta_i = Array::from_slice(&[dim, tile as i32, n_tiles, n_tiles, k_sel, n_prefix as i32, n_video as i32, heads], &[8]);
    let meta_f = Array::from_slice(&[scale as f32], &[1]);
    let dt = q.dtype();
    let bk: i32 = match dt { Dtype::Float16 | Dtype::Bfloat16 => 32, _ => 16 };
    let grid = (SIMD_THREADS * (tile / SIMD_ROWS_PER_GROUP) as i32, n_video as i32, heads);
    // SAFETY: kernel writes every valid row in n_prefix..n_tiles for each head; init_value=0 covers padding.
    let outs = unsafe {
        kern.apply(
            &[&q, &k, &v, &idx_c, &bn_c, &bl_c, &meta_i, &meta_f],
            &[MetalKernelOutput { shape: sh.to_vec(), dtype: dt }],
            grid,
            (SIMD_THREADS, 1, 1),
            MetalKernelApplyOptions {
                template_args: vec![("T".into(), TemplateArg::Dtype(dt)), ("TILE".into(), TemplateArg::Int(tile as i32)), ("BK".into(), TemplateArg::Int(bk))],
                init_value: Some(0.0),
                ..Default::default()
            },
        )
    }.map_err(e)?;
    outs.into_iter().next().ok_or_else(|| anyhow!("VSA SIMD kernel returned nothing"))
}

#[cfg(not(feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn run_simd_v2(
    _q_h: &Array, _k_h: &Array, _v_h: &Array, _block_idx: &Array, _block_len: &Array,
    _n_prefix: usize, _n_video: usize, _tile: usize, _scale: f64,
) -> Result<Array> {
    bail!("VSA SIMD kernel requires metal feature")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sol::geometry_from_layout;

    #[test]
    fn vsa_keep1_matches_dense_reference_and_simd() -> Result<()> {
        let (h, d) = (2i32, 128i32);
        let (nf, lh, lw) = (2usize, 8usize, 8usize);
        let pref = 10usize;
        let seq = pref + nf * (lh / 2) * (lw / 2);
        let geo = geometry_from_layout(seq, nf, lh, lw, (1, 2, 2))?;
        mlx_rs::random::seed(123).map_err(e)?;
        let q = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let k = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let v = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let scale = (d as f64).powf(-0.5);
        let dense = fast::scaled_dot_product_attention(&q, &k, &v, scale as f32, None, None).map_err(e)?;

        for backend in [VsaBackend::Reference, VsaBackend::Simd] {
            let cfg = VsaConfig::new(1.0, BTreeSet::new(), 0, backend)?;
            let rt = VsaRuntime::new(cfg, geo.clone());
            let got = rt.attention(&q, &k, &v, scale, None)?;
            let diff = got.as_dtype(Dtype::Float32).map_err(e)?.subtract(&dense.as_dtype(Dtype::Float32).map_err(e)?)
                .map_err(e)?.abs().map_err(e)?.max(None).map_err(e)?;
            diff.eval().map_err(e)?;
            let max_abs = diff.item_exact::<f32>();
            assert!(max_abs < 2e-2, "{backend:?} max_abs={max_abs}");
        }
        Ok(())
    }

    #[test]
    fn vsa_gate_compress_runs() -> Result<()> {
        let (h, d) = (2i32, 128i32);
        let seq = 10 + 32;
        let geo = geometry_from_layout(seq, 2, 8, 8, (1, 2, 2))?;
        mlx_rs::random::seed(7).map_err(e)?;
        let q = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let k = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let v = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let g = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let scale = (d as f64).powf(-0.5);
        let cfg = VsaConfig::new(0.5, BTreeSet::new(), 0, VsaBackend::Reference)?;
        let rt = VsaRuntime::new(cfg, geo);
        let out_no_gate = rt.attention(&q, &k, &v, scale, None)?;
        let out_gate = rt.attention(&q, &k, &v, scale, Some(&g))?;
        let diff = out_gate.as_dtype(Dtype::Float32).map_err(e)?.subtract(&out_no_gate.as_dtype(Dtype::Float32).map_err(e)?)
            .map_err(e)?.abs().map_err(e)?.max(None).map_err(e)?;
        diff.eval().map_err(e)?;
        assert!(diff.item_exact::<f32>() > 1e-4, "gate branch had no effect");
        Ok(())
    }

    #[test]
    fn vsa_compiled_matches_eager() -> Result<()> {
        let (h, d) = (2i32, 128i32);
        let seq = 10 + 32;
        let geo = geometry_from_layout(seq, 2, 8, 8, (1, 2, 2))?;
        mlx_rs::random::seed(99).map_err(e)?;
        let q = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let k = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let v = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let g = mlx_rs::random::normal::<f32>(&[1, h, seq as i32, d], None, None, None).map_err(e)?.as_dtype(Dtype::Bfloat16).map_err(e)?;
        let scale = (d as f64).powf(-0.5);

        for backend in [VsaBackend::Reference, VsaBackend::Simd] {
            let cfg = VsaConfig::new(0.5, BTreeSet::new(), 0, backend)?;
            let rt = VsaRuntime::new(cfg, geo.clone());
            let eager = rt.attention(&q, &k, &v, scale, Some(&g))?;
            eager.eval().map_err(e)?;

            let va = rt.args_for_compile(d as usize);
            let meta = va.meta.clone();
            let mut compiled = mlx_rs::transforms::compile::compile(
                move |args: &[Array]| -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> {
                    let a = VsaArgs {
                        gather: args[4].clone(), inv: args[5].clone(), inv_vid: args[6].clone(), bl: args[7].clone(),
                        meta: meta.clone(),
                    };
                    let y = a.attention(&args[0], &args[1], &args[2], scale, Some(&args[3]), true)
                        .map_err(|x| mlx_rs::error::Exception::custom(x.to_string()))?;
                    Ok(vec![y])
                },
                false,
            );
            let out = compiled(&[q.clone(), k.clone(), v.clone(), g.clone(), va.gather, va.inv, va.inv_vid, va.bl]).map_err(e)?;
            let diff = out[0].as_dtype(Dtype::Float32).map_err(e)?.subtract(&eager.as_dtype(Dtype::Float32).map_err(e)?)
                .map_err(e)?.abs().map_err(e)?.max(None).map_err(e)?;
            diff.eval().map_err(e)?;
            assert!(diff.item_exact::<f32>() < 1e-3, "compiled vs eager {backend:?} diff={}", diff.item_exact::<f32>());
        }
        Ok(())
    }
}
