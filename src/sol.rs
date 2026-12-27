//! Sol-Attn (minimax_h3_mlx/sol_attn.py v4.5, H3_VSA_V3_6..V3_9) for h3-gen.
//!
//! Opt-in only (`--sol-tau1` / `--sol-tau2`); with neither flag nothing here runs and the dense
//! SDPA path is untouched. Same pieces as the repo:
//!  * VSA cube geometry (vsa.build_geometry): prefix rows tiled in 64-row tiles, video rows in
//!    4x4x4 cubes (padding sorted last inside a cube), `gather` / `inv` / `block_len`.
//!  * on-device route (build_route_mx): prefix key tiles always exact, prefix query tiles fully
//!    dense, video tiles = centroid score > mean + tau*std threshold, OR the 6-connected cube
//!    neighbourhood.
//!  * the repo's two Metal kernels, compiled from the SAME source strings through
//!    `mlx::fast::metal_kernel` (mlx-rs `fast::MetalKernel` -> mlx-c `mlx_fast_metal_kernel`):
//!    `h3_sol_block_sums` (per-tile f32 sums) and `h3_sol_attention` (steel attention port; routed
//!    tiles exact, skipped tiles as centroid keys with a log2(len) bias in the same online
//!    softmax). The header inlines MLX's installed steel/attn/attn.h exactly like `_inline`.
//!  * dense fallback: tau=-inf steps, dense_blocks, seq < min_tokens, masks, failed kernel
//!    self-check (same atol as the repo) or a failed launch -> SDPA.
use anyhow::{anyhow, bail, Result};
#[cfg(feature = "metal")]
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::ops::{self, indexing::take_axis};
use mlx_rs::{Array, Dtype};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
#[cfg(feature = "metal")]
use std::rc::Rc;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

pub const BLOCK: usize = 64;
pub const MIN_TOKENS: usize = 12288;
pub const DEFAULT_SOL_SHIFT: f64 = 12.0;
pub const DEFAULT_DENSE_BLOCKS: &str = "0,1";
const VSA_CUBE: (usize, usize, usize) = (4, 4, 4);
const MAX_NEIGH_TILES: usize = 4096;
const AUTO_TAU_U_EPS: f64 = 1e-6;
const NEG_INF: f64 = f64::NEG_INFINITY;
/// AUTO_TAU_BANDS: first match on the unshifted sigma u, descending.
const AUTO_TAU_BANDS: [(f64, f64); 4] = [(0.80, NEG_INF), (0.50, 0.75), (0.20, 1.00), (0.00, NEG_INF)];

// ------------------------------------------------------------------------------------------------
// config / tau parsing (parse_sol_taus, parse_sol_tau_spec, SOL_TAU_PRESETS, parse_dense_blocks)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TauMode { List, Auto }

#[derive(Debug, Clone)]
pub struct SolConfig {
    pub mode: TauMode,
    pub taus: Vec<f64>,
    pub shift: f64,
    pub dense_blocks: BTreeSet<usize>,
    pub min_tokens: usize,
}

pub fn parse_sol_taus(text: &str, src: &str) -> Result<Vec<f64>> {
    let raw = text.trim();
    if raw.is_empty() || raw.to_lowercase() == "off" {
        bail!("{src} is empty or 'off'; pass a tau such as 1.0, auto, or dense,0.75,1.0,dense");
    }
    let parts: Vec<&str> = raw.split(',').map(|p| p.trim()).collect();
    if parts.iter().any(|p| p.is_empty()) { bail!("{src} has an empty slot; use a comma list like 1.0,1.25,1.5"); }
    let mut out = vec![];
    for p in parts {
        let pl = p.to_lowercase();
        if ["-inf", "-infinity", "dense"].contains(&pl.as_str()) { out.push(NEG_INF); continue; }
        let v: f64 = p.parse().map_err(|_| anyhow!("{src} has a non-numeric tau {p:?}"))?;
        if !v.is_finite() { bail!("{src} rejects non-finite tau {p:?} (only -inf is allowed)"); }
        out.push(v);
    }
    Ok(out)
}

fn preset(name: &str) -> Option<Vec<f64>> {
    let n = NEG_INF;
    Some(match name {
        "conservative" => vec![n, n, n, 0.50, 0.75, 0.75, 0.75, n],
        "balanced" => vec![n, n, 0.75, 0.75, 0.75, 1.00, 1.00, n],
        "aggressive" => vec![n, 0.75, 1.00, 1.00, 1.25, 1.25, 1.50, n],
        _ => return None,
    })
}

/// vsa.parse_dense_blocks: every `\d+\s*-\s*\d+` or `\d+` in the text.
pub fn parse_dense_blocks(text: &str) -> BTreeSet<usize> {
    let b = text.as_bytes();
    let mut out = BTreeSet::new();
    let mut i = 0;
    let num = |i: &mut usize| -> Option<usize> {
        let s = *i;
        while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
        if *i > s { text[s..*i].parse().ok() } else { None }
    };
    while i < b.len() {
        if !b[i].is_ascii_digit() { i += 1; continue; }
        let a = num(&mut i).unwrap_or(0);
        let mut j = i;
        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
        if j < b.len() && b[j] == b'-' {
            let mut k = j + 1;
            while k < b.len() && b[k].is_ascii_whitespace() { k += 1; }
            if k < b.len() && b[k].is_ascii_digit() {
                let mut kk = k;
                let c = num(&mut kk).unwrap_or(0);
                for x in a.min(c)..=a.max(c) { out.insert(x); }
                i = kk;
                continue;
            }
        }
        out.insert(a);
    }
    out
}

impl SolConfig {
    /// generate.py `_sol_cfg`: SolConfig(enabled, mode, taus, dense_blocks=--vsa-dense-blocks,
    /// min_tokens=--vsa-min-tokens).
    pub fn from_cli(value: &str, src: &str, dense_blocks: &str, min_tokens: usize) -> Result<Self> {
        let low = value.trim().to_lowercase();
        let (mode, taus) = if low == "auto" { (TauMode::Auto, vec![]) }
            else if let Some(p) = preset(&low) { (TauMode::List, p) }
            else { (TauMode::List, parse_sol_taus(value, src)?) };
        Ok(Self { mode, taus, shift: DEFAULT_SOL_SHIFT, dense_blocks: parse_dense_blocks(dense_blocks), min_tokens })
    }
    pub fn tau_for_step(&self, step: usize) -> f64 {
        if self.mode == TauMode::Auto || self.taus.is_empty() { return 1.0; }
        self.taus[step.min(self.taus.len() - 1)]
    }
    pub fn tau_for_sigma(&self, sigma: f64, step: usize) -> f64 {
        if self.mode == TauMode::Auto { auto_tau_for_sigma(sigma, self.shift) } else { self.tau_for_step(step) }
    }
    pub fn describe(&self) -> String {
        match self.mode {
            TauMode::Auto => format!("auto(shift={})", fmt_g(self.shift)),
            TauMode::List => self.taus.iter().map(|&t| format_tau(t)).collect::<Vec<_>>().join(","),
        }
    }
    pub fn describe_short(&self) -> String {
        if self.mode == TauMode::Auto { "auto".into() } else { self.describe() }
    }
}

pub fn unshifted_sigma(sigma: f64, shift: f64) -> f64 {
    if sigma <= 0.0 { return 0.0; }
    if sigma >= 1.0 { return 1.0; }
    let denom = shift - (shift - 1.0) * sigma;
    if denom <= 0.0 { return 1.0; }
    (sigma / denom).clamp(0.0, 1.0)
}

pub fn auto_tau_for_sigma(sigma: f64, shift: f64) -> f64 {
    let u = unshifted_sigma(sigma, shift);
    for (lo, tau) in AUTO_TAU_BANDS { if u >= lo - AUTO_TAU_U_EPS { return tau; } }
    AUTO_TAU_BANDS[3].1
}

/// Python `f"{x:g}"` for the values a tau / shift takes.
pub fn fmt_g(x: f64) -> String {
    if x.is_infinite() { return if x < 0.0 { "-inf".into() } else { "inf".into() }; }
    if x == 0.0 { return "0".into(); }
    let exp = x.abs().log10().floor() as i32;
    if (-4..6).contains(&exp) {
        let prec = (5 - exp).max(0) as usize;
        let s = format!("{x:.prec$}");
        let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
        s
    } else {
        let s = format!("{x:.5e}");
        let (m, ex) = s.split_once('e').unwrap();
        let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
        let exn: i32 = ex.parse().unwrap_or(0);
        format!("{m}e{}{:02}", if exn < 0 { '-' } else { '+' }, exn.abs())
    }
}
pub fn format_tau(t: f64) -> String { if t == NEG_INF || t <= -1e30 { "-inf".into() } else { fmt_g(t) } }

// ------------------------------------------------------------------------------------------------
// geometry (vsa.build_geometry / geometry_from_layout)

#[derive(Debug, Clone)]
pub struct Geometry {
    pub seq_len: usize,
    pub src: Vec<i64>,
    pub inv: Vec<i32>,
    pub block_len: Vec<i32>,
    pub n_prefix_tiles: usize,
    pub n_video_tiles: usize,
    /// token grid (t, h, w), not the cube grid
    pub video_grid: (usize, usize, usize),
    pub prefix_len: usize,
}
impl Geometry {
    pub fn n_tiles(&self) -> usize { self.block_len.len() }
    pub fn gather_index(&self) -> Vec<i32> { self.src.iter().map(|&s| if s < 0 { 0 } else { s as i32 }).collect() }
}

pub fn build_geometry(seq_len: usize, prefix_len: usize, grid: (usize, usize, usize)) -> Result<Geometry> {
    let (t, h, w) = grid;
    let n_video = t * h * w;
    if prefix_len + n_video != seq_len { bail!("VSA geometry: prefix_len={prefix_len} + video={n_video} != seq_len={seq_len}"); }
    let te = BLOCK;
    let mut tiles: Vec<Vec<i64>> = vec![];
    let mut n_prefix = 0;
    if prefix_len > 0 {
        let m = (prefix_len + te - 1) / te;
        for r in 0..m {
            tiles.push((0..te).map(|c| { let i = r * te + c; if i < prefix_len { i as i64 } else { -1 } }).collect());
        }
        n_prefix = m;
    }
    let (ct, ch, cw) = VSA_CUBE;
    let (pt, ph, pw) = ((t + ct - 1) / ct * ct, (h + ch - 1) / ch * ch, (w + cw - 1) / cw * cw);
    let at = |a: usize, b: usize, c: usize| -> i64 {
        if a < t && b < h && c < w { (prefix_len + (a * h + b) * w + c) as i64 } else { -1 }
    };
    let mut nvt = 0;
    for ca in 0..pt / ct { for cb in 0..ph / ch { for cc in 0..pw / cw {
        let mut cube = Vec::with_capacity(te);
        for a in 0..ct { for b in 0..ch { for c in 0..cw { cube.push(at(ca * ct + a, cb * ch + b, cc * cw + c)); } } }
        // np.argsort((cubes < 0), kind="stable"): live entries first, order kept
        let mut sorted: Vec<i64> = cube.iter().copied().filter(|&x| x >= 0).collect();
        sorted.extend(cube.iter().copied().filter(|&x| x < 0));
        tiles.push(sorted);
        nvt += 1;
    } } }
    let src: Vec<i64> = tiles.iter().flatten().copied().collect();
    let mut inv = vec![0i32; seq_len];
    for (pos, &s) in src.iter().enumerate() { if s >= 0 { inv[s as usize] = pos as i32; } }
    let block_len = tiles.iter().map(|tl| tl.iter().filter(|&&x| x >= 0).count() as i32).collect();
    Ok(Geometry { seq_len, src, inv, block_len, n_prefix_tiles: n_prefix, n_video_tiles: nvt, video_grid: grid, prefix_len })
}

pub fn geometry_from_layout(seq_len: usize, num_latent_frames: usize, latent_h: usize, latent_w: usize, patch: (usize, usize, usize)) -> Result<Geometry> {
    let grid = (num_latent_frames / patch.0, latent_h / patch.1, latent_w / patch.2);
    let n_video = grid.0 * grid.1 * grid.2;
    if n_video > seq_len { bail!("VSA geometry: {n_video} video rows > seq_len {seq_len}"); }
    build_geometry(seq_len, seq_len - n_video, grid)
}

/// sol_attn.video_neighbor_mask: self + 6-connected neighbours on the cube grid, [nv, nv].
pub fn video_neighbor_mask(grid: (usize, usize, usize), nv: usize) -> Result<Vec<u8>> {
    let (mut t, mut h, mut w) = grid;
    let mut n = t * h * w;
    if n != nv || n > MAX_NEIGH_TILES {
        let (ct, ch, cw) = VSA_CUBE;
        t = (t + ct - 1) / ct; h = (h + ch - 1) / ch; w = (w + cw - 1) / cw;
        n = t * h * w;
    }
    if n != nv { bail!("cube grid {:?} has {n} tiles, expected n_video_tiles={nv}", (t, h, w)); }
    if n > MAX_NEIGH_TILES { bail!("neighbor mask would be {n}x{n}; pass the cube grid"); }
    let co = |i: usize| -> (i64, i64, i64) { ((i / (h * w)) as i64, ((i / w) % h) as i64, (i % w) as i64) };
    let mut m = vec![0u8; n * n];
    for i in 0..n { let a = co(i); for j in 0..n { let b = co(j);
        if (a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs() <= 1 { m[i * n + j] = 1; } } }
    Ok(m)
}

// ------------------------------------------------------------------------------------------------
// runtime (SolRuntime: per-step tau, density log)

pub struct SolRuntime {
    pub config: RefCell<SolConfig>,
    pub geo: Geometry,
    gather: Array, inv: Array, bl: Array,
    neigh: RefCell<Option<Array>>,
    pub step_index: Cell<usize>,
    pub tau: Cell<f64>,
    pub sigma: Cell<Option<f64>>,
    pub n_steps: Cell<usize>,
    density: RefCell<Vec<Array>>,
    pub sol_calls: Cell<usize>,
    pub dense_calls: Cell<usize>,
}

impl SolRuntime {
    pub fn new(config: SolConfig, geo: Geometry) -> Self {
        let g = geo.gather_index();
        let rt = Self {
            gather: Array::from_slice(&g, &[g.len() as i32]),
            inv: Array::from_slice(&geo.inv, &[geo.inv.len() as i32]),
            bl: Array::from_slice(&geo.block_len, &[geo.block_len.len() as i32]),
            config: RefCell::new(config), geo,
            neigh: RefCell::new(None),
            step_index: Cell::new(0), tau: Cell::new(1.0), sigma: Cell::new(None), n_steps: Cell::new(0),
            density: RefCell::new(vec![]), sol_calls: Cell::new(0), dense_calls: Cell::new(0),
        };
        rt.prepare_step(0, None, None, None);
        rt
    }
    pub fn prepare_step(&self, step: usize, sigma: Option<f64>, shift: Option<f64>, n_steps: Option<usize>) {
        self.step_index.set(step);
        if let Some(n) = n_steps { self.n_steps.set(n); }
        if let Some(s) = shift { self.config.borrow_mut().shift = s; }
        self.sigma.set(sigma);
        let c = self.config.borrow();
        self.tau.set(match sigma { Some(s) => c.tau_for_sigma(s, step), None => c.tau_for_step(step) });
        self.density.borrow_mut().clear();
    }
    /// should_use_sol + `isfinite(tau)` (dit.Attention).
    pub fn use_for(&self, block_index: usize, seq_len: usize) -> bool {
        let c = self.config.borrow();
        seq_len >= c.min_tokens && !c.dense_blocks.contains(&block_index) && self.tau.get().is_finite()
    }
    fn step_density(&self) -> Result<Option<f64>> {
        let t = self.tau.get();
        if t == NEG_INF || t <= -1e30 { return Ok(Some(1.0)); }
        let d = self.density.borrow();
        if d.is_empty() { return Ok(None); }
        let st = ops::stack(&d[..], 0).map_err(e)?.mean(None).map_err(e)?;
        st.eval().map_err(e)?;
        Ok(Some(st.item_exact::<f32>() as f64))
    }
    /// flush_step_log (H3_SOL_LOG unset / not 0|off|false|no = on), to stderr like the repo.
    pub fn flush_step_log(&self) -> Result<()> {
        if sol_log_enabled() {
            let dens = self.step_density()?;
            let shift = self.config.borrow().shift;
            let sig = self.sigma.get();
            let n = self.n_steps.get();
            eprintln!("Sol-Attn: step {}/{} sigma={} u={} tau={} density={}", self.step_index.get() + 1,
                if n == 0 { "?".to_string() } else { n.to_string() },
                sig.map(|s| format!("{s:.4}")).unwrap_or_else(|| "n/a".into()),
                sig.map(|s| format!("{:.3}", unshifted_sigma(s, shift))).unwrap_or_else(|| "n/a".into()),
                format_tau(self.tau.get()), dens.map(|d| format!("{d:.3}")).unwrap_or_else(|| "n/a".into()));
        }
        self.density.borrow_mut().clear();
        Ok(())
    }
    fn neigh(&self) -> Result<Array> {
        if let Some(a) = self.neigh.borrow().as_ref() { return Ok(a.clone()); }
        let nv = self.geo.n_video_tiles;
        let m = video_neighbor_mask(self.geo.video_grid, nv)?;
        let a = Array::from_slice(&m, &[nv as i32, nv as i32]).as_dtype(Dtype::Bool).map_err(e)?;
        *self.neigh.borrow_mut() = Some(a.clone());
        Ok(a)
    }

    /// The per-pass Sol inputs with this step's tau (eager: tau as a constant, like the repo).
    pub fn args(&self) -> Result<SolArgs> {
        Ok(SolArgs { gather: self.gather.clone(), inv: self.inv.clone(), bl: self.bl.clone(), neigh: self.neigh()?,
            tau: Array::from_f32(self.tau.get() as f32), tau_host: Some(self.tau.get()) })
    }
    pub fn note_density(&self, d: Array) {
        if sol_log_enabled() { self.density.borrow_mut().push(d); }
    }
    pub fn last_density(&self) -> Option<Array> { self.density.borrow().last().cloned() }

    /// dit.Attention Sol branch. q/k/v: [1, H, S, D] after RoPE. Returns [1, H, S, D], or None
    /// when the kernels are unavailable or the launch failed (caller runs dense SDPA).
    pub fn attention(&self, q: &Array, k: &Array, v: &Array, scale: f64) -> Result<Option<Array>> {
        let dt = q.dtype();
        if !kernel_available(dt) { self.dense_calls.set(self.dense_calls.get() + 1); return Ok(None); }
        match self.args().and_then(|a| a.attention(q, k, v, scale)) {
            Ok((out, dens)) => {
                self.sol_calls.set(self.sol_calls.get() + 1);
                self.note_density(dens);
                Ok(Some(out))
            }
            Err(err) => {
                warn_once("run", &format!("Sol-Attn kernel run failed ({err:#}); staying on dense attention"));
                set_available(dt, false);
                self.dense_calls.set(self.dense_calls.get() + 1);
                Ok(None)
            }
        }
    }

    /// build_route_mx with this runtime's geometry (h3_sol_check).
    pub fn build_route(&self, qc: &Array, kc: &Array, scale: f64, tau: f64) -> Result<Array> {
        let mut a = self.args()?;
        a.tau = Array::from_f32(tau as f32); a.tau_host = Some(tau);
        a.build_route(qc, kc, scale)
    }
}

/// Everything the Sol attention needs besides q/k/v. All arrays, so the same code runs eagerly and
/// inside an mlx compiled block (where they are function INPUTS: one trace per canvas, any tau).
/// n_tiles = bl.len, n_video_tiles = neigh.rows, n_prefix = n_tiles - n_video (shape-derived).
pub struct SolArgs {
    pub gather: Array, pub inv: Array, pub bl: Array, pub neigh: Array,
    /// 0-d f32 tau (finite; tau=-inf steps never reach the kernel)
    pub tau: Array,
    /// host tau when known (eager): keeps the repo's tau=-inf early return in build_route
    pub tau_host: Option<f64>,
}

impl SolArgs {
    /// Returns ([1, H, S, D], video route density as a lazy 0-d f32).
    pub fn attention(&self, q: &Array, k: &Array, v: &Array, scale: f64) -> Result<(Array, Array)> {
        let to_shd = |a: &Array| a.squeeze_axes(&[0]).and_then(|x| x.transpose_axes(&[1, 0, 2])).map_err(e);
        let (qs, ks, vs) = (to_shd(q)?, to_shd(k)?, to_shd(v)?);
        let (out, dens) = self.pack_route_run(&qs, &ks, &vs, scale)?;
        Ok((out.transpose_axes(&[1, 0, 2]).map_err(e)?.expand_dims(0).map_err(e)?, dens))
    }

    /// sol_pack_and_route_mx + sol_run_kernel_mx on packed [S, H, D].
    fn pack_route_run(&self, q: &Array, k: &Array, v: &Array, scale: f64) -> Result<(Array, Array)> {
        let (h, d) = (q.shape()[1], q.shape()[2]);
        let dt = q.dtype();
        let nb = self.bl.shape()[0];
        let n = nb * BLOCK as i32;
        // Padding slots map to index 0 (never read by sum_body/tile.metal past blen, nor gathered by inv),
        // avoiding 3 full [S+1, H, D] concatenate copies per attention layer.
        let tile = |a: &Array| -> Result<Array> {
            take_axis(a, &self.gather, 0).map_err(e)?.reshape(&[n, h, d]).map_err(e)?
                .transpose_axes(&[1, 0, 2]).map_err(e)?.expand_dims(0).map_err(e)
        };
        let (q4, k4, v4) = (tile(q)?, tile(k)?, tile(v)?);
        let ip = Array::from_slice(&[h, n, nb], &[3]);
        let sums = run_sum(&q4, &k4, &v4, &self.bl, &ip, vec![1, h, nb, d])?;
        let lengths = ops::maximum(self.bl.as_dtype(Dtype::Float32).map_err(e)?, Array::from_f32(1.0)).map_err(e)?;
        let lcol = lengths.expand_dims(1).map_err(e)?;
        let qc = sums[0].divide(&lcol).map_err(e)?;
        let kc = sums[1].divide(&lcol).map_err(e)?;
        let vmean = sums[2].divide(&lcol).map_err(e)?.as_dtype(v.dtype()).map_err(e)?;
        let log2_len = lengths.log2().map_err(e)?;
        let route = self.build_route(&qc, &kc, scale)?;
        let np = nb - self.neigh.shape()[0];
        let dens = {
            use mlx_rs::ops::indexing::IndexOp;
            route.index((.., .., np.., np..)).as_dtype(Dtype::Float32).map_err(e)?.mean(None).map_err(e)?
        };
        let sc = Array::from_slice(&[scale as f32], &[1]);
        let kcc = kc.as_dtype(k4.dtype()).map_err(e)?;
        let out4 = run_attn(&[&q4, &k4, &v4, &kcc, &vmean, &log2_len, &route, &self.bl, &ip, &sc], vec![1, n, h, d], dt, 1)?;
        Ok((take_axis(&out4.squeeze_axes(&[0]).map_err(e)?, &self.inv, 0).map_err(e)?, dens))
    }

    /// build_route_mx: (1, H, nb, nb) uint8.
    pub fn build_route(&self, qc: &Array, kc: &Array, scale: f64) -> Result<Array> {
        use mlx_rs::ops::indexing::IndexOp;
        let sh = qc.shape();
        let (b, hh, nb) = (sh[0], sh[1], sh[2]);
        let nv = self.neigh.shape()[0];
        let np = nb - nv;
        if let Some(tau) = self.tau_host { if tau == NEG_INF || tau <= -1e30 { return ops::ones_dtype(&[b, hh, nb, nb], Dtype::Uint8).map_err(e); } }
        if nv <= 0 { return ops::ones_dtype(&[b, hh, nb, nb], Dtype::Uint8).map_err(e); }
        let l2 = scale * std::f64::consts::E.log2();
        let f = |x: f64| Array::from_f32(x as f32);
        let qcv = qc.index((.., .., np.., ..));
        let kcv = kc.index((.., .., np.., ..));
        let k_mean = kcv.mean_axis(-2, false).map_err(e)?;
        let km = k_mean.expand_dims(-2).map_err(e)?;
        let k_var = ops::power(kcv.subtract(&km).map_err(e)?, f(2.0)).map_err(e)?.mean_axis(-2, false).map_err(e)?;
        let raw_mean = qcv.multiply(&km).map_err(e)?.sum_axis(-1, false).map_err(e)?;
        let raw_var = qcv.multiply(&qcv).map_err(e)?.multiply(k_var.expand_dims(-2).map_err(e)?).map_err(e)?.sum_axis(-1, false).map_err(e)?;
        let inner = ops::maximum(&raw_var, f(0.0)).map_err(e)?.multiply(f(l2)).map_err(e)?.multiply(f(l2)).map_err(e)?.add(f(1e-6)).map_err(e)?;
        let thr = raw_mean.multiply(f(l2)).map_err(e)?.add(self.tau.multiply(inner.sqrt().map_err(e)?).map_err(e)?).map_err(e)?;
        let scores = qcv.matmul(kcv.swap_axes(-1, -2).map_err(e)?).map_err(e)?.multiply(f(l2)).map_err(e)?;
        let neigh_bool = if self.neigh.dtype() == Dtype::Bool { self.neigh.clone() } else { self.neigh.as_dtype(Dtype::Bool).map_err(e)? };
        let routed_v = scores.gt(thr.expand_dims(-1).map_err(e)?).map_err(e)?
            .logical_or(&neigh_bool).map_err(e)?.as_dtype(Dtype::Uint8).map_err(e)?;
        let top = ops::ones_dtype(&[b, hh, np, nb], Dtype::Uint8).map_err(e)?;
        let left = ops::ones_dtype(&[b, hh, nv, np], Dtype::Uint8).map_err(e)?;
        let bottom = ops::concatenate(&[left, routed_v], -1).map_err(e)?;
        ops::concatenate(&[top, bottom], -2).map_err(e)
    }
}

pub fn sol_log_enabled() -> bool {
    match std::env::var("H3_SOL_LOG") {
        Ok(v) if !v.trim().is_empty() => !["0", "off", "false", "no"].contains(&v.trim().to_lowercase().as_str()),
        _ => true,
    }
}

/// Inside a compiled block the self-check cannot run (it evaluates); require that it already
/// passed eagerly for this dtype.
pub fn kernel_verified(dt: Dtype) -> bool { AVAILABLE.with(|a| a.borrow().get(&format!("{dt:?}")).copied() == Some(true)) }

// ------------------------------------------------------------------------------------------------
// kernels (sol_attn._kernels / kernel_available)

#[cfg(feature = "metal")]
struct Kernels { attn: MetalKernel, sum: MetalKernel }

#[cfg(feature = "metal")]
thread_local! {
    static KERNELS: RefCell<Option<std::result::Result<Rc<Kernels>, String>>> = const { RefCell::new(None) };
}
thread_local! {
    static AVAILABLE: RefCell<HashMap<String, bool>> = RefCell::new(HashMap::new());
    static WARNED: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
}

fn warn_once(key: &str, msg: &str) {
    WARNED.with(|w| { if w.borrow_mut().insert(key.to_string()) { eprintln!("warning: {msg}"); } });
}
fn set_available(dt: Dtype, ok: bool) { AVAILABLE.with(|a| { a.borrow_mut().insert(format!("{dt:?}"), ok); }); }

/// MLX include root holding mlx/backend/metal/kernels/steel/attn/attn.h: $H3_MLX_INCLUDE, else
/// the wheel this binary was linked against ($MLX_SYS_PREBUILT/include at build time).
pub fn include_dir() -> Result<PathBuf> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Ok(p) = std::env::var("H3_MLX_INCLUDE") { cands.push(PathBuf::from(p)); }
    if let Ok(p) = std::env::var("MLX_SYS_PREBUILT") { cands.push(PathBuf::from(p).join("include")); }
    if let Some(p) = option_env!("MLX_SYS_PREBUILT") { cands.push(PathBuf::from(p).join("include")); }
    for c in &cands { if c.join("mlx/backend/metal/kernels/steel/attn/attn.h").exists() { return Ok(c.clone()); } }
    bail!("mlx include/mlx/backend/metal/kernels/steel/attn/attn.h not found (tried {cands:?}; set H3_MLX_INCLUDE)")
}

/// sol_attn._inline: recursively inline `#include "..."` (each file once), drop `#pragma once`.
fn inline(inc: &Path, path: &Path, seen: &mut BTreeSet<PathBuf>) -> Result<String> {
    let text = std::fs::read_to_string(path).map_err(|x| anyhow!("{}: {x}", path.display()))?;
    let mut out: Vec<String> = vec![];
    for line in text.lines() {
        // re.match(r'\s*#include\s+"(.+)"', line): name = between the first quote and the last one
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("#include") {
            if rest.starts_with(|c: char| c.is_whitespace()) {
                if let Some(body) = rest.trim_start().strip_prefix('"') {
                    if let Some(j) = body.rfind('"') {
                        if j >= 1 {
                            let p = inc.join(&body[..j]);
                            if !seen.contains(&p) { seen.insert(p.clone()); out.push(inline(inc, &p, seen)?); }
                            continue;
                        }
                    }
                }
            }
        }
        if line.trim() == "#pragma once" { continue; }
        out.push(line.to_string());
    }
    Ok(out.join("\n"))
}

pub fn header_source() -> Result<String> {
    if std::env::var("H3_MLX_INCLUDE").is_ok() {
        let inc = include_dir()?;
        let mut seen = BTreeSet::new();
        return Ok(inline(&inc, &inc.join("mlx/backend/metal/kernels/steel/attn/attn.h"), &mut seen)?
            + "\nusing namespace mlx::steel;\n" + include_str!("sol_kernels/ops.metal") + include_str!("sol_kernels/tile.metal"));
    }
    #[cfg(h3_sol_baked_header)]
    {
        return Ok(format!("{}\nusing namespace mlx::steel;\n{}{}",
            include_str!(concat!(env!("OUT_DIR"), "/sol_steel_header.metal")),
            include_str!("sol_kernels/ops.metal"),
            include_str!("sol_kernels/tile.metal")));
    }
    #[cfg(not(h3_sol_baked_header))]
    {
        let inc = include_dir()?;
        let mut seen = BTreeSet::new();
        Ok(inline(&inc, &inc.join("mlx/backend/metal/kernels/steel/attn/attn.h"), &mut seen)?
            + "\nusing namespace mlx::steel;\n" + include_str!("sol_kernels/ops.metal") + include_str!("sol_kernels/tile.metal"))
    }
}

/// h3_sol_block_sums: per-tile f32 sums of q / k / v, grid (B*H*nb*D), threadgroup 256.
#[cfg(feature = "metal")]
pub(crate) fn run_sum(q: &Array, k: &Array, v: &Array, bl: &Array, ip: &Array, shape: Vec<i32>) -> Result<Vec<Array>> {
    let kern = kernels()?;
    let d = shape[3];
    let o = || MetalKernelOutput { shape: shape.clone(), dtype: Dtype::Float32 };
    let grid = shape.iter().product::<i32>();
    // SAFETY: the repo kernel writes one f32 per grid thread into each output and only reads
    // tile rows t < min(block_len, 64) of the packed inputs.
    unsafe { kern.sum.apply(&[q, k, v, bl, ip], &[o(), o(), o()], (grid, 1, 1), (256, 1, 1),
        MetalKernelApplyOptions { template_args: vec![("BD".into(), TemplateArg::Int(d))], ..Default::default() }) }.map_err(e)
}

pub(crate) fn sum_kernel_available() -> bool {
    #[cfg(feature = "metal")]
    { kernels().is_ok() }
    #[cfg(not(feature = "metal"))]
    { false }
}
/// h3_sol_attention: T, BQ=32, BK=16, BD, WM=4; grid (ceil(n/32)*32, H*4, B), threadgroup (32, 4, 1).
#[cfg(feature = "metal")]
fn run_attn(inputs: &[&Array], out_shape: Vec<i32>, dt: Dtype, b: i32) -> Result<Array> {
    let kern = kernels()?;
    let (n, h, d) = (out_shape[1], out_shape[2], out_shape[3]);
    let (bq, bk, wm) = (32, 16, 4);
    // SAFETY: same launch geometry as sol_attn.sol_run_kernel_mx; every output row is written.
    let out = unsafe { kern.attn.apply(inputs, &[MetalKernelOutput { shape: out_shape.clone(), dtype: dt }],
        ((n + bq - 1) / bq * 32, h * wm, b), (32, wm, 1),
        MetalKernelApplyOptions { template_args: vec![("T".into(), TemplateArg::Dtype(dt)), ("BQ".into(), TemplateArg::Int(bq)),
            ("BK".into(), TemplateArg::Int(bk)), ("BD".into(), TemplateArg::Int(d)), ("WM".into(), TemplateArg::Int(wm))], ..Default::default() }) }.map_err(e)?;
    out.into_iter().next().ok_or_else(|| anyhow!("sol kernel returned nothing"))
}
#[cfg(not(feature = "metal"))]
pub(crate) fn run_sum(_: &Array, _: &Array, _: &Array, _: &Array, _: &Array, _: Vec<i32>) -> Result<Vec<Array>> { bail!("Sol-Attn Metal kernels need the `metal` feature") }
#[cfg(not(feature = "metal"))]
fn run_attn(_: &[&Array], _: Vec<i32>, _: Dtype, _: i32) -> Result<Array> { bail!("Sol-Attn Metal kernels need the `metal` feature") }

#[cfg(feature = "metal")]
fn kernels() -> Result<Rc<Kernels>> {
    KERNELS.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            let build = || -> Result<Kernels> {
                let header = header_source()?;
                if let Ok(p) = std::env::var("H3_SOL_DUMP_HEADER") { let _ = std::fs::write(p, &header); }
                let attn = MetalKernel::new("h3_sol_attention", &["q", "k", "v", "kc", "vc", "cb", "route", "bl", "ip", "sc"], &["out"],
                    include_str!("sol_kernels/attn_body.metal"), MetalKernelOptions { header, ensure_row_contiguous: false, atomic_outputs: false }).map_err(e)?;
                let sum = MetalKernel::new("h3_sol_block_sums", &["q", "k", "v", "bl", "ip"], &["qs", "ks", "vs"],
                    include_str!("sol_kernels/sum_body.metal"), MetalKernelOptions { header: String::new(), ensure_row_contiguous: false, atomic_outputs: false }).map_err(e)?;
                Ok(Kernels { attn, sum })
            };
            *k = Some(build().map(Rc::new).map_err(|x| format!("{x:#}")));
        }
        k.as_ref().unwrap().clone().map_err(|s| anyhow!(s))
    })
}

/// sparse_self_attention_mx (contiguous tokens, tau=-inf route) for the self-check.
fn self_check_attention(q: &Array, k: &Array, v: &Array, scale: f32) -> Result<Array> {
    let sh = q.shape();
    let (b, h, n, d) = (sh[0], sh[1], sh[2], sh[3]);
    let nb = (n + BLOCK as i32 - 1) / BLOCK as i32;
    let bl: Vec<i32> = (0..nb).map(|i| (BLOCK as i32).min(n - i * BLOCK as i32)).collect();
    let bl = Array::from_slice(&bl, &[nb]);
    let ip = Array::from_slice(&[h, n, nb], &[3]);
    let sums = run_sum(q, k, v, &bl, &ip, vec![b, h, nb, d])?;
    let lengths = ops::maximum(bl.as_dtype(Dtype::Float32).map_err(e)?, Array::from_f32(1.0)).map_err(e)?;
    let lcol = lengths.expand_dims(1).map_err(e)?;
    let kc = sums[1].divide(&lcol).map_err(e)?;
    let vmean = sums[2].divide(&lcol).map_err(e)?.as_dtype(v.dtype()).map_err(e)?;
    let log2_len = lengths.log2().map_err(e)?;
    let route = ops::ones_dtype(&[b, h, nb, nb], Dtype::Uint8).map_err(e)?;
    let sc = Array::from_slice(&[scale], &[1]);
    let kcc = kc.as_dtype(k.dtype()).map_err(e)?;
    let dt = q.dtype();
    run_attn(&[q, k, v, &kcc, &vmean, &log2_len, &route, &bl, &ip, &sc], vec![b, n, h, d], dt, b)
}

/// kernel_available: build the kernels and compare tau=-inf against SDPA (repo atol per dtype).
pub fn kernel_available(dt: Dtype) -> bool {
    if let Some(v) = AVAILABLE.with(|a| a.borrow().get(&format!("{dt:?}")).copied()) { return v; }
    let atol = match dt { Dtype::Float16 => 2e-3, Dtype::Bfloat16 => 1.6e-2, Dtype::Float32 => 1e-4, _ => 2e-3 };
    let probe = 8 * BLOCK as i32 + 3;
    let run = || -> Result<bool> {
        let mk = |i: u64| -> Result<Array> {
            let key = mlx_rs::random::key(i).map_err(e)?;
            mlx_rs::random::normal::<f32>(&[1, probe, 2, 128][..], None, None, &key).map_err(e)?
                .as_dtype(dt).map_err(e)?.transpose_axes(&[0, 2, 1, 3]).map_err(e)
        };
        let (q, k, v) = (mk(0)?, mk(1)?, mk(2)?);
        let scale = (128f64).powf(-0.5) as f32;
        let out = self_check_attention(&q, &k, &v, scale)?;
        let r = mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None).map_err(e)?.transpose_axes(&[0, 2, 1, 3]).map_err(e)?;
        let ok = out.as_dtype(Dtype::Float32).map_err(e)?.all_close(r.as_dtype(Dtype::Float32).map_err(e)?, None, atol, None).map_err(e)?;
        Ok(ok)
    };
    let ok = match run() {
        Ok(true) => true,
        Ok(false) => { warn_once(&format!("{dt:?}"), &format!("Sol-Attn kernel check failed for {dt:?}; staying on dense attention")); false }
        Err(x) => { warn_once(&format!("{dt:?}"), &format!("Sol-Attn kernel unavailable for {dt:?} ({x:#}); staying on dense attention")); false }
    };
    set_available(dt, ok);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn taus_and_blocks() {
        assert_eq!(parse_sol_taus("dense,0.75, 1", "x").unwrap(), vec![NEG_INF, 0.75, 1.0]);
        assert!(parse_sol_taus("inf", "x").is_err());
        assert_eq!(parse_dense_blocks("0,1,47-49").into_iter().collect::<Vec<_>>(), vec![0, 1, 47, 48, 49]);
        assert_eq!(fmt_g(1.0), "1"); assert_eq!(fmt_g(0.75), "0.75"); assert_eq!(fmt_g(12.0), "12");
        assert_eq!(auto_tau_for_sigma(1.0, 12.0), NEG_INF);
    }
}
