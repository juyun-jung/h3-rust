//! Per-step previews (scripts/generate.py make_preview_callback + pipeline.py step_callback):
//! after each denoising step the x0 estimate `x_t + (1 - t) * v` is tiny-VAE decoded; the middle
//! frame goes to `<dir>/passN_stepKK.png` and `<dir>/latest.png`, and with --preview-anim a
//! half-res animated WebP of all frames (`passN_stepKK.webp`, 41 ms/frame, loop 0, quality 70,
//! Pillow's WebPAnimEncoder settings). Off unless --preview / any --preview-* / --tiny-vae flag.
use crate::nnx::e;
use crate::tiny_vae::TinyH3Decoder;
use anyhow::{anyhow, bail, Result};
use mlx_rs::Array;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const TAE_FILE: &str = "taeh3.safetensors";

fn home() -> PathBuf { PathBuf::from(std::env::var("HOME").unwrap_or_default()) }

/// resolve_tiny_vae lookup order:
/// 1. explicit path (if non-empty and != "auto")
/// 2. $MINIMAX_H3_TAE
/// 3. ./tiny_vae/taeh3.safetensors, ./taeh3.safetensors
/// 4. <exe_root>/tiny_vae/taeh3.safetensors, <exe_root>/taeh3.safetensors
/// 5. <ckpt_dir>/tiny_vae/taeh3.safetensors, <ckpt_dir>/taeh3.safetensors, or first *.safetensors in <ckpt_dir>/tiny_vae
/// 6. HF cache snapshot of OzzyGT/taeh3 (no download from Rust).
pub fn resolve_tiny_vae(spec: &str, ckpt_dir: &Path) -> Result<PathBuf> {
    if !spec.is_empty() && spec != "auto" {
        let p = if let Some(r) = spec.strip_prefix("~/") { home().join(r) } else { PathBuf::from(spec) };
        return Ok(p);
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("MINIMAX_H3_TAE") {
        if !p.is_empty() {
            let pb = if let Some(r) = p.strip_prefix("~/") { home().join(r) } else { PathBuf::from(p) };
            cands.push(pb);
        }
    }
    cands.push(PathBuf::from("./tiny_vae").join(TAE_FILE));
    cands.push(PathBuf::from(".").join(TAE_FILE));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            cands.push(root.join("tiny_vae").join(TAE_FILE));
            cands.push(root.join(TAE_FILE));
        }
    }
    cands.push(ckpt_dir.join("tiny_vae").join(TAE_FILE));
    cands.push(ckpt_dir.join(TAE_FILE));
    cands.push(ckpt_dir.join("tiny_vae").join("safetensors").join(TAE_FILE));
    for c in cands {
        if c.is_file() { return Ok(c); }
    }
    if let Ok(rd) = std::fs::read_dir(ckpt_dir.join("tiny_vae")) {
        let mut found: Vec<PathBuf> = rd.filter_map(|d| d.ok().map(|d| d.path()))
            .filter(|p| p.is_file() && p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
        found.sort();
        if let Some(f) = found.into_iter().next() { return Ok(f); }
    }
    let hub = std::env::var("HF_HUB_CACHE").map(PathBuf::from)
        .or_else(|_| std::env::var("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .unwrap_or_else(|_| home().join(".cache/huggingface/hub"));
    if let Ok(rd) = std::fs::read_dir(hub.join("models--OzzyGT--taeh3").join("snapshots")) {
        let mut snaps: Vec<PathBuf> = rd.filter_map(|d| d.ok().map(|d| d.path().join(TAE_FILE))).filter(|p| p.is_file()).collect();
        snaps.sort();
        if let Some(f) = snaps.into_iter().next() { return Ok(f); }
    }
    bail!("tiny VAE not found (MINIMAX_H3_TAE, ./tiny_vae/{TAE_FILE}, {}/tiny_vae/*.safetensors, HF cache OzzyGT/taeh3); pass --tiny-vae PATH", ckpt_dir.display())
}

pub struct Preview {
    pub tae: TinyH3Decoder,
    pub tae_half: Option<TinyH3Decoder>,
    pub dir: PathBuf,
    pub every: usize,
    pub pass: Cell<usize>,
    pub total_s: Cell<f64>,
    pub count: Cell<usize>,
}

impl Preview {
    pub fn new(path: &Path, dir: PathBuf, every: i64, anim: bool) -> Result<Self> {
        if anim && !cfg!(h3_webp) { bail!("--preview-anim: this build has no libwebp (build.rs found no webp/mux.h; set H3_WEBP_PREFIX)"); }
        let tae = TinyH3Decoder::load(path, false)?;
        let tae_half = if anim { Some(TinyH3Decoder::load(path, true)?) } else { None };
        std::fs::create_dir_all(&dir).map_err(|x| anyhow!("mkdir {}: {x}", dir.display()))?;
        eprintln!("preview: tiny VAE {} -> {}", path.display(), dir.display());
        Ok(Self { tae, tae_half, dir, every: every.max(1) as usize, pass: Cell::new(0), total_s: Cell::new(0.0), count: Cell::new(0) })
    }

    /// Returns true if this step will actually render a preview (lets callers skip x0/unpatchify work).
    pub fn will_run(&self, step: usize, num_steps: usize) -> bool {
        let done = step + 1;
        done % self.every == 0 || done == num_steps
    }

    /// The step callback: (step, num_steps, (1, C, F, h, w) normalized x0 latent, sigma).
    pub fn callback(&self, step: usize, num_steps: usize, latent: &Array, sigma: f64) -> Result<()> {
        if step == 0 { self.pass.set(self.pass.get() + 1); }
        let done = step + 1;
        if done % self.every != 0 && done != num_steps { return Ok(()); }
        let t0 = Instant::now();
        let name = format!("pass{}_step{:02}", self.pass.get(), done);
        let f = latent.shape()[2] as usize;
        let n = self.tae.num_frames(f);
        let (frames, h, w) = self.tae.decode_frames(latent, Some(&[n / 2]))?;
        let png = encode_png(&frames[0], w as u32, h as u32)?;
        std::fs::write(self.dir.join(format!("{name}.png")), &png)?;
        std::fs::write(self.dir.join("latest.png"), &png)?;
        if let Some(th) = &self.tae_half {
            let (fr, hh, ww) = th.decode_frames(latent, None)?;
            let webp = encode_webp_anim(&fr, ww, hh, 1000 / 24, 70.0)?;
            std::fs::write(self.dir.join(format!("{name}.webp")), &webp)?;
        }
        mlx_rs::memory::clear_cache().map_err(e)?;
        let dt = t0.elapsed().as_secs_f64();
        self.total_s.set(self.total_s.get() + dt);
        self.count.set(self.count.get() + 1);
        println!("  preview {name} (sigma {sigma:.3}) {dt:.1}s -> {}", self.dir.join(format!("{name}.png")).display());
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// PNG (RGB8, filter 0 rows; zlib level 6 when linked, else stored deflate blocks)
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            j += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[&[u8]]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for d in data { for &b in *d { c = CRC32_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8); } }
    c ^ 0xFFFF_FFFF
}

#[cfg(h3_zlib)]
unsafe extern "C" {
    fn compress2(dest: *mut u8, dest_len: *mut std::ffi::c_ulong, src: *const u8, src_len: std::ffi::c_ulong, level: i32) -> i32;
    fn compressBound(src_len: std::ffi::c_ulong) -> std::ffi::c_ulong;
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let n_blocks = raw.len().div_ceil(65535).max(1);
    let mut out = Vec::with_capacity(2 + raw.len() + n_blocks * 5 + 4);
    out.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        let mut chunks = raw.chunks(65535).peekable();
        while let Some(c) = chunks.next() {
            out.push(if chunks.peek().is_none() { 1 } else { 0 });
            let l = c.len() as u16;
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&(!l).to_le_bytes());
            out.extend_from_slice(c);
        }
    }
    // Adler-32 with NMAX=5552 deferred modulo
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in raw.chunks(5552) {
        for &x in chunk { a += x as u32; b += a; }
        a %= 65521;
        b %= 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

fn zlib(raw: &[u8]) -> Result<Vec<u8>> {
    #[cfg(h3_zlib)]
    {
        let mut n = unsafe { compressBound(raw.len() as std::ffi::c_ulong) };
        let mut out = vec![0u8; n as usize];
        let rc = unsafe { compress2(out.as_mut_ptr(), &mut n, raw.as_ptr(), raw.len() as std::ffi::c_ulong, 6) };
        if rc != 0 { bail!("zlib compress2 failed: {rc}"); }
        out.truncate(n as usize);
        return Ok(out);
    }
    #[allow(unreachable_code)]
    { Ok(zlib_stored(raw)) }
}

fn encode_png_inner(rgb: &[u8], w: u32, h: u32, compress: bool) -> Result<Vec<u8>> {
    if w == 0 || h == 0 { bail!("png: dimensions must be non-zero, got {w}x{h}"); }
    let row_bytes = (w as usize).checked_mul(3).ok_or_else(|| anyhow!("png: row size overflow"))?;
    let expected = row_bytes.checked_mul(h as usize).ok_or_else(|| anyhow!("png: image size overflow"))?;
    if rgb.len() != expected { bail!("png: {} bytes for {w}x{h} (expected {expected})", rgb.len()); }
    let raw_cap = row_bytes.checked_add(1).and_then(|r| r.checked_mul(h as usize)).ok_or_else(|| anyhow!("png: buffer size overflow"))?;
    let mut raw = Vec::with_capacity(raw_cap);
    for row in rgb.chunks_exact(row_bytes) { raw.push(0u8); raw.extend_from_slice(row); }
    let idat = if compress { zlib(&raw)? } else { zlib_stored(&raw) };
    let mut out = Vec::with_capacity(8 + 25 + 12 + idat.len() + 12);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut chunk = |ty: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(&[ty, data]).to_be_bytes());
    };
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8..13].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &idat);
    chunk(b"IEND", &[]);
    Ok(out)
}

pub fn encode_png(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    encode_png_inner(rgb, w, h, true)
}

/// Uncompressed RGB8 PNG (stored DEFLATE blocks, zero compression overhead).
pub fn encode_png_uncompressed(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    encode_png_inner(rgb, w, h, false)
}

#[cfg(h3_webp)]
unsafe extern "C" {
    fn h3_webp_anim(rgb: *const u8, n: i32, w: i32, h: i32, duration: i32, quality: f32, out: *mut *mut u8, out_size: *mut usize) -> i32;
    fn h3_webp_free(p: *mut std::ffi::c_void);
}

/// PIL `imgs[0].save(..., save_all=True, append_images=imgs[1:], duration=41, loop=0, quality=70)`
/// (WebPAnimEncoder: kmin 3, kmax 5, method 0, lossy, alpha_quality 100, bgcolor 0).
pub fn encode_webp_anim(frames: &[Vec<u8>], w: i32, h: i32, duration: i32, quality: f32) -> Result<Vec<u8>> {
    #[cfg(h3_webp)]
    {
        if w <= 0 || h <= 0 { bail!("webp: dimensions must be positive, got {w}x{h}"); }
        if frames.is_empty() { bail!("webp: no frames to encode"); }
        if frames.len() > i32::MAX as usize { bail!("webp: too many frames ({})", frames.len()); }
        let frame_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| anyhow!("webp: frame byte size overflow for {w}x{h}"))?;
        let total_bytes = frame_bytes.checked_mul(frames.len()).ok_or_else(|| anyhow!("webp: total byte size overflow"))?;
        let mut flat = Vec::with_capacity(total_bytes);
        for (i, f) in frames.iter().enumerate() {
            if f.len() != frame_bytes {
                bail!("webp: frame {i} has {} bytes, expected {frame_bytes} for {w}x{h} RGB", f.len());
            }
            flat.extend_from_slice(f);
        }
        let mut p: *mut u8 = std::ptr::null_mut();
        let mut n = 0usize;
        let rc = unsafe { h3_webp_anim(flat.as_ptr(), frames.len() as i32, w, h, duration, quality, &mut p, &mut n) };
        if rc != 0 || p.is_null() { bail!("webp anim encode failed ({rc})"); }
        let v = unsafe { std::slice::from_raw_parts(p, n).to_vec() };
        unsafe { h3_webp_free(p as *mut _) };
        return Ok(v);
    }
    #[allow(unreachable_code)]
    { let _ = (frames, w, h, duration, quality); bail!("built without libwebp") }
}
