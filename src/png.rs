//! PNG keyframe loader = `ImageOps.exif_transpose(Image.open(p).convert("RGB"))` (Pillow 11.3) for PNG only.
//! JPEG / HEIC are out of scope.
//!  * decode: all color types / bit depths, Adam7, 5 filters (pure Rust + src/inflate.rs)
//!  * Pillow open modes: gray 1-bit "1"; 2/4-bit "L" (L;2 x85, L;4 x17); 8-bit "L"; 16-bit gray "I;16"
//!    (convert to RGB clips to 255); RGB/RGBA/LA 16-bit take the high byte; palette "P" (missing
//!    entries = Pillow's default grey ramp); tRNS / gAMA / iCCP / sRGB are ignored (Pillow does not apply them)
//!  * convert("RGB"): L/I;16 replicated, LA/RGBA alpha dropped (no compositing), P via palette
//!  * EXIF orientation (Image.getexif): eXIf chunk (before or after IDAT), else the
//!    "Raw profile type exif" text chunk (hex after line 3), and if no Orientation tag, the XMP
//!    `tiff:Orientation(="|>)([0-9])` in "XML:com.adobe.xmp"; then exif_transpose's 8 transposes.
use crate::inflate::inflate_zlib;
use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct RgbImage { pub width: usize, pub height: usize, pub data: Vec<u8> }
impl RgbImage {
    pub fn px(&self, x: usize, y: usize) -> [u8; 3] { let i = (y * self.width + x) * 3; [self.data[i], self.data[i + 1], self.data[i + 2]] }
}

fn paeth(a: i32, b: i32, c: i32) -> u8 {
    let p = a + b - c; let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    (if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }) as u8
}

/// Unfilter one (sub)image of w x h with `bpp` bytes per complete pixel (>=1) and `stride` bytes per row.
fn unfilter(raw: &[u8], h: usize, stride: usize, bpp: usize) -> Result<Vec<u8>> {
    let row_in = stride.checked_add(1).ok_or_else(|| anyhow::anyhow!("png: stride overflow"))?;
    let need = h.checked_mul(row_in).ok_or_else(|| anyhow::anyhow!("png: image size overflow"))?;
    if raw.len() < need { bail!("png: image data too short"); }
    let out_len = h.checked_mul(stride).ok_or_else(|| anyhow::anyhow!("png: output size overflow"))?;
    let mut out = vec![0u8; out_len];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let a = if x >= bpp { out[y * stride + x - bpp] as i32 } else { 0 };
            let b = if y > 0 { out[(y - 1) * stride + x] as i32 } else { 0 };
            let c = if y > 0 && x >= bpp { out[(y - 1) * stride + x - bpp] as i32 } else { 0 };
            let v = src[x] as i32;
            out[y * stride + x] = match f {
                0 => v as u8,
                1 => (v + a) as u8,
                2 => (v + b) as u8,
                3 => (v + ((a + b) >> 1)) as u8,
                4 => (v as u8).wrapping_add(paeth(a, b, c)),
                _ => bail!("png: bad filter type {f}"),
            };
        }
    }
    Ok(out)
}

/// Sample `k` of a row (bit depths 1/2/4/8/16; 16-bit returns the full 16-bit value).
fn sample(row: &[u8], k: usize, depth: u8) -> u16 {
    match depth {
        8 => row[k] as u16,
        16 => (row[2 * k] as u16) << 8 | row[2 * k + 1] as u16,
        d => { let per = 8 / d as usize; let byte = row[k / per]; let shift = 8 - d as usize * (k % per + 1); ((byte >> shift) & ((1u8 << d) - 1)) as u16 }
    }
}

fn parse_exif_orientation(mut d: &[u8]) -> Option<u16> {
    if d.starts_with(b"Exif\x00\x00") { d = &d[6..]; }
    if d.len() < 8 { return None; }
    let le = match &d[..2] { b"II" => true, b"MM" => false, _ => return None };
    let u16_ = |o: usize| -> Option<u16> { let b = d.get(o..o + 2)?; Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) }) };
    let u32_ = |o: usize| -> Option<u32> { let b = d.get(o..o + 4)?; Some(if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }) };
    let ifd = u32_(4)? as usize;
    let n = u16_(ifd)? as usize;
    for i in 0..n {
        let e = ifd + 2 + 12 * i;
        if u16_(e)? == 0x0112 {
            let typ = u16_(e + 2)?;
            return match typ { 3 => u16_(e + 8), 4 => u32_(e + 8).map(|v| v as u16), _ => None };
        }
    }
    None
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let h: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    h.chunks(2).filter(|c| c.len() == 2).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap_or("00"), 16).unwrap_or(0)).collect()
}

fn xmp_orientation(x: &str) -> Option<u16> {
    let mut rest = x;
    while let Some(p) = rest.find("tiff:Orientation") {
        let t = &rest[p + "tiff:Orientation".len()..];
        let digit = if let Some(r) = t.strip_prefix("=\"") { r.chars().next() } else if let Some(r) = t.strip_prefix('>') { r.chars().next() } else { None };
        if let Some(c) = digit { if c.is_ascii_digit() { return Some(c as u16 - '0' as u16); } }
        rest = &rest[p + 1..];
    }
    None
}

/// exif_transpose: orientation -> transposed copy.
fn transpose(img: RgbImage, orientation: u16) -> RgbImage {
    let (w, h) = (img.width, img.height);
    let (ow, oh) = match orientation {
        2..=4 => (w, h),
        5..=8 => (h, w),
        _ => return img,
    };
    let mut data = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),                 // FLIP_LEFT_RIGHT
                3 => (w - 1 - x, h - 1 - y),         // ROTATE_180
                4 => (x, h - 1 - y),                 // FLIP_TOP_BOTTOM
                5 => (y, x),                         // TRANSPOSE
                6 => (y, h - 1 - x),                 // ROTATE_270
                7 => (w - 1 - y, h - 1 - x),         // TRANSVERSE
                _ => (w - 1 - y, x),                 // ROTATE_90 (8)
            };
            let si = (sy * w + sx) * 3;
            let di = (y * ow + x) * 3;
            data[di..di + 3].copy_from_slice(&img.data[si..si + 3]);
        }
    }
    RgbImage { width: ow, height: oh, data }
}

pub struct Loaded { pub image: RgbImage, pub orientation: u16, pub mode: &'static str }

pub fn load_png_rgb(path: &Path) -> Result<Loaded> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    decode_png_rgb(&bytes).with_context(|| format!("{}", path.display()))
}

pub fn decode_png_rgb(b: &[u8]) -> Result<Loaded> {
    if !b.starts_with(b"\x89PNG\r\n\x1a\n") {
        bail!("not a PNG file (the Rust condition encoder reads PNG keyframes only; JPEG/HEIC: use python/dump_conditioning.py)");
    }
    let mut p = 8;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut idat = vec![];
    let mut plte: Vec<u8> = vec![];
    let mut exif: Option<Vec<u8>> = None;
    let mut raw_exif: Option<String> = None;
    let mut xmp: Option<String> = None;
    while p + 8 <= b.len() {
        let len = u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
        let typ = &b[p + 4..p + 8];
        let data_end = p.checked_add(8).and_then(|x| x.checked_add(len)).ok_or_else(|| anyhow::anyhow!("png: chunk length overflow"))?;
        let next_p = data_end.checked_add(4).ok_or_else(|| anyhow::anyhow!("png: chunk offset overflow"))?;
        if next_p > b.len() { bail!("png: truncated chunk"); }
        let data = &b[p + 8..data_end];
        match typ {
            b"IHDR" => {
                if data.len() < 13 { bail!("png: truncated IHDR ({} bytes)", data.len()); }
                w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                depth = data[8]; ctype = data[9];
                if data[10] != 0 || data[11] != 0 { bail!("png: unsupported compression/filter method ({}/{})", data[10], data[11]); }
                interlace = data[12];
                if interlace > 1 { bail!("png: invalid interlace method {interlace}"); }
            }
            b"PLTE" => plte = data.to_vec(),
            b"IDAT" => idat.extend_from_slice(data),
            b"eXIf" => { let d = if data.starts_with(b"Exif\x00\x00") { &data[6..] } else { data }; exif = Some(d.to_vec()); }
            b"tEXt" | b"zTXt" | b"iTXt" => {
                let Some(z) = data.iter().position(|&x| x == 0) else { p = next_p; continue };
                let key = String::from_utf8_lossy(&data[..z]).to_string();
                if key == "Raw profile type exif" || key == "XML:com.adobe.xmp" {
                    let val: Option<Vec<u8>> = match typ {
                        b"tEXt" => Some(data[z + 1..].to_vec()),
                        b"zTXt" => data.get(z + 2..).and_then(|c| inflate_zlib(c).ok()),
                        _ => {
                            // iTXt: key\0 cflag cmethod lang\0 tkey\0 text
                            let r = &data[z + 1..];
                            if r.len() < 2 { None } else {
                                let cflag = r[0];
                                let r2 = &r[2..];
                                let l1 = r2.iter().position(|&x| x == 0);
                                l1.and_then(|a| { let r3 = &r2[a + 1..]; r3.iter().position(|&x| x == 0).map(|bb| r3[bb + 1..].to_vec()) })
                                    .and_then(|t| if cflag == 1 { inflate_zlib(&t).ok() } else { Some(t) })
                            }
                        }
                    };
                    if let Some(v) = val {
                        let s = String::from_utf8_lossy(&v).to_string();
                        if key == "XML:com.adobe.xmp" { xmp = Some(s) } else { raw_exif = Some(s) }
                    }
                }
            }
            b"IEND" => break,
            _ => {}
        }
        p = next_p;
    }
    if w == 0 || h == 0 { bail!("png: missing IHDR"); }
    let valid_depth = match ctype {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => bail!("png: bad color type {ctype}"),
    };
    if !valid_depth { bail!("png: invalid bit depth {depth} for color type {ctype}"); }
    let channels: usize = match ctype { 0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4, _ => unreachable!() };
    let pixels = w.checked_mul(h).ok_or_else(|| anyhow::anyhow!("png: image dimensions overflow"))?;
    let rgb_len = pixels.checked_mul(3).ok_or_else(|| anyhow::anyhow!("png: RGB buffer overflow"))?;
    let raw = inflate_zlib(&idat)?;
    let bits_pp = channels * depth as usize;
    let bpp = bits_pp.div_ceil(8).max(1);
    let data = if interlace == 0 && depth == 8 {
        // Fast path for non-interlaced 8-bit PNGs: avoid intermediate u16 sample buffer.
        let stride = w.checked_mul(channels).ok_or_else(|| anyhow::anyhow!("png: stride overflow"))?;
        let un = unfilter(&raw, h, stride, bpp)?;
        if ctype == 2 {
            un
        } else {
            let mut out = vec![0u8; rgb_len];
            for i in 0..pixels {
                let s = &un[i * channels..(i + 1) * channels];
                let rgb: [u8; 3] = match ctype {
                    0 | 4 => [s[0], s[0], s[0]],
                    6 => [s[0], s[1], s[2]],
                    _ => {
                        let k = s[0] as usize;
                        if 3 * k + 2 < plte.len() { [plte[3 * k], plte[3 * k + 1], plte[3 * k + 2]] } else { [s[0], s[0], s[0]] }
                    }
                };
                out[i * 3..i * 3 + 3].copy_from_slice(&rgb);
            }
            out
        }
    } else {
        // General path: sub-byte, 16-bit, or Adam7 interlaced.
        let sample_len = pixels.checked_mul(channels).ok_or_else(|| anyhow::anyhow!("png: sample buffer overflow"))?;
        let mut samples = vec![0u16; sample_len];
        let passes: Vec<(usize, usize, usize, usize)> = if interlace == 1 {
            vec![(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
        } else { vec![(0, 0, 1, 1)] };
        let mut off = 0usize;
        for (x0, y0, dx, dy) in passes {
            if x0 >= w || y0 >= h { continue; }
            let pw = (w - x0).div_ceil(dx); let ph = (h - y0).div_ceil(dy);
            let stride = (pw.checked_mul(bits_pp).ok_or_else(|| anyhow::anyhow!("png: stride overflow"))?).div_ceil(8);
            let n = ph.checked_mul(stride + 1).ok_or_else(|| anyhow::anyhow!("png: pass size overflow"))?;
            let un = unfilter(&raw[off.min(raw.len())..], ph, stride, bpp)?;
            off = off.saturating_add(n);
            for py in 0..ph {
                let row = &un[py * stride..(py + 1) * stride];
                for px in 0..pw {
                    let (x, y) = (x0 + px * dx, y0 + py * dy);
                    for c in 0..channels { samples[(y * w + x) * channels + c] = sample(row, px * channels + c, depth); }
                }
            }
        }
        let hi = |v: u16| -> u8 { if depth == 16 { (v >> 8) as u8 } else { v as u8 } };
        let mut out = vec![0u8; rgb_len];
        for i in 0..pixels {
            let s = &samples[i * channels..(i + 1) * channels];
            let rgb: [u8; 3] = match ctype {
                0 => {
                    let v = match depth { 1 => if s[0] != 0 { 255 } else { 0 }, 2 => (s[0] * 85) as u8, 4 => (s[0] * 17) as u8, 8 => s[0] as u8, _ => s[0].min(255) as u8 };
                    [v, v, v]
                }
                4 => { let v = hi(s[0]); [v, v, v] }
                2 | 6 => [hi(s[0]), hi(s[1]), hi(s[2])],
                _ => {
                    let k = s[0] as usize;
                    if 3 * k + 2 < plte.len() { [plte[3 * k], plte[3 * k + 1], plte[3 * k + 2]] } else { let v = k.min(255) as u8; [v, v, v] }
                }
            };
            out[i * 3..i * 3 + 3].copy_from_slice(&rgb);
        }
        out
    };
    let mode: &'static str = match (ctype, depth) { (0, 1) => "1", (0, 16) => "I;16", (0, _) => "L", (2, _) => "RGB", (3, _) => "P", (4, _) => "LA", _ => "RGBA" };
    let mut orientation = exif.as_deref().and_then(parse_exif_orientation);
    if exif.is_none() {
        if let Some(r) = &raw_exif {
            let body: String = r.split('\n').skip(3).collect::<Vec<_>>().join("");
            orientation = parse_exif_orientation(&hex_bytes(&body));
        }
    }
    if orientation.is_none() { if let Some(x) = &xmp { orientation = xmp_orientation(x); } }
    let o = orientation.unwrap_or(1);
    let image = transpose(RgbImage { width: w, height: h, data }, o);
    Ok(Loaded { image, orientation: o, mode })
}
