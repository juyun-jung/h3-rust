//! Pillow 11.3 `Image.resize(size, resample)` for 8-bit RGB images, ported from libImaging/Resample.c:
//! precompute_coeffs (double), normalize_coeffs_8bpc (PRECISION_BITS = 22, round half away from 0),
//! two passes (horizontal first, only over the source rows the vertical pass uses), int32
//! accumulation from 1 << 21, clip8. Filters: BICUBIC (a = -0.5, support 2), LANCZOS (support 3).
//! A same-size resize returns a copy (Image.resize shortcut); `crop` = Image.crop inside the image.
use crate::png::RgbImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter { Bicubic, Lanczos }

const PRECISION_BITS: i32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = if x < 0.0 { -x } else { x };
    if x < 1.0 { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if x < 2.0 { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
    0.0
}
fn sinc(x: f64) -> f64 { if x == 0.0 { 1.0 } else { let x = x * std::f64::consts::PI; x.sin() / x } }
fn lanczos(x: f64) -> f64 { if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 } }

impl Filter {
    fn support(self) -> f64 { match self { Filter::Bicubic => 2.0, Filter::Lanczos => 3.0 } }
    fn eval(self, x: f64) -> f64 { match self { Filter::Bicubic => bicubic(x), Filter::Lanczos => lanczos(x) } }
}

/// precompute_coeffs + normalize_coeffs_8bpc -> (ksize, bounds [(xmin, xmax)], int coefficients)
fn coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize, f: Filter) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = (in1 - in0) as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = f.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut kk = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let mut ww = 0.0;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i64; // C (int) cast: truncation toward zero
        if xmin < 0 { xmin = 0; }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 { xmax = in_size as i64; }
        xmax -= xmin;
        let k = &mut kk[xx * ksize..(xx + 1) * ksize];
        for x in 0..xmax.max(0) as usize {
            let w = f.eval((x as f64 + xmin as f64 - center + 0.5) * ss);
            k[x] = w; ww += w;
        }
        for x in 0..xmax.max(0) as usize { if ww != 0.0 { k[x] /= ww; } }
        bounds.push((xmin as usize, xmax.max(0) as usize));
    }
    let one = (1i64 << PRECISION_BITS) as f64;
    let ik = kk.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 }).collect();
    (ksize, bounds, ik)
}

#[inline]
fn clip8(v: i32) -> u8 {
    if v >= (255 << PRECISION_BITS) { 255 } else if v <= 0 { 0 } else { (v >> PRECISION_BITS) as u8 }
}

/// Image.resize((out_w, out_h), filter) on an RGB image (box = full image).
pub fn resize(img: &RgbImage, out_w: usize, out_h: usize, f: Filter) -> RgbImage {
    if img.width == out_w && img.height == out_h { return img.clone(); }
    let (in_w, in_h) = (img.width, img.height);
    if out_w == 0 || out_h == 0 || in_w == 0 || in_h == 0 {
        return RgbImage { width: out_w, height: out_h, data: vec![0u8; out_w * out_h * 3] };
    }
    let need_h = out_w != in_w;
    let need_v = out_h != in_h;
    let v_coeffs = if need_v { Some(coeffs(in_h, 0.0, in_h as f32, out_h, f)) } else { None };
    let (ybox_first, ybox_last) = match &v_coeffs {
        Some((_, bv, _)) => (bv[0].0, bv[out_h - 1].0 + bv[out_h - 1].1),
        None => (0, in_h),
    };
    let h_img: Option<RgbImage> = if need_h {
        let (ksh, bh, kh) = coeffs(in_w, 0.0, in_w as f32, out_w, f);
        let rows = ybox_last - ybox_first;
        let mut out = vec![0u8; out_w * rows * 3];
        let half = 1i32 << (PRECISION_BITS - 1);
        for yy in 0..rows {
            let src = &img.data[(yy + ybox_first) * in_w * 3..(yy + ybox_first + 1) * in_w * 3];
            for xx in 0..out_w {
                let (xmin, xmax) = bh[xx];
                let k = &kh[xx * ksh..xx * ksh + ksh];
                let (mut s0, mut s1, mut s2) = (half, half, half);
                for x in 0..xmax {
                    let p = (x + xmin) * 3;
                    s0 = s0.wrapping_add((src[p] as i32).wrapping_mul(k[x]));
                    s1 = s1.wrapping_add((src[p + 1] as i32).wrapping_mul(k[x]));
                    s2 = s2.wrapping_add((src[p + 2] as i32).wrapping_mul(k[x]));
                }
                let o = (yy * out_w + xx) * 3;
                out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2);
            }
        }
        Some(RgbImage { width: out_w, height: rows, data: out })
    } else {
        None
    };
    if let Some((ksv, mut bv, kv)) = v_coeffs {
        if need_h { for b in bv.iter_mut() { b.0 -= ybox_first; } }
        let cur = h_img.as_ref().unwrap_or(img);
        let w = cur.width;
        let row_bytes = w * 3;
        let mut out = vec![0u8; row_bytes * out_h];
        let half = 1i32 << (PRECISION_BITS - 1);
        let mut acc = vec![0i32; row_bytes];
        for yy in 0..out_h {
            let (ymin, ymax) = bv[yy];
            let k = &kv[yy * ksv..yy * ksv + ksv];
            acc.fill(half);
            for y in 0..ymax {
                let ky = k[y];
                let src_row = &cur.data[(y + ymin) * row_bytes..(y + ymin + 1) * row_bytes];
                for (a, &s) in acc.iter_mut().zip(src_row.iter()) {
                    *a = a.wrapping_add((s as i32).wrapping_mul(ky));
                }
            }
            let dst_row = &mut out[yy * row_bytes..(yy + 1) * row_bytes];
            for (d, &a) in dst_row.iter_mut().zip(acc.iter()) {
                *d = clip8(a);
            }
        }
        return RgbImage { width: w, height: out_h, data: out };
    }
    h_img.unwrap_or_else(|| img.clone())
}

/// Image.crop((left, top, left + w, top + h)) fully inside the image.
pub fn crop(img: &RgbImage, left: usize, top: usize, w: usize, h: usize) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in top..top + h { data.extend_from_slice(&img.data[(y * img.width + left) * 3..(y * img.width + left + w) * 3]); }
    RgbImage { width: w, height: h, data }
}
