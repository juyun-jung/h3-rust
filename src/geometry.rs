//! Packed-sequence geometry: exact port of minimax_h3_mlx/packing.py (float64 host grid,
//! NumPy linspace / cumsum / pairwise-sum semantics, cast to float32 at the end).
use anyhow::{bail, Result};

pub const FPS: f64 = 24.0;
pub const AUDIO_LATENTS_PER_SECOND: f64 = 40.0;
pub const AUDIO_CHANNELS: i32 = 2;
pub const KEYFRAME_NOISE_AUG: f64 = 0.999;
pub const TAG_VIDEO: i32 = 0;
pub const TAG_AUDIO: i32 = 2;
const ROPE_FRAME_RESCALE: f64 = 5.0 / 3.0;
const ROPE_FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const ROPE_SPATIAL_SCALE: f64 = 32.0;

/// Python `round()` on a float: round half to even.
pub fn py_round(x: f64) -> i64 { x.round_ties_even() as i64 }

pub fn align_num_frames(mut n: i64) -> Result<i64> {
    if n < 1 { bail!("num_frames must be positive, got {n}"); }
    while n % 17 != 5 { n += 1; }
    Ok(n)
}
pub fn video_latent_num_frames(n: i64) -> Result<i64> {
    if n % 17 != 5 { bail!("num_frames must be 17n+5, got {n}"); }
    Ok((n - 5) / 17 * 5 + 2)
}
pub fn audio_latent_num_frames(n: i64) -> i64 { py_round(n as f64 / FPS * AUDIO_LATENTS_PER_SECOND) }

/// numpy.linspace(start, stop, n, endpoint=False): arange(n) * ((stop-start)/n) + start
fn linspace_noend(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let delta = stop - start;
    let step = delta / n as f64;
    (0..n).map(|i| {
        if step == 0.0 { (i as f64 / n as f64) * delta + start } else { (i as f64) * step + start }
    }).collect()
}

/// numpy pairwise summation (float64, contiguous): blocks of 8 accumulators up to 128.
pub fn np_pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0; for x in a { r += *x; } r
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) { for j in 0..8 { r[j] += a[i + j]; } i += 8; }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { res += a[i]; i += 1; }
        res
    } else {
        let mut n2 = n / 2; n2 -= n2 % 8;
        np_pairwise_sum(&a[..n2]) + np_pairwise_sum(&a[n2..])
    }
}

fn spatial_grid(dim: i32, patch: i32, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    linspace_noend(left, left + ratio, (dim / patch) as usize).into_iter().map(|v| v * ROPE_SPATIAL_SCALE).collect()
}

fn temporal_grid(nf: usize, origin: f64) -> Vec<f64> {
    let spans: Vec<f64> = (0..nf).map(|i| ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % 5]).collect();
    let mut out = vec![origin + 0.0];
    let mut c = 0.0f64;
    for (k, s) in spans.iter().take(nf.saturating_sub(1)).enumerate() {
        c = if k == 0 { *s } else { c + *s };
        out.push(origin + c);
    }
    out
}

fn temporal_span(nf: usize) -> f64 {
    let spans: Vec<f64> = (0..nf).map(|i| (1.0 * ROPE_FRAME_RESCALE) * ROPE_FRAMES_PER_LATENT[i % 5]).collect();
    np_pairwise_sum(&spans)
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub seq_len: usize,
    pub position_ids: Vec<f32>, // (seq, 3)
    pub token_tags: Vec<i32>,
    pub video_indices: Vec<i32>,
    pub audio_indices: Vec<i32>,
    pub text_indices: Vec<i32>,
    pub num_condition_video_rows: usize,
    pub num_condition_audio_rows: usize,
}

pub fn build_packed_sequence(text_tags: &[i32], nf: i32, lh: i32, lw: i32, n_audio: i32, patch: [i32; 3], anchors: &[String]) -> Result<Layout> {
    if nf <= 0 || lh <= 0 || lw <= 0 || n_audio < 0 || patch[0] <= 0 || patch[1] <= 0 || patch[2] <= 0 {
        bail!("invalid packed-sequence dimensions: nf={nf}, lh={lh}, lw={lw}, n_audio={n_audio}, patch={patch:?}");
    }
    let (pt, ph, pw) = (patch[0], patch[1], patch[2]);
    let n_tf = (nf / pt) as usize;
    let rpf = ((lh / ph) * (lw / pw)) as usize;
    if rpf == 0 || n_tf == 0 { bail!("latent grid ({nf},{lh},{lw}) smaller than patch {patch:?}"); }
    let nt = text_tags.len();
    let ncond = anchors.len() * rpf;
    let na_rows = (n_audio * AUDIO_CHANNELS) as usize;
    let nv_rows = n_tf * rpf;
    let s = nt + ncond + na_rows + nv_rows;
    let (cstart, astart) = (nt, nt + ncond);
    let vstart = astart + na_rows;
    let mut pos = vec![0.0f64; s * 3];
    for i in 0..nt { pos[i * 3] = i as f64; }
    let sqrt_area = ((lh * lw) as f64).sqrt();
    let hg = spatial_grid(lh, ph, sqrt_area);
    let wg = spatial_grid(lw, pw, sqrt_area);
    let mut frame = Vec::with_capacity(rpf);
    for h in &hg { for w in &wg { frame.push((*h, *w)); } }
    for (index, a) in anchors.iter().enumerate() {
        let t = match a.as_str() {
            "first" => nt as f64,
            "last" => nt as f64 + temporal_span(nf as usize) - ROPE_FRAME_RESCALE,
            _ => bail!("keyframe anchor must be first/last, got {a}"),
        };
        for j in 0..rpf {
            let r = cstart + index * rpf + j;
            pos[r * 3] = t; pos[r * 3 + 1] = frame[j].0; pos[r * 3 + 2] = frame[j].1;
        }
    }
    for c in 0..AUDIO_CHANNELS as usize {
        for k in 0..n_audio as usize {
            let r = astart + c * n_audio as usize + k;
            pos[r * 3] = nt as f64 + k as f64;
            pos[r * 3 + 2] = if c == 0 { wg[0] } else { *wg.last().unwrap() };
        }
    }
    let tg = temporal_grid(n_tf, nt as f64);
    for f in 0..n_tf {
        for j in 0..rpf {
            let r = vstart + f * rpf + j;
            pos[r * 3] = tg[f]; pos[r * 3 + 1] = frame[j].0; pos[r * 3 + 2] = frame[j].1;
        }
    }
    let video_indices: Vec<i32> = (cstart..astart).chain(vstart..s).map(|x| x as i32).collect();
    let audio_indices: Vec<i32> = (astart..vstart).map(|x| x as i32).collect();
    let text_indices: Vec<i32> = (0..nt).map(|x| x as i32).collect();
    let mut tags = vec![0i32; s];
    tags[..nt].copy_from_slice(text_tags);
    for &i in &audio_indices { tags[i as usize] = TAG_AUDIO; }
    for &i in &video_indices { tags[i as usize] = TAG_VIDEO; }
    Ok(Layout {
        seq_len: s, position_ids: pos.iter().map(|v| *v as f32).collect(), token_tags: tags,
        video_indices, audio_indices, text_indices, num_condition_video_rows: ncond, num_condition_audio_rows: 0,
    })
}

/// pipeline._row_timestep_plan (+ packing.build_row_timesteps): one global sorted f32 table and,
/// per step, every row's index into it.
pub fn row_timestep_plan(l: &Layout, video_t: &[f32], audio_t: &[f32]) -> (Vec<f32>, Vec<Vec<i32>>) {
    row_timestep_plan_ex(l, video_t, audio_t, &[])
}

/// pipeline._row_timestep_plan with extra_values (two-pass: one table / one adaLN cache for both passes).
pub fn row_timestep_plan_ex(l: &Layout, video_t: &[f32], audio_t: &[f32], extra: &[f32]) -> (Vec<f32>, Vec<Vec<i32>>) {
    let has_cond_v = l.num_condition_video_rows > 0;
    let has_cond_a = l.num_condition_audio_rows > 0;
    let has_gen_a = l.audio_indices.len() > l.num_condition_audio_rows;
    let mut table: Vec<f32> = Vec::with_capacity(video_t.len() * 4 + extra.len());
    for (&t, &at) in video_t.iter().zip(audio_t) {
        if l.seq_len > 0 { table.push(t); }
        if has_cond_v { table.push((t as f64).max(KEYFRAME_NOISE_AUG) as f32); }
        if has_gen_a { table.push(at); }
        if has_cond_a { table.push(1.0); }
    }
    table.extend_from_slice(extra);
    table.sort_by(|a, b| a.total_cmp(b));
    table.dedup();
    let idx_of = |v: f32| table.binary_search_by(|x| x.total_cmp(&v)).unwrap() as i32;
    let plan = video_t.iter().zip(audio_t).map(|(&t, &at)| {
        let mut rows = vec![idx_of(t); l.seq_len];
        if has_cond_v {
            let icv = idx_of((t as f64).max(KEYFRAME_NOISE_AUG) as f32);
            for &i in &l.video_indices[..l.num_condition_video_rows] { rows[i as usize] = icv; }
        }
        if has_gen_a {
            let iat = idx_of(at);
            for &i in &l.audio_indices[l.num_condition_audio_rows..] { rows[i as usize] = iat; }
        }
        if has_cond_a {
            let i1 = idx_of(1.0);
            for &i in &l.audio_indices[..l.num_condition_audio_rows] { rows[i as usize] = i1; }
        }
        rows
    }).collect();
    (table, plan)
}

/// pipeline._timestep_values: every row timestep a run can request ({1.0} | {t, at, max(t, 0.999)}).
pub fn timestep_values(video_t: &[f32], audio_t: &[f32]) -> Vec<f32> {
    let mut v = vec![1.0f32];
    for (t, at) in video_t.iter().zip(audio_t) { v.push(*t); v.push(*at); v.push((*t as f64).max(KEYFRAME_NOISE_AUG) as f32); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frames() {
        assert_eq!(align_num_frames(120).unwrap(), 124);
        assert_eq!(video_latent_num_frames(124).unwrap(), 37);
        assert_eq!(audio_latent_num_frames(124), 207);
    }
}
