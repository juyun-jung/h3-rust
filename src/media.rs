//! Output helpers shared by h3-decode and h3-gen --decode: media.save_wav / media.save_mp4 equivalents.
use anyhow::{anyhow, bail, Result};
use mlx_rs::{Array, Dtype};
use std::path::Path;

fn e<E: std::fmt::Debug>(x: E) -> anyhow::Error { anyhow!("mlx: {x:?}") }

/// media.save_wav: clip [-1,1], interleave, (x*32767).astype('<i2') (truncation toward zero).
/// `wave` is channel-major (C, S).
pub fn save_wav(path: &Path, wave: &[f32], channels: usize, sr: u32) -> Result<()> {
    if channels == 0 { bail!("save_wav: channels must be > 0"); }
    if wave.len() % channels != 0 {
        bail!("save_wav: sample count {} is not divisible by channels {channels}", wave.len());
    }
    let n = wave.len() / channels;
    let data_len = u32::try_from(wave.len() * 2).map_err(|_| anyhow!("save_wav: PCM buffer exceeds WAV 4 GiB limit"))?;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF"); out.extend_from_slice(&(36 + data_len).to_le_bytes()); out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); out.extend_from_slice(&1u16.to_le_bytes()); out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes()); out.extend_from_slice(&(sr * 2 * channels as u32).to_le_bytes());
    out.extend_from_slice(&((2 * channels) as u16).to_le_bytes()); out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data"); out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n { for c in 0..channels {
        let v = wave[c * n + i].clamp(-1.0, 1.0) * 32767.0f32;
        out.extend_from_slice(&(v as i16).to_le_bytes());
    } }
    std::fs::write(path, out)?;
    Ok(())
}

/// Write `wave` (C, S) as a wav next to the mp4 path (same stem, .wav). Returns its path.
pub fn write_wav_for(mp4: &Path, wave: &Array, sr: u32) -> Result<std::path::PathBuf> {
    let wav = mp4.with_extension("wav");
    let ws = wave.shape().to_vec();
    if ws.is_empty() || ws[0] <= 0 { bail!("write_wav_for: invalid wave shape {ws:?}"); }
    let wc = wave.as_dtype(Dtype::Float32).map_err(e)?.contiguous().map_err(e)?;
    wc.eval().map_err(e)?;
    save_wav(&wav, wc.as_slice::<f32>(), ws[0] as usize, sr)?;
    Ok(wav)
}

/// Pipe (F, H, W, 3) u8 frames to ffmpeg (libx264 crf 18 yuv420p; aac 192k from the wav beside it).
pub fn write_mp4(mp4: &Path, frames: &Array, wave: Option<&Array>, fps: i64, sr: u32) -> Result<()> {
    let s = frames.shape().to_vec();
    if s.len() != 4 || s[3] != 3 { bail!("write_mp4: expected (F, H, W, 3) frames, got {s:?}"); }
    let fc = frames.as_dtype(Dtype::Uint8).map_err(e)?.contiguous().map_err(e)?;
    fc.eval().map_err(e)?;
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", s[2], s[1]), "-r", &fps.to_string(), "-i", "pipe:0"]);
    if let Some(w) = wave {
        let wav = write_wav_for(mp4, w, sr)?;
        cmd.arg("-i").arg(&wav).args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    }
    cmd.args(["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]).arg(mp4);
    cmd.stdin(std::process::Stdio::piped());
    let mut child = cmd.spawn().map_err(|x| anyhow!("ffmpeg: {x}"))?;
    let write_res = {
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(fc.as_slice::<u8>())
    };
    let st = child.wait()?;
    if !st.success() { bail!("ffmpeg failed: {st}"); }
    write_res?;
    Ok(())
}

/// Write (F, H, W, 3) u8 frames as uncompressed PNGs (`frame_00000.png`...) and optional `audio.wav` into `dir`.
pub fn write_png_dir_and_wav(dir: &Path, frames: &Array, wave: Option<&Array>, sr: u32) -> Result<usize> {
    let s = frames.shape().to_vec();
    if s.len() != 4 || s[3] != 3 { bail!("write_png_dir_and_wav: expected (F, H, W, 3) frames, got {s:?}"); }
    let (nf, h, w) = (s[0] as usize, s[1] as u32, s[2] as u32);
    std::fs::create_dir_all(dir)?;
    let fc = frames.as_dtype(Dtype::Uint8).map_err(e)?.contiguous().map_err(e)?;
    let wc_opt = match wave {
        Some(wv) => {
            let ws = wv.shape().to_vec();
            if ws.is_empty() || ws[0] <= 0 { bail!("write_png_dir_and_wav: invalid wave shape {ws:?}"); }
            Some((ws[0] as usize, wv.as_dtype(Dtype::Float32).map_err(e)?.contiguous().map_err(e)?))
        }
        None => None,
    };
    match &wc_opt {
        Some((_, wc)) => mlx_rs::transforms::eval([&fc, wc]).map_err(e)?,
        None => fc.eval().map_err(e)?,
    }
    let bytes = fc.as_slice::<u8>();
    let wav_slice = wc_opt.as_ref().map(|(ch, wc)| (*ch, wc.as_slice::<f32>()));
    let frame_bytes = (w as usize) * (h as usize) * 3;
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(nf.max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(workers + 1);
        if let Some((ch, wbuf)) = wav_slice {
            handles.push(scope.spawn(move || save_wav(&dir.join("audio.wav"), wbuf, ch, sr)));
        }
        let next_ref = &next_idx;
        for _ in 0..workers {
            handles.push(scope.spawn(move || -> Result<()> {
                loop {
                    let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= nf { break; }
                    let slice = &bytes[i * frame_bytes..(i + 1) * frame_bytes];
                    let png = crate::preview::encode_png_uncompressed(slice, w, h)?;
                    std::fs::write(dir.join(format!("frame_{i:05}.png")), &png)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow!("PNG/WAV writer thread panicked"))??;
        }
        Ok(())
    })?;
    Ok(nf)
}
