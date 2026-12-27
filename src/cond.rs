//! h3-cond/1 conditioning file (written by python/dump_conditioning.py). See NOTES.md.
use crate::weights::{read_metadata, Weights};
use anyhow::{bail, ensure, Result};
use mlx_rs::Array;
use std::collections::BTreeMap;
use std::path::Path;

pub struct Conditioning {
    pub text_embeds: Array,                         // (1, L, text_dim)
    pub text_token_tags: Array,                     // (L,) int32: 1 text, 0 vision rows
    pub keyframe_latents: BTreeMap<(i32, i32), Array>, // (H, W) -> (K*rows_per_frame, video_patch_dim) f32
    pub meta: BTreeMap<String, String>,
}

impl Conditioning {
    pub fn load(path: &Path, text_dim: Option<i32>) -> Result<Self> {
        let meta = read_metadata(path)?;
        if meta.get("format").map(String::as_str) != Some("h3-cond/1") {
            bail!("{}: not an h3-cond/1 file (format={:?})", path.display(), meta.get("format"));
        }
        let w = Weights::load_files(&[path.to_path_buf()])?;
        let text_embeds = w.get("text_embeds")?;
        let text_token_tags = w.get("text_token_tags")?;
        let s = text_embeds.shape();
        ensure!(s.len() == 3 && s[0] == 1, "text_embeds must be (1, L, D), got {s:?}");
        ensure!(text_token_tags.shape() == [s[1]], "text_token_tags must be ({},)", s[1]);
        if let Some(d) = text_dim { ensure!(s[2] == d, "text_embeds dim {} != DiT text_dim {d}", s[2]); }
        let mut keyframe_latents = BTreeMap::new();
        for (k, v) in &w.map {
            if let Some(hw) = k.strip_prefix("keyframe_latents.") {
                let (h, ww) = hw.split_once('x').ok_or_else(|| anyhow::anyhow!("bad key {k}"))?;
                keyframe_latents.insert((h.parse()?, ww.parse()?), v.clone());
            }
        }
        Ok(Self { text_embeds, text_token_tags, keyframe_latents, meta })
    }
}
