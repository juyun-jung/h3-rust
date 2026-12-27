//! `DiTConfig` mirror of minimax_h3_mlx/config.py (checkpoint `config.json` field names).
use serde::Deserialize;

pub const MODALITY_NUM: i32 = 3;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DiTConfig {
    pub hidden_size: i32,
    pub num_layers: i32,
    pub token_refiner_num_layers: i32,
    pub num_attention_heads: i32,
    pub attention_head_dim: i32,
    pub ffn_hidden_size: i32,
    pub latents_dim: i32,
    pub audio_latents_dim: i32,
    pub patch_size: [i32; 3],
    pub text_dim: i32,
    pub timestep_input_dim: i32,
    pub time_embed_hidden_size: i32,
    pub time_embed_dim: i32,
    pub adaln_out_features: i32,
    pub final_adaln_out_features: i32,
    pub rope_inv_freq_len: i32,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub qk_norm_eps: f64,
    pub final_norm_eps: f64,
    pub adaln_curve_grid: i32,
    pub pdd_steps: i32,
    pub gate_compress: bool,
}

impl Default for DiTConfig {
    fn default() -> Self {
        Self {
            hidden_size: 5376, num_layers: 50, token_refiner_num_layers: 2,
            num_attention_heads: 56, attention_head_dim: 128, ffn_hidden_size: 14336,
            latents_dim: 24, audio_latents_dim: 32, patch_size: [1, 2, 2], text_dim: 5120,
            timestep_input_dim: 256, time_embed_hidden_size: 5376, time_embed_dim: 2688,
            adaln_out_features: 96768, final_adaln_out_features: 10752, rope_inv_freq_len: 16,
            rope_theta: 10000.0, norm_eps: 1e-5, qk_norm_eps: 1e-5, final_norm_eps: 1e-5,
            adaln_curve_grid: 0, pdd_steps: 1, gate_compress: false,
        }
    }
}

impl DiTConfig {
    pub fn from_json(path: &std::path::Path) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
    pub fn inner_dim(&self) -> i32 { self.num_attention_heads * self.attention_head_dim }
    pub fn video_patch_dim(&self) -> i32 { self.latents_dim * self.patch_size.iter().product::<i32>() }
    pub fn rotary_dim(&self) -> i32 { 2 * 3 * self.rope_inv_freq_len }
    pub fn uses_adaln_curve(&self) -> bool { self.adaln_curve_grid > 0 }
}

/// `quant_config.json` recipe (quantize.py QuantConfig). Only affine is used by H3 builds.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct QuantRecipe {
    pub bits: i32,
    pub group_size: i32,
    pub quantize_adaln: bool,
    pub adaln_bits: Option<i32>,
}
impl Default for QuantRecipe {
    fn default() -> Self { Self { bits: 8, group_size: 64, quantize_adaln: false, adaln_bits: Some(8) } }
}
