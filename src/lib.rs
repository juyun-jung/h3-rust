pub mod cond;
pub mod config;
pub mod diag;
pub mod dit;
pub mod pipeline;
pub mod compare;
pub mod geometry;
pub mod pdd;
pub mod schedule;
pub mod weights;
pub mod nnx;
pub mod video_vae;
pub mod audio_vae;
pub mod upscaler;
pub mod media;
pub mod lora;
pub mod sol;
pub mod vsa;
pub mod tiny_vae;
pub mod preview;
pub mod sha256;
pub mod inflate;
pub mod unicode_tables;
pub mod tokenizer;
pub mod png;
pub mod pil_resize;
pub mod vae_encoder;
pub mod vision;
pub mod text_encoder;
pub mod cond_build;

/// Linux box builds only: mlx-rs's random module seeds its default state from the macOS
/// `mach_approximate_time()`. Provide it so the Linux CPU test links (macOS uses the system one).
#[cfg(not(target_os = "macos"))]
#[unsafe(no_mangle)]
pub extern "C" fn mach_approximate_time() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}
