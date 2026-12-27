// Optional native bits for h3-gen previews (no extra crates):
//  - zlib for PNG compression (macOS SDK libz; else stored deflate)
//  - libwebp(+mux) for --preview-anim via src/webp_shim.c (Homebrew webp; H3_WEBP_PREFIX overrides)
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_mlx_include(out_dir: &Path) -> Option<PathBuf> {
    let rel = Path::new("mlx/backend/metal/kernels/steel/attn/attn.h");
    for env_var in ["H3_MLX_INCLUDE"] {
        if let Ok(p) = std::env::var(env_var) {
            let pb = PathBuf::from(p);
            if pb.join(rel).exists() { return Some(pb); }
        }
    }
    if let Ok(p) = std::env::var("MLX_SYS_PREBUILT") {
        let pb = PathBuf::from(p).join("include");
        if pb.join(rel).exists() { return Some(pb); }
    }
    // Source-build mode (mlx-sys FetchContent): walk up from OUT_DIR to target/<profile>/build
    // and check both `build/mlx-sys-*/out/build/_deps/mlx-src` and `build/mlx-sys/*/out/build/_deps/mlx-src`.
    if let Some(build_dir) = out_dir.ancestors().find(|a| a.file_name().and_then(|n| n.to_str()) == Some("build")) {
        if let Ok(rd) = std::fs::read_dir(build_dir) {
            let mut cands: Vec<PathBuf> = vec![];
            for ent in rd.flatten() {
                let p = ent.path();
                let name = ent.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("mlx-sys") {
                    for sub_rel in ["out/build/_deps/mlx-src", "out/build/include"] {
                        let direct = p.join(sub_rel);
                        if direct.join(rel).exists() { cands.push(direct); }
                        if let Ok(sub) = std::fs::read_dir(&p) {
                            for se in sub.flatten() {
                                let nested = se.path().join(sub_rel);
                                if nested.join(rel).exists() { cands.push(nested); }
                            }
                        }
                    }
                }
            }
            cands.sort();
            if let Some(found) = cands.into_iter().next() { return Some(found); }
        }
    }
    None
}

fn inline_header(inc: &Path, path: &Path, seen: &mut BTreeSet<PathBuf>) -> std::io::Result<String> {
    let text = std::fs::read_to_string(path)?;
    let mut out = String::new();
    for line in text.lines() {
        let s = line.trim();
        if s == "#pragma once" { continue; }
        if let Some(rest) = s.strip_prefix("#include \"") {
            if let Some(end) = rest.find('"') {
                let target = &rest[..end];
                let p = if inc.join(target).exists() { inc.join(target) } else { path.parent().unwrap().join(target) };
                if let Ok(canon) = p.canonicalize() {
                    if seen.insert(canon.clone()) {
                        out.push_str(&inline_header(inc, &canon, seen)?);
                        out.push('\n');
                    }
                    continue;
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(h3_webp)");
    println!("cargo::rustc-check-cfg=cfg(h3_zlib)");
    println!("cargo::rustc-check-cfg=cfg(h3_sol_baked_header)");
    println!("cargo:rerun-if-changed=src/webp_shim.c");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=H3_WEBP_PREFIX");
    println!("cargo:rerun-if-env-changed=H3_MLX_INCLUDE");
    println!("cargo:rerun-if-env-changed=MLX_SYS_PREBUILT");
    println!("cargo:rerun-if-env-changed=CC");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    if let Some(inc) = find_mlx_include(&out) {
        let mut seen = BTreeSet::new();
        if let Ok(src) = inline_header(&inc, &inc.join("mlx/backend/metal/kernels/steel/attn/attn.h"), &mut seen) {
            if std::fs::write(out.join("sol_steel_header.metal"), src).is_ok() {
                println!("cargo:rustc-cfg=h3_sol_baked_header");
            }
        }
    }
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "macos" {
        println!("cargo:rustc-link-lib=z");
        println!("cargo:rustc-cfg=h3_zlib");
    }
    let prefix = PathBuf::from(std::env::var("H3_WEBP_PREFIX").unwrap_or_else(|_| "/opt/homebrew/opt/webp".into()));
    if !prefix.join("include/webp/mux.h").exists() { return; }
    let obj = out.join("webp_shim.o");
    let lib = out.join("libh3webp.a");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let ok = Command::new(&cc).args(["-O2", "-fPIC", "-c", "src/webp_shim.c", "-o"]).arg(&obj)
        .arg(format!("-I{}", prefix.join("include").display())).status().map(|s| s.success()).unwrap_or(false)
        && Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().map(|s| s.success()).unwrap_or(false);
    if !ok { println!("cargo:warning=webp shim build failed; --preview-anim disabled"); return; }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=h3webp");
    println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=webpmux");
    println!("cargo:rustc-link-lib=dylib=webp");
    println!("cargo:rustc-link-lib=dylib=sharpyuv");
    println!("cargo:rustc-cfg=h3_webp");
}
