pub mod ir;
pub mod metrics;
pub mod passes;
pub mod rng;
pub mod wasm3;

use anyhow::Result;

pub use metrics::Metrics;
pub use passes::{Config, Level};
pub use wasm3::WasmVersion;

/// Diversify a WebAssembly 1.0, 2.0, or 3.0 binary (auto-detecting the lowest valid spec version)
/// and return `(output_bytes, metrics)`.
pub fn diversify_bytes(input: &[u8], cfg: &Config, verify: bool) -> Result<(Vec<u8>, Metrics)> {
    diversify_bytes_with_version(input, cfg, WasmVersion::Auto, verify)
}

/// Diversify a WebAssembly binary targeting a specific spec version (`Auto`, `V1`, `V2`, `V3`).
/// - Pure Wasm 1.0 (MVP) modules run the full MVP `ModuleIR` + DAG + XOR-masking pipeline.
/// - Wasm 2.0 / 3.0 modules run the lossless `Reencode`-based Wasm 3.0 pipeline (preserving
///   SIMD, relaxed-SIMD, GC, exceptions, tail-call, memory64, multi-memory, bulk-memory, etc.).
pub fn diversify_bytes_with_version(
    input: &[u8],
    cfg: &Config,
    version: WasmVersion,
    verify: bool,
) -> Result<(Vec<u8>, Metrics)> {
    let resolved = match version {
        WasmVersion::Auto => wasm3::detect_version(input)?,
        explicit => {
            wasm3::validate_version(input, explicit)?;
            explicit
        }
    };

    if resolved == WasmVersion::V1 {
        if let Ok(orig_ir) = ir::parse_mvp(input) {
            let mut out_ir = orig_ir.clone();
            passes::diversify(&mut out_ir, cfg);
            let leb_pad = match cfg.level {
                Level::Safe => None,
                Level::Balanced => Some((cfg.seed, 0.55)),
                Level::Aggressive => Some((cfg.seed, 0.85)),
            };
            let out_bytes = ir::encode_mvp_with_leb(&out_ir, cfg.keep_custom, leb_pad);

            if verify {
                ir::validate_mvp(&out_bytes)?;
                let re_parsed = ir::parse_mvp(&out_bytes)?;
                anyhow::ensure!(
                    re_parsed.imports.len() == orig_ir.imports.len(),
                    "import count changed during diversification"
                );
                anyhow::ensure!(
                    re_parsed.exports.len() == orig_ir.exports.len(),
                    "export count changed during diversification"
                );
            }

            let level_str = match cfg.level {
                Level::Safe => "safe",
                Level::Balanced => "balanced",
                Level::Aggressive => "aggressive",
            };
            let m =
                metrics::compute_metrics(input, &out_bytes, &orig_ir, &out_ir, cfg.seed, level_str);
            return Ok((out_bytes, m));
        }
    }

    wasm3::diversify_wasm3_bytes(input, cfg, resolved, verify)
}
