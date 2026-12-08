pub mod ir;
pub mod metrics;
pub mod passes;
pub mod rng;

use anyhow::Result;

pub use metrics::Metrics;
pub use passes::{Config, Level};

/// Diversify a strict Wasm 1.0 (MVP) binary and return `(output_bytes, metrics)`.
pub fn diversify_bytes(input: &[u8], cfg: &Config, verify: bool) -> Result<(Vec<u8>, Metrics)> {
    let orig_ir = ir::parse_mvp(input)?;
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
    let m = metrics::compute_metrics(input, &out_bytes, &orig_ir, &out_ir, cfg.seed, level_str);
    Ok((out_bytes, m))
}
