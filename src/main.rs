use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use ocorp::{diversify_bytes, Config, Level};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLevel {
    Safe,
    Balanced,
    Aggressive,
}

impl From<CliLevel> for Level {
    fn from(v: CliLevel) -> Self {
        match v {
            CliLevel::Safe => Level::Safe,
            CliLevel::Balanced => Level::Balanced,
            CliLevel::Aggressive => Level::Aggressive,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ocorp",
    version,
    about = "Seeded, semantics-preserving, performance-neutral WebAssembly 1.0 (MVP) bytecode diversifier"
)]
struct Cli {
    /// Input .wasm file (strict Wasm 1.0 MVP)
    input: PathBuf,

    /// Output .wasm file
    #[arg(short, long)]
    output: PathBuf,

    /// Deterministic PRNG seed
    #[arg(short, long, default_value_t = 1)]
    seed: u64,

    /// Diversification preset level
    #[arg(short, long, value_enum, default_value_t = CliLevel::Balanced)]
    level: CliLevel,

    /// Guard float add/mul/min/max commutation against NaN payload differences
    #[arg(long)]
    strict_nan: bool,

    /// Preserve custom sections instead of stripping them
    #[arg(long)]
    keep_custom: bool,

    /// Validate emitted binary strictly against Wasm 1.0 (MVP) and check import/export invariants
    #[arg(long, default_value_t = true)]
    verify: bool,

    /// Write diversification metrics JSON to this path (use '-' for stdout)
    #[arg(long)]
    metrics_json: Option<String>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let input_bytes = fs::read(&cli.input)
        .with_context(|| format!("failed to read input {}", cli.input.display()))?;

    let cfg = Config {
        seed: cli.seed,
        level: cli.level.into(),
        strict_nan: cli.strict_nan,
        keep_custom: cli.keep_custom,
    };

    let (out_bytes, metrics) = diversify_bytes(&input_bytes, &cfg, cli.verify)?;

    if let Some(parent) = cli.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&cli.output, &out_bytes)
        .with_context(|| format!("failed to write output {}", cli.output.display()))?;

    if let Some(mpath) = cli.metrics_json {
        let json = serde_json::to_string_pretty(&metrics)?;
        if mpath == "-" {
            println!("{json}");
        } else {
            fs::write(&mpath, json + "\n")?;
        }
    }

    Ok(())
}
