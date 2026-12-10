use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use oscorp::{diversify_bytes_with_version, Config, Level, Metrics, WasmVersion};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliWasmVersion {
    Auto,
    #[value(name = "1", alias = "1.0", alias = "mvp")]
    V1,
    #[value(name = "2", alias = "2.0")]
    V2,
    #[value(name = "3", alias = "3.0")]
    V3,
}

impl From<CliWasmVersion> for WasmVersion {
    fn from(v: CliWasmVersion) -> Self {
        match v {
            CliWasmVersion::Auto => WasmVersion::Auto,
            CliWasmVersion::V1 => WasmVersion::V1,
            CliWasmVersion::V2 => WasmVersion::V2,
            CliWasmVersion::V3 => WasmVersion::V3,
        }
    }
}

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
    name = "oscorp",
    version,
    about = "Seeded, semantics-preserving, performance-neutral WebAssembly 1.0 (MVP) bytecode diversifier"
)]
struct Cli {
    /// Input .wasm file (strict Wasm 1.0 MVP). Omit when using --batch-manifest.
    input: Option<PathBuf>,

    /// Output .wasm file (single-file mode)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Batch mode: diversify an entire wasm.fyi / scorp manifest.json directory
    #[arg(long)]
    batch_manifest: Option<PathBuf>,

    /// Batch mode: output directory for diversified .wasm files, manifest.json, and catalog.json
    #[arg(long)]
    out_dir: Option<PathBuf>,

    /// Deterministic PRNG seed
    #[arg(short, long, default_value_t = 1)]
    seed: u64,

    /// Diversification preset level
    #[arg(short, long, value_enum, default_value_t = CliLevel::Balanced)]
    level: CliLevel,

    /// Maximum WebAssembly spec version to accept & validate (auto detects 1.0 -> 2.0 -> 3.0)
    #[arg(long, value_enum, default_value_t = CliWasmVersion::Auto)]
    wasm_version: CliWasmVersion,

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

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn derive_workload_seed(master_seed: u64, workload_id: &str) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&master_seed.to_le_bytes());
    h.update(b"oscorp/batch/");
    h.update(workload_id.as_bytes());
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[0..8].try_into().unwrap())
}

fn run_batch(manifest_path: &Path, out_dir: &Path, cli: &Cli) -> Result<()> {
    let src_root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let mut manifest: serde_json::Value = serde_json::from_str(&raw)?;
    let workloads = manifest
        .get_mut("workloads")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| anyhow::anyhow!("manifest.json missing workloads array"))?;

    fs::create_dir_all(out_dir)?;
    let mut all_metrics: Vec<(String, Metrics)> = Vec::with_capacity(workloads.len());
    let mut catalog_entries: Vec<serde_json::Value> = Vec::with_capacity(workloads.len());
    let mut total_bytes: u64 = 0;

    for w in workloads.iter_mut() {
        let id = w["id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("workload missing id"))?
            .to_string();
        let wasm_rel = w["wasm"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("workload {id} missing wasm path"))?
            .to_string();

        let src_wasm = src_root.join(&wasm_rel);
        let dst_wasm = out_dir.join(&wasm_rel);
        if let Some(parent) = dst_wasm.parent() {
            fs::create_dir_all(parent)?;
        }

        let input_bytes = fs::read(&src_wasm)
            .with_context(|| format!("failed to read {}", src_wasm.display()))?;
        let w_seed = derive_workload_seed(cli.seed, &id);
        let cfg = Config {
            seed: w_seed,
            level: cli.level.into(),
            strict_nan: cli.strict_nan,
            keep_custom: cli.keep_custom,
        };
        let (out_bytes, metrics) =
            diversify_bytes_with_version(&input_bytes, &cfg, cli.wasm_version.into(), cli.verify)
                .with_context(|| format!("failed to diversify {id}"))?;
        fs::write(&dst_wasm, &out_bytes)?;

        let sha = sha256_hex(&out_bytes);
        let sz = out_bytes.len() as u64;
        total_bytes += sz;

        w["bytes"] = serde_json::json!(sz);
        w["sha256"] = serde_json::json!(sha);
        catalog_entries.push(serde_json::json!({
            "contractId": id,
            "sha256": sha,
        }));
        all_metrics.push((id, metrics));
    }

    manifest["total_bytes"] = serde_json::json!(total_bytes);
    manifest["oscorp_seed"] = serde_json::json!(cli.seed);
    manifest["oscorp_level"] = serde_json::json!(match cli.level {
        CliLevel::Safe => "safe",
        CliLevel::Balanced => "balanced",
        CliLevel::Aggressive => "aggressive",
    });

    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    fs::write(
        out_dir.join("catalog.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schema": 2,
            "workloads": catalog_entries,
        }))? + "\n",
    )?;

    if let Some(mpath) = &cli.metrics_json {
        let json = serde_json::to_string_pretty(&all_metrics)?;
        if mpath == "-" {
            println!("{json}");
        } else {
            fs::write(mpath, json + "\n")?;
        }
    }

    eprintln!(
        "oscorp batch: diversified {} workloads (seed={}, total={:.2} MiB) -> {}",
        all_metrics.len(),
        cli.seed,
        total_bytes as f64 / (1024.0 * 1024.0),
        out_dir.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(ref manifest_path) = cli.batch_manifest {
        let out_dir = cli
            .out_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--out-dir is required with --batch-manifest"))?;
        return run_batch(manifest_path, out_dir, &cli);
    }

    let Some(ref input) = cli.input else {
        bail!("provide <input.wasm> -o <output.wasm> or --batch-manifest <manifest.json> --out-dir <dir>");
    };
    let Some(ref output) = cli.output else {
        bail!("-o / --output is required in single-file mode");
    };

    let input_bytes =
        fs::read(input).with_context(|| format!("failed to read input {}", input.display()))?;

    let cfg = Config {
        seed: cli.seed,
        level: cli.level.into(),
        strict_nan: cli.strict_nan,
        keep_custom: cli.keep_custom,
    };

    let (out_bytes, metrics) =
        diversify_bytes_with_version(&input_bytes, &cfg, cli.wasm_version.into(), cli.verify)?;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(output, &out_bytes)
        .with_context(|| format!("failed to write output {}", output.display()))?;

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
