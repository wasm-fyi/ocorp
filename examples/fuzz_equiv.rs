//! High-throughput in-process differential equivalence fuzzer for `oscorp`.
//!
//! Runs `oscorp::diversify_bytes` across N random seeds per corpus workload,
//! validates strict Wasm 1.0 (MVP), executes both original and diversified
//! binaries in Wasmtime (Winch baseline JIT for ~10us compiles), and asserts
//! bit-for-bit equality of:
//!   1. Return value(s)
//!   2. Entire linear memory BLAKE3 hash post-execution
//!   3. All exported global values post-execution
//!
//! Usage:
//!   cargo run --release --example fuzz_equiv -- \
//!     --corpora /Users/work/Code/Web/wasm.fyi/corpora \
//!     --total-runs 100000 \
//!     --level balanced

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use oscorp::{diversify_bytes, Config, Level};
use rayon::prelude::*;
use wasmtime::{Engine, Func, Linker, Module, Store, Strategy, Val};

#[derive(serde::Deserialize)]
struct Manifest {
    workloads: Vec<Workload>,
}

#[derive(serde::Deserialize)]
struct Workload {
    id: String,
    wasm: String,
    export: String,
    args: Vec<u64>,
    #[serde(default)]
    imports: String,
}

#[derive(Debug, PartialEq, Eq)]
struct RunOutcome {
    results: Vec<u64>,
    mem_blake3: [u8; 32],
    mem_len: usize,
    globals: Vec<u64>,
}

fn execute_wasm(engine: &Engine, bytes: &[u8], w: &Workload) -> Result<RunOutcome> {
    let module = Module::new(engine, bytes).map_err(|e| anyhow!("{e:#}"))?;
    let mut store = Store::new(engine, ());
    let mut linker = Linker::new(engine);

    if w.imports == "host_bench" {
        linker
            .func_wrap("env", "host_add", |a: i32, b: i32| a.wrapping_add(b))
            .map_err(|e| anyhow!("{e:#}"))?;
        linker
            .func_wrap("env", "host_id", |x: i32| x)
            .map_err(|e| anyhow!("{e:#}"))?;
    }

    let instance = linker
        .instantiate(&mut store, &module)
        .map_err(|e| anyhow!("{e:#}"))?;
    let func: Func = instance
        .get_func(&mut store, &w.export)
        .ok_or_else(|| anyhow!("missing export {}", w.export))?;

    let ty = func.ty(&store);
    let mut params = Vec::with_capacity(w.args.len());
    for (p_ty, &a) in ty.params().zip(w.args.iter()) {
        match p_ty {
            wasmtime::ValType::I32 => params.push(Val::I32(a as i32)),
            wasmtime::ValType::I64 => params.push(Val::I64(a as i64)),
            other => return Err(anyhow!("unsupported param type {other:?}")),
        }
    }
    let mut results_val: Vec<Val> = ty
        .results()
        .map(|r| match r {
            wasmtime::ValType::I32 => Val::I32(0),
            wasmtime::ValType::I64 => Val::I64(0),
            wasmtime::ValType::F32 => Val::F32(0),
            wasmtime::ValType::F64 => Val::F64(0),
            _ => Val::I32(0),
        })
        .collect();

    func.call(&mut store, &params, &mut results_val)
        .map_err(|e| anyhow!("{e:#}"))?;

    let results: Vec<u64> = results_val
        .iter()
        .map(|v| match *v {
            Val::I32(x) => (x as u32) as u64,
            Val::I64(x) => x as u64,
            Val::F32(x) => x as u64,
            Val::F64(x) => x,
            _ => 0,
        })
        .collect();

    let (mem_blake3, mem_len) = if let Some(mem) = instance.get_memory(&mut store, "memory") {
        let data = mem.data(&store);
        (*blake3::hash(data).as_bytes(), data.len())
    } else {
        ([0u8; 32], 0)
    };

    // Collect exported globals
    let mut globals = Vec::new();
    let export_names: Vec<String> = module.exports().map(|e| e.name().to_string()).collect();
    for name in export_names {
        if let Some(g) = instance.get_global(&mut store, &name) {
            let v = match g.get(&mut store) {
                Val::I32(x) => (x as u32) as u64,
                Val::I64(x) => x as u64,
                Val::F32(x) => x as u64,
                Val::F64(x) => x,
                _ => 0,
            };
            globals.push(v);
        }
    }

    Ok(RunOutcome {
        results,
        mem_blake3,
        mem_len,
        globals,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, def: &str| -> String {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
            .unwrap_or_else(|| def.to_string())
    };

    let corpora_root = PathBuf::from(get("--corpora", "/Users/work/Code/Web/wasm.fyi/corpora"));
    let total_runs: usize = get("--total-runs", "100000").parse()?;
    let level_str = get("--level", "balanced");
    let level = match level_str.as_str() {
        "safe" => Level::Safe,
        "balanced" => Level::Balanced,
        "aggressive" => Level::Aggressive,
        other => return Err(anyhow!("unknown level {other}")),
    };
    let strict_nan = args.iter().any(|a| a == "--strict-nan");

    let manifest: Manifest =
        serde_json::from_str(&fs::read_to_string(corpora_root.join("manifest.json"))?)?;

    // Use Winch baseline compiler for ultra-fast compilation (~10us) + native execution
    let mut wt_cfg = wasmtime::Config::new();
    wt_cfg.strategy(Strategy::Winch);
    let engine = Engine::new(&wt_cfg).map_err(|e| anyhow!("{e:#}"))?;

    let t0 = Instant::now();
    // Preload original binaries & compute exact baseline outcome (return + full memory BLAKE3 + globals)
    let baselines: Vec<(&Workload, Vec<u8>, RunOutcome)> = manifest
        .workloads
        .par_iter()
        .map(|w| -> Result<_> {
            let bytes =
                fs::read(corpora_root.join(&w.wasm)).with_context(|| format!("read {}", w.wasm))?;
            let outcome = execute_wasm(&engine, &bytes, w)
                .with_context(|| format!("baseline exec {}", w.id))?;
            Ok((w, bytes, outcome))
        })
        .collect::<Result<Vec<_>>>()?;

    let n_workloads = baselines.len();
    let seeds_per_workload = total_runs.div_ceil(n_workloads).max(1);
    let planned = seeds_per_workload * n_workloads;
    eprintln!(
        "Loaded {} workloads ({:.2}s). Fuzzing {} seeds/workload = {} total runs (level={}, strict_nan={})...",
        n_workloads,
        t0.elapsed().as_secs_f64(),
        seeds_per_workload,
        planned,
        level_str,
        strict_nan
    );

    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let t_fuzz = Instant::now();

    // Build flat job list (workload_idx, seed)
    let jobs: Vec<(usize, u64)> = (0..n_workloads)
        .flat_map(|wi| (0..seeds_per_workload).map(move |s| (wi, (s as u64) + 1)))
        .collect();

    jobs.par_iter().for_each(|&(wi, seed)| {
        let (w, orig_bytes, expected) = &baselines[wi];
        let cfg = Config {
            seed,
            level,
            strict_nan,
            keep_custom: false,
        };
        let res = diversify_bytes(orig_bytes, &cfg, true)
            .and_then(|(out_bytes, _)| execute_wasm(&engine, &out_bytes, w));

        match res {
            Ok(got) => {
                if got != *expected {
                    let f = failed.fetch_add(1, Ordering::Relaxed);
                    if f < 20 {
                        eprintln!(
                            "[MISMATCH] {} seed={}: got results={:?} mem_len={} mem_match={} globals_match={}",
                            w.id,
                            seed,
                            got.results,
                            got.mem_len,
                            got.mem_blake3 == expected.mem_blake3,
                            got.globals == expected.globals
                        );
                    }
                }
            }
            Err(err) => {
                let f = failed.fetch_add(1, Ordering::Relaxed);
                if f < 20 {
                    eprintln!("[ERROR] {} seed={}: {err:#}", w.id, seed);
                }
            }
        }

        let c = done.fetch_add(1, Ordering::Relaxed) + 1;
        if c.is_multiple_of(10000) || c == planned {
            let secs = t_fuzz.elapsed().as_secs_f64();
            eprintln!(
                "[{c}/{planned}] {:.1}s ({:.0} runs/sec) failures={}",
                secs,
                c as f64 / secs,
                failed.load(Ordering::Relaxed)
            );
        }
    });

    let fails = failed.load(Ordering::Relaxed);
    let secs = t_fuzz.elapsed().as_secs_f64();
    println!(
        "\n=== oscorp differential fuzz complete ===\nTotal runs: {planned} ({n_workloads} corpora x {seeds_per_workload} seeds)\nElapsed:    {secs:.2}s ({:.0} runs/sec)\nFailures:   {fails} (return values + full linear memory BLAKE3 + exported globals + strict MVP)",
        planned as f64 / secs
    );

    if fails > 0 {
        std::process::exit(1);
    }
    Ok(())
}
