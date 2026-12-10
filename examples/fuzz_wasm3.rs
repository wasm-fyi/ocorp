//! `wasm-smith` differential fuzzer for `oscorp` across WebAssembly 1.0, 2.0, and 3.0.
//!
//! Generates thousands of random valid Wasm 1.0 (MVP), Wasm 2.0 (SIMD, bulk-memory,
//! multi-value, reference-types, sign-ext, sat-trunc), and Wasm 3.0 (GC, tail-calls,
//! exceptions/`try_table`, multi-memory, memory64, extended-const, relaxed-SIMD)
//! modules, diversifies them across `safe`, `balanced`, and `aggressive`, validates
//! strict spec-ceiling preservation, and verifies differential execution equivalence
//! in Wasmtime (Cranelift with NaN canonicalization + fuel metering).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{anyhow, Result};
use arbitrary::Unstructured;
use oscorp::wasm3::{detect_version, validate_version};
use oscorp::{diversify_bytes, Config, Level, WasmVersion};
use rand::RngCore;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use wasm_smith::{Config as SmithConfig, Module as SmithModule};
use wasmtime::{Engine, Instance, Module, OptLevel, Store, Trap, Val, ValType};

const FUEL_LIMIT: u64 = 100_000;

fn smith_config_for_profile(profile: usize) -> SmithConfig {
    let mut cfg = SmithConfig {
        max_imports: 0,
        max_funcs: 8,
        max_globals: 6,
        max_memories: 1,
        max_tables: 1,
        max_memory32_bytes: 4 * 65536,
        max_memory64_bytes: 4 * 65536,
        max_instructions: 150,
        export_everything: true,
        allow_start_export: true,
        canonicalize_nans: false,
        sign_extension_ops_enabled: false,
        saturating_float_to_int_enabled: false,
        bulk_memory_enabled: false,
        reference_types_enabled: false,
        simd_enabled: false,
        relaxed_simd_enabled: false,
        multi_value_enabled: false,
        tail_call_enabled: false,
        memory64_enabled: false,
        extended_const_enabled: false,
        gc_enabled: false,
        exceptions_enabled: false,
        threads_enabled: false,
        shared_everything_threads_enabled: false,
        custom_page_sizes_enabled: false,
        wide_arithmetic_enabled: false,
        ..Default::default()
    };

    match profile {
        0 => {
            // Pure Wasm 1.0 (MVP)
        }
        1 => {
            // Wasm 2.0
            cfg.sign_extension_ops_enabled = true;
            cfg.saturating_float_to_int_enabled = true;
            cfg.bulk_memory_enabled = true;
            cfg.reference_types_enabled = true;
            cfg.simd_enabled = true;
            cfg.multi_value_enabled = true;
        }
        _ => {
            // Wasm 3.0
            cfg.sign_extension_ops_enabled = true;
            cfg.saturating_float_to_int_enabled = true;
            cfg.bulk_memory_enabled = true;
            cfg.reference_types_enabled = true;
            cfg.simd_enabled = true;
            cfg.relaxed_simd_enabled = true;
            cfg.multi_value_enabled = true;
            cfg.tail_call_enabled = true;
            cfg.max_memories = 2;
            cfg.memory64_enabled = true;
            cfg.extended_const_enabled = true;
            cfg.gc_enabled = true;
            cfg.exceptions_enabled = true;
        }
    }
    cfg
}

#[derive(Debug, PartialEq, Eq)]
enum ValRepr {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    V128(u128),
    RefNull(bool),
}

fn repr_val(v: &Val) -> ValRepr {
    match v {
        Val::I32(x) => ValRepr::I32(*x),
        Val::I64(x) => ValRepr::I64(*x),
        Val::F32(x) => ValRepr::F32(*x),
        Val::F64(x) => ValRepr::F64(*x),
        Val::V128(x) => ValRepr::V128(x.as_u128()),
        Val::FuncRef(r) => ValRepr::RefNull(r.is_none()),
        Val::ExternRef(r) => ValRepr::RefNull(r.is_none()),
        Val::AnyRef(r) => ValRepr::RefNull(r.is_none()),
        Val::ExnRef(r) => ValRepr::RefNull(r.is_none()),
        Val::ContRef(r) => ValRepr::RefNull(r.is_none()),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CallOutcome {
    OutOfFuel,
    Trap(Option<Trap>),
    Ok {
        results: Vec<ValRepr>,
        mem_hashes: Vec<[u8; 32]>,
        globals: Vec<(String, ValRepr)>,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum InstOutcome {
    OutOfFuel,
    Trap(Option<Trap>),
    Ok(Vec<(String, CallOutcome)>),
}

fn run_module_in_wasmtime(engine: &Engine, wasm: &[u8]) -> Result<InstOutcome> {
    let module = Module::new(engine, wasm).map_err(|e| anyhow!("compile: {e:#}"))?;
    let mut store = Store::new(engine, ());
    store.set_fuel(FUEL_LIMIT).map_err(|e| anyhow!("{e:#}"))?;

    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => {
            let trap = e.downcast_ref::<Trap>().copied();
            if trap == Some(Trap::OutOfFuel) {
                return Ok(InstOutcome::OutOfFuel);
            }
            return Ok(InstOutcome::Trap(trap));
        }
    };

    // Collect exported func names sorted deterministically (since export order is shuffled!)
    let mut func_names: Vec<String> = module
        .exports()
        .filter(|e| matches!(e.ty(), wasmtime::ExternType::Func(_)))
        .map(|e| e.name().to_string())
        .collect();
    func_names.sort();
    func_names.truncate(4);

    let mut mem_names: Vec<String> = module
        .exports()
        .filter(|e| matches!(e.ty(), wasmtime::ExternType::Memory(_)))
        .map(|e| e.name().to_string())
        .collect();
    mem_names.sort();

    let mut global_names: Vec<String> = module
        .exports()
        .filter(|e| matches!(e.ty(), wasmtime::ExternType::Global(_)))
        .map(|e| e.name().to_string())
        .collect();
    global_names.sort();

    let mut outcomes = Vec::new();
    for fname in func_names {
        let Some(func) = inst.get_func(&mut store, &fname) else {
            continue;
        };
        let ty = func.ty(&store);
        // Only invoke functions whose params are scalar/v128 (constructible without host GC objects)
        let mut params = Vec::new();
        let mut supported = true;
        for (idx, p) in ty.params().enumerate() {
            match p {
                ValType::I32 => {
                    params.push(Val::I32((idx as i32).wrapping_mul(17).wrapping_add(5)))
                }
                ValType::I64 => {
                    params.push(Val::I64((idx as i64).wrapping_mul(31).wrapping_add(7)))
                }
                ValType::F32 => params.push(Val::F32(1.5f32.to_bits())),
                ValType::F64 => params.push(Val::F64(2.25f64.to_bits())),
                ValType::V128 => params.push(Val::V128(
                    0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128.into(),
                )),
                _ => {
                    supported = false;
                    break;
                }
            }
        }
        if !supported {
            continue;
        }
        let mut results: Vec<Val> = ty
            .results()
            .map(|r| match r {
                ValType::I32 => Val::I32(0),
                ValType::I64 => Val::I64(0),
                ValType::F32 => Val::F32(0),
                ValType::F64 => Val::F64(0),
                ValType::V128 => Val::V128(0u128.into()),
                _ => Val::I32(0),
            })
            .collect();

        let mut call_store = Store::new(engine, ());
        call_store
            .set_fuel(FUEL_LIMIT)
            .map_err(|e| anyhow!("{e:#}"))?;
        let Ok(call_inst) = Instance::new(&mut call_store, &module, &[]) else {
            continue;
        };
        let Some(call_func) = call_inst.get_func(&mut call_store, &fname) else {
            continue;
        };
        call_store
            .set_fuel(FUEL_LIMIT)
            .map_err(|e| anyhow!("{e:#}"))?;
        let outcome = match call_func.call(&mut call_store, &params, &mut results) {
            Ok(()) => {
                let mut mem_hashes = Vec::new();
                for mn in &mem_names {
                    if let Some(mem) = call_inst.get_memory(&mut call_store, mn) {
                        mem_hashes.push(*blake3::hash(mem.data(&call_store)).as_bytes());
                    }
                }
                let mut globals = Vec::new();
                for gn in &global_names {
                    if let Some(g) = call_inst.get_global(&mut call_store, gn) {
                        globals.push((gn.clone(), repr_val(&g.get(&mut call_store))));
                    }
                }
                CallOutcome::Ok {
                    results: results.iter().map(repr_val).collect(),
                    mem_hashes,
                    globals,
                }
            }
            Err(e) => {
                let trap = e.downcast_ref::<Trap>().copied();
                if trap == Some(Trap::OutOfFuel) {
                    CallOutcome::OutOfFuel
                } else {
                    CallOutcome::Trap(trap)
                }
            }
        };
        outcomes.push((fname, outcome));
    }

    Ok(InstOutcome::Ok(outcomes))
}

fn outcomes_compatible(a: &InstOutcome, b: &InstOutcome) -> bool {
    match (a, b) {
        (InstOutcome::OutOfFuel, _) | (_, InstOutcome::OutOfFuel) => true,
        (InstOutcome::Trap(ta), InstOutcome::Trap(tb)) => ta == tb,
        (InstOutcome::Ok(ca), InstOutcome::Ok(cb)) => {
            if ca.len() != cb.len() {
                return false;
            }
            for ((na, oa), (nb, ob)) in ca.iter().zip(cb.iter()) {
                if na != nb {
                    return false;
                }
                match (oa, ob) {
                    (CallOutcome::OutOfFuel, _) | (_, CallOutcome::OutOfFuel) => {}
                    _ if oa != ob => return false,
                    _ => {}
                }
            }
            true
        }
        _ => false,
    }
}

fn main() -> Result<()> {
    let mut total_modules: Option<usize> = None;
    let mut per_version_runs: Option<usize> = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--modules" {
            total_modules = Some(args[i + 1].parse()?);
            i += 2;
        } else if args[i] == "--per-version" {
            per_version_runs = Some(args[i + 1].parse()?);
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut wt_cfg = wasmtime::Config::new();
    wt_cfg.consume_fuel(true);
    wt_cfg.cranelift_opt_level(OptLevel::None);
    wt_cfg.cranelift_nan_canonicalization(true);
    wt_cfg.wasm_simd(true);
    wt_cfg.wasm_relaxed_simd(true);
    wt_cfg.wasm_bulk_memory(true);
    wt_cfg.wasm_multi_value(true);
    wt_cfg.wasm_tail_call(true);
    wt_cfg.wasm_multi_memory(true);
    wt_cfg.wasm_memory64(true);
    wt_cfg.wasm_extended_const(true);
    wt_cfg.wasm_gc(true);
    wt_cfg.wasm_exceptions(true);
    let engine = Engine::new(&wt_cfg).map_err(|e| anyhow!("{e:#}"))?;

    let t0 = Instant::now();
    let mods_v1 = AtomicUsize::new(0);
    let mods_v2 = AtomicUsize::new(0);
    let mods_v3 = AtomicUsize::new(0);
    let runs_v1 = AtomicUsize::new(0);
    let runs_v2 = AtomicUsize::new(0);
    let runs_v3 = AtomicUsize::new(0);
    let total_diversifications = AtomicUsize::new(0);
    let executed_checks = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);

    let process_one = |idx: u64, profile: usize, target_per_ver: Option<usize>| {
        let smith_cfg = smith_config_for_profile(profile);
        let mut rng = ChaCha8Rng::seed_from_u64(0x5eed_cafe_0000_0000 ^ idx);
        let mut raw = vec![0u8; 4096];
        rng.fill_bytes(&mut raw);
        let mut u = Unstructured::new(&raw);
        let Ok(smith_mod) = SmithModule::new(smith_cfg, &mut u) else {
            return;
        };
        let orig = smith_mod.to_bytes();

        let Ok(ver) = detect_version(&orig) else {
            return;
        };
        if let Some(target) = target_per_ver {
            let cur = match ver {
                WasmVersion::V1 => runs_v1.load(Ordering::Relaxed),
                WasmVersion::V2 => runs_v2.load(Ordering::Relaxed),
                WasmVersion::V3 => runs_v3.load(Ordering::Relaxed),
                WasmVersion::Auto => usize::MAX,
            };
            if cur >= target {
                return;
            }
        }
        match ver {
            WasmVersion::V1 => mods_v1.fetch_add(1, Ordering::Relaxed),
            WasmVersion::V2 => mods_v2.fetch_add(1, Ordering::Relaxed),
            WasmVersion::V3 => mods_v3.fetch_add(1, Ordering::Relaxed),
            WasmVersion::Auto => 0,
        };

        // Compile & execute baseline (skip if Wasmtime rejects a relaxed-simd/edge feature)
        let baseline = run_module_in_wasmtime(&engine, &orig).ok();

        for level in [Level::Safe, Level::Balanced, Level::Aggressive] {
            let seed = idx.wrapping_mul(1_000_003) ^ (level as u64 + 17);
            let cfg = Config {
                seed,
                level,
                strict_nan: false,
                keep_custom: false,
            };
            let res = diversify_bytes(&orig, &cfg, true);
            let done = total_diversifications.fetch_add(1, Ordering::Relaxed) + 1;
            match ver {
                WasmVersion::V1 => runs_v1.fetch_add(1, Ordering::Relaxed),
                WasmVersion::V2 => runs_v2.fetch_add(1, Ordering::Relaxed),
                WasmVersion::V3 => runs_v3.fetch_add(1, Ordering::Relaxed),
                WasmVersion::Auto => 0,
            };
            if done.is_multiple_of(30_000) {
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "[progress] total={} (V1={}, V2={}, V3={}) execs={} fails={} ({:.0} runs/s, {:.1}s)",
                    done,
                    runs_v1.load(Ordering::Relaxed),
                    runs_v2.load(Ordering::Relaxed),
                    runs_v3.load(Ordering::Relaxed),
                    executed_checks.load(Ordering::Relaxed),
                    failures.load(Ordering::Relaxed),
                    done as f64 / dt.max(0.001),
                    dt,
                );
            }
            let out = match res {
                Ok((bytes, _)) => bytes,
                Err(e) => {
                    let f = failures.fetch_add(1, Ordering::Relaxed) + 1;
                    if f <= 20 {
                        eprintln!(
                            "[FAIL] module={idx} profile={profile} ver={ver:?} level={level:?} seed={seed}: diversify error: {e:#}"
                        );
                    }
                    continue;
                }
            };

            // Strict spec-ceiling check
            if let Err(e) = validate_version(&out, ver) {
                let f = failures.fetch_add(1, Ordering::Relaxed) + 1;
                if f <= 20 {
                    eprintln!(
                        "[FAIL] module={idx} ver={ver:?} level={level:?} seed={seed}: spec-ceiling validation failed: {e:#}"
                    );
                }
                continue;
            }

            if let Some(ref base_out) = baseline {
                match run_module_in_wasmtime(&engine, &out) {
                    Ok(div_out) => {
                        executed_checks.fetch_add(1, Ordering::Relaxed);
                        if !outcomes_compatible(base_out, &div_out) {
                            let f = failures.fetch_add(1, Ordering::Relaxed) + 1;
                            if f <= 20 {
                                eprintln!(
                                    "[FAIL] module={idx} ver={ver:?} level={level:?} seed={seed}: execution mismatch!\n  base={base_out:?}\n  div ={div_out:?}"
                                );
                            }
                        }
                    }
                    Err(e) => {
                        let f = failures.fetch_add(1, Ordering::Relaxed) + 1;
                        if f <= 20 {
                            eprintln!(
                                "[FAIL] module={idx} ver={ver:?} level={level:?} seed={seed}: wasmtime compile failed on diversified output: {e:#}"
                            );
                        }
                    }
                }
            }
        }
    };

    if let Some(target) = per_version_runs {
        let next_idx = AtomicU64::new(0);
        let threads = rayon::current_num_threads();
        (0..threads).into_par_iter().for_each(|_| loop {
            let r1 = runs_v1.load(Ordering::Relaxed);
            let r2 = runs_v2.load(Ordering::Relaxed);
            let r3 = runs_v3.load(Ordering::Relaxed);
            if r1 >= target && r2 >= target && r3 >= target {
                break;
            }
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            let profile = if r3 < target && (r3 <= r2 && r3 <= r1) {
                2
            } else if r2 < target && r2 <= r1 {
                1
            } else if r1 < target {
                0
            } else if r2 < target {
                1
            } else {
                2
            };
            process_one(idx, profile, Some(target));
        });
    } else {
        let n = total_modules.unwrap_or(3000);
        (0..n).into_par_iter().for_each(|idx| {
            process_one(idx as u64, idx % 3, None);
        });
    }

    let dt = t0.elapsed().as_secs_f64();
    let v1 = mods_v1.load(Ordering::Relaxed);
    let v2 = mods_v2.load(Ordering::Relaxed);
    let v3 = mods_v3.load(Ordering::Relaxed);
    let r1 = runs_v1.load(Ordering::Relaxed);
    let r2 = runs_v2.load(Ordering::Relaxed);
    let r3 = runs_v3.load(Ordering::Relaxed);
    let divs = total_diversifications.load(Ordering::Relaxed);
    let execs = executed_checks.load(Ordering::Relaxed);
    let fails = failures.load(Ordering::Relaxed);

    println!("\n=== oscorp wasm-smith Wasm 1.0 / 2.0 / 3.0 differential fuzz ===");
    println!(
        "Valid modules:   {} (V1={}, V2={}, V3={})",
        v1 + v2 + v3,
        v1,
        v2,
        v3
    );
    println!(
        "Diversified:     {} (V1={}, V2={}, V3={})",
        divs, r1, r2, r3
    );
    println!("Wasmtime execs:  {}", execs);
    println!(
        "Elapsed:         {:.2}s ({:.0} runs/s)",
        dt,
        divs as f64 / dt.max(0.001)
    );
    println!("Failures:        {}", fails);

    if fails > 0 {
        return Err(anyhow!("{fails} fuzz failures detected"));
    }
    Ok(())
}
