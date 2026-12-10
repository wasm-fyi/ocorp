<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme-headers/header-01-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/readme-headers/header-01-light.svg">
    <img src=".github/readme-headers/header-01-light.svg" alt="wasm.fyi — oscorp" width="100%">
  </picture>
</h1>

<p align="center">
  <a href="https://wasm.fyi">website</a> ·
  <a href="https://github.com/wasm-fyi/wasm.fyi">wasm.fyi</a> ·
  <a href="LICENSE">license</a> ·
  <a href="https://github.com/sponsors/JairusSW">sponsor</a>
</p>

`oscorp` (**ObfuScate Corpora**) is a **seeded, semantics-preserving, performance-neutral WebAssembly 1.0 / 2.0 / 3.0 bytecode diversifier** built for [wasm.fyi](https://wasm.fyi).

It shuffles module layout, local indices, control-flow shapes, instruction schedules, data segments, and LEB128 encodings to defeat corpus-specific peephole/template pattern matching in WebAssembly runtimes — **without degrading steady-state execution performance** on optimizing JITs (Wasmtime/Cranelift, V8 Turboshaft, etc.).

## Why oscorp?

- **Defeats corpus-specific runtime cheating.** Public benchmark corpora make it easy to match exact module hashes, function indices, static data tables, or instruction templates (like SHA-256 rounds or inner loops) and emit hand-written native assembly. `oscorp` breaks those signatures deterministically per seed.
- **Performance-neutral by construction.** Built directly on `wasmparser` + `wasm-encoder` with a minimal non-normalizing `ModuleIR` and basic-block dependency DAG. Avoids heavyweight obfuscation (no VM virtualization, no control-flow flattening, no hot-loop bloat, no guard-page-breaking offsets).
- **Eliminates >98.6% of raw 16-byte sequences.** XOR-masked static data segments (restored once via `(start)` at instantiation), legal-width overlong LEB128 immediates, dead-local prefix shifts, and unreachable decoy functions crush raw byte similarity at **0% steady-state runtime cost**.
- **WebAssembly 1.0, 2.0, and 3.0 spec-preserving.** Auto-detects the minimum Wasm spec version of each input (`--wasm-version auto|1|2|3`) and validates every output against the same ceiling (`WasmFeatures::WASM1`, `WASM2`, or `WASM3`). Pure Wasm 1.0 (MVP) inputs run through the full MVP `ModuleIR` + DAG + XOR-data-masking pipeline; Wasm 2.0/3.0 inputs (SIMD `v128`, bulk-memory, multi-value, reference types, tail calls, GC structs/arrays, exceptions/`try_table`, multi-memory, memory64, extended-const, relaxed SIMD) run through the `wasm_encoder::reencode` pipeline. Adds zero imports and preserves exact IEEE-754, linear memory, and trapping semantics (with optional `--strict-nan` mode).
- **Drop-in `wasm.fyi` corpus batch mode.** Diversify an entire `manifest.json` corpus directory in one command, emitting updated `.wasm` binaries, `manifest.json`, `catalog.json`, and diversification metrics.

## Wasmtime (Cranelift) Regression Gate & Byte Diversity

Measured on `darwin/arm64` across 30 diverse workloads (SQLite 3.49, Lua 5.4, Wren, Zstd, zlib, bzip2, LodePNG, cmark, yyjson, Monocypher, meshoptimizer, Box2D-lite, Rust `pulldown-cmark`/`regex`/`nalgebra`/`sqlparser`, C/C++/Rust/Zig/AssemblyScript/Go apps, and `wasm.fyi` classic kernels) plus **200,164 / 200,164** in-process differential fuzz runs (verifying return values + entire linear-memory BLAKE3 hash + exported globals + strict MVP, **0 failures**):

| Level | Steady Exec Geomean | Compile Geomean | Positional Byte Match (`scorp`) | 16-byte Chunk Overlap (`scorp`) | 5-gram / 7-gram Jaccard |
|---|---:|---:|---:|---:|---:|
| `safe` | **0.994× (-0.6%)** | 1.030× | — | — | 0.569 / 0.702 |
| `balanced` | **1.008× (+0.8%)** | 1.076× | **3.72%** | **1.41%** *(median 1.08%)* | 0.615 / 0.744 |
| `aggressive` | **1.013× (+1.3%)** | 1.080× | **3.38%** | **1.04%** *(median 0.71%)* | 0.618 / 0.748 |

## Diversification passes

- **Module-level structural shuffles:** defined function & global index permutation, export section shuffling, unreachable decoy function injection, type section reordering & bounded cloning (`aggressive`), non-overlapping active `elem` & `data` splitting/reordering, XOR-masked static data segments with one-time `(start)` unmasker, legal-width overlong LEB128 CodeSection encoding, custom section stripping.
- **Interprocedural (`balanced`/`aggressive`):** internal (non-exported, non-table, non-start) function parameter-order permutation with safe call-site argument staging.
- **Intraprocedural CFG & locals:** loop-depth-aware `if`/`else` and single-arm `if` branch inversion with integer comparison fusion, compile-time-folded opaque-predicate `br_if`/`if-else` cold guards (`loop_depth == 0`), `br_table` tail padding, bounded killed-def-web local live-range splitting, `local.tee` ↔ `local.set` + `local.get` rewriting, dead-local prefix shifting, local index permutation & RLE declaration splitting.
- **Basic-block expression & DAG passes:** compile-time-folded constant materialization (`i32`, `i64`, `v128` XOR/add/sub/rotl, plus `f32`/`f64` reinterpret in `aggressive`), cold (`loop_depth == 0`) zero-cost algebraic & SIMD involutions (`(x ^ m) ^ m`, `(x + d) - d`, `v128.not; v128.not`), `eqz` ↔ `eq 0`, `mul 2^k` ↔ `shl k`, zero-local integer/float/SIMD `v128` commutative subtree swapping (`--strict-nan` aware), loop-invariance-guarded integer associative re-association, comparison polarity inversion, `select` operand swapping, constant `rotl`/`rotr` flipping, additive constant negation (`x + c` ↔ `x - (-c)`), dominating-access-proven Wasm32 address-offset splitting (depth-0 only), and seeded Kahn topological statement rescheduling respecting data/local/memory/global/trap-chain edges.

## Build & usage

Requires Rust (`cargo`).

```sh
cargo build --release
```

### Single-file mode

```sh
./target/release/oscorp \
  --seed 2026 \
  --level balanced \
  --wasm-version auto \
  --verify \
  --metrics-json metrics.json \
  input.wasm -o output.wasm
```

### Batch corpus mode (`wasm.fyi` / `scorp` compatible)

```sh
./target/release/oscorp \
  --batch-manifest ../wasm.fyi/corpora/manifest.json \
  --out-dir ./diversified-corpora \
  --seed 2026 \
  --level balanced \
  --metrics-json ./diversified-corpora/metrics.json
```

## Verification & fuzzing

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# High-throughput in-process differential equivalence fuzzer (return + full linear memory BLAKE3 + globals + MVP):
cargo run --release --example fuzz_equiv -- \
  --corpora ../wasm.fyi/corpora \
  --total-runs 100000 \
  --level balanced

# Random wasm-smith Wasm 1.0 / 2.0 / 3.0 differential fuzzer (SIMD, GC, exceptions, tail-calls, memory64):
cargo run --release --example fuzz_wasm3 -- --modules 10000

# Multi-engine paired steady-state regression gate (Wasmtime Cranelift + V8 Turboshaft + wago):
node scripts/bench-multi-engine.mjs
```

## License

Licensed under the [MIT License](LICENSE).
