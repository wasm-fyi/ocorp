<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme-headers/header-01-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/readme-headers/header-01-light.svg">
    <img src=".github/readme-headers/header-01-light.svg" alt="wasm.fyi — ocorp" width="100%">
  </picture>
</h1>

<p align="center">
  <a href="https://wasm.fyi">website</a> ·
  <a href="https://github.com/wasm-fyi/wasm.fyi">wasm.fyi</a> ·
  <a href="LICENSE">license</a> ·
  <a href="https://github.com/sponsors/JairusSW">sponsor</a>
</p>

`ocorp` is a **seeded, semantics-preserving, performance-neutral WebAssembly 1.0 (MVP) bytecode diversifier** built for [wasm.fyi](https://wasm.fyi).

It shuffles module layout, local indices, control-flow shapes, instruction schedules, data segments, and LEB128 encodings to defeat corpus-specific peephole/template pattern matching in WebAssembly runtimes — **without degrading steady-state execution performance** on optimizing JITs (Wasmtime/Cranelift, V8 Turboshaft, etc.).

## Why ocorp?

- **Defeats corpus-specific runtime cheating.** Public benchmark corpora make it easy to match exact module hashes, function indices, static data tables, or instruction templates (like SHA-256 rounds or inner loops) and emit hand-written native assembly. `ocorp` breaks those signatures deterministically per seed.
- **Performance-neutral by construction.** Built directly on `wasmparser` + `wasm-encoder` with a minimal non-normalizing `ModuleIR` and basic-block dependency DAG. Avoids heavyweight obfuscation (no VM virtualization, no control-flow flattening, no hot-loop bloat, no guard-page-breaking offsets).
- **Eliminates >98.6% of raw 16-byte sequences.** XOR-masked static data segments (restored once via `(start)` at instantiation), legal-width overlong LEB128 immediates, dead-local prefix shifts, and unreachable decoy functions crush raw byte similarity at **0% steady-state runtime cost**.
- **Strict Wasm 1.0 (MVP) in → Strict Wasm 1.0 (MVP) out.** Every output binary is validated with `WasmFeatures::WASM1` (`wasm-tools validate --features=mvp`), adds zero imports, and preserves exact IEEE-754, linear memory, and trapping semantics (with optional `--strict-nan` mode for NaN-payload-sensitive code).
- **Drop-in `wasm.fyi` corpus batch mode.** Diversify an entire `manifest.json` corpus directory in one command, emitting updated `.wasm` binaries, `manifest.json`, `catalog.json`, and diversification metrics.

## Wasmtime (Cranelift) Regression Gate & Byte Diversity

Measured on `darwin/arm64` across 30 diverse workloads (SQLite 3.49, Lua 5.4, Wren, Zstd, zlib, bzip2, LodePNG, cmark, yyjson, Monocypher, meshoptimizer, Box2D-lite, Rust `pulldown-cmark`/`regex`/`nalgebra`/`sqlparser`, C/C++/Rust/Zig/AssemblyScript/Go apps, and `wasm.fyi` classic kernels) plus **200,164 / 200,164** in-process differential fuzz runs (verifying return values + entire linear-memory BLAKE3 hash + exported globals + strict MVP, **0 failures**):

| Level | Steady Exec Geomean | Compile Geomean | Positional Byte Match (`scorp`) | 16-byte Chunk Overlap (`scorp`) | 5-gram / 7-gram Jaccard |
|---|---:|---:|---:|---:|---:|
| `safe` | **0.994× (-0.6%)** | 1.030× | — | — | 0.569 / 0.702 |
| `balanced` | **1.008× (+0.8%)** | 1.076× | **3.72%** | **1.41%** *(median 1.08%)* | 0.615 / 0.744 |
| `aggressive` | **1.013× (+1.3%)** | 1.080× | **3.38%** | **1.04%** *(median 0.71%)* | 0.618 / 0.748 |

## Diversification passes

- **Module-level structural shuffles:** defined function & global index permutation, unreachable decoy function injection, type section reordering & bounded cloning (`aggressive`), non-overlapping active `elem` & `data` splitting/reordering, XOR-masked static data segments with one-time `(start)` unmasker, legal-width overlong LEB128 CodeSection encoding, custom section stripping.
- **Interprocedural (`balanced`/`aggressive`):** internal (non-exported, non-table, non-start) function parameter-order permutation with safe call-site argument staging.
- **Intraprocedural CFG & locals:** loop-depth-aware `if`/`else` branch inversion with integer comparison fusion, `br_table` tail padding, bounded killed-def-web local live-range splitting, `local.tee` ↔ `local.set` + `local.get` rewriting, dead-local prefix shifting, local index permutation & RLE declaration splitting, cold depth-0 block wrapping (`aggressive`).
- **Basic-block expression & DAG passes:** zero-local integer & float commutative subtree swapping (`--strict-nan` aware), loop-invariance-guarded integer associative re-association, comparison polarity inversion, `select` operand swapping, constant `rotl`/`rotr` flipping, additive constant negation (`x + c` ↔ `x - (-c)`), dominating-access-proven Wasm32 address-offset splitting (depth-0 only), and seeded Kahn topological statement rescheduling respecting data/local/memory/global/trap-chain edges.

## Build & usage

Requires Rust (`cargo`).

```sh
cargo build --release
```

### Single-file mode

```sh
./target/release/ocorp \
  --seed 2026 \
  --level balanced \
  --verify \
  --metrics-json metrics.json \
  input.wasm -o output.wasm
```

### Batch corpus mode (`wasm.fyi` / `scorp` compatible)

```sh
./target/release/ocorp \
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

# Wasmtime (Cranelift) paired steady-state regression gate:
node scripts/bench-regression.mjs
```

## License

Licensed under the [MIT License](LICENSE).
