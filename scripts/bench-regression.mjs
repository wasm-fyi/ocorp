#!/usr/bin/env node
/**
 * Wasmtime (Cranelift) paired steady-state performance regression gate for `oscorp`.
 * Measures original vs `safe`, `balanced`, and `aggressive` diversified binaries.
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';

const OSCORP = '/Users/work/Code/Web/oscorp/target/release/oscorp';
const WASMTIME_DIR = '/Users/work/Code/Web/wasm.fyi/adapters/wasmtime';
const SCORP_ROOT = '/Users/work/Code/Web/scorp';
const PUBLIC_ROOT = '/Users/work/Code/Web/wasm.fyi/corpora';

const SEED = '2026';
const LEVELS = ['safe', 'balanced', 'aggressive'];
const WARMUP = 1;
const SAMPLES = 5;

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function geomean(arr) {
  return Math.exp(arr.reduce((a, x) => a + Math.log(x), 0) / arr.length);
}

// Curated diverse benchmark set: 24 heavy multi-language scorp apps + 6 public classic kernels = 30 workloads
const SCORP_IDS = [
  'oss-c/sqlite-olap-analytics',
  'oss-c/lua-ast-compiler',
  'oss-c/wren-oop-sim',
  'oss-c/zstd-compress-opt',
  'oss-c/zlib-deflate-l6',
  'oss-c/bzip2-bwt-roundtrip',
  'oss-c/lodepng-rgba-codec',
  'oss-c/cmark-markdown-html',
  'oss-libs/yyjson-dom-transform',
  'oss-libs/monocypher-x25519-ed25519',
  'oss-libs/meshopt-simplify-codec',
  'oss-libs/box2d-lite-pyramids',
  'oss-rust/pulldown-cmark',
  'oss-rust/regex-automata',
  'oss-rust/nalgebra-linalg',
  'oss-rust/sqlparser-ast',
  'c/riscv-rv32im-emu',
  'c/pbr-bvh-pathtracer',
  'c/cdcl-sat-solver',
  'cpp/csg-bsp-boolean',
  'cpp/neural-mlp-conv2d',
  'rust/func-bytecode-vm',
  'rust/gjk-epa-physics',
  'zig/bvh-ray-tracer',
  'as/raytracer-pbr',
  'go/bytecode-vm-eval',
];

const PUBLIC_IDS = [
  'classic/sha256',
  'classic/chacha20',
  'classic/lz4-compress',
  'classic/raytrace',
  'classic/aes128',
  'classic/blake3',
  'classic/json-parse',
  'classic/dgemm',
  'classic/fft',
  'classic/nbody',
  'classic/mandelbrot',
  'classic/regexp',
  'classic/sort-quicksort',
  'classic/base64',
  'classic/crc32',
  'classic/astar',
];

const scorpManifestPath = path.join(SCORP_ROOT, 'manifest.json');
const scorpMap = fs.existsSync(scorpManifestPath)
  ? new Map(
      JSON.parse(fs.readFileSync(scorpManifestPath, 'utf8')).workloads.map((w) => [
        w.id,
        { ...w, root: SCORP_ROOT },
      ])
    )
  : new Map();
const publicManifest = JSON.parse(fs.readFileSync(path.join(PUBLIC_ROOT, 'manifest.json'), 'utf8'));
const publicMap = new Map(publicManifest.workloads.map((w) => [w.id, { ...w, root: PUBLIC_ROOT }]));

const scorpSelected = SCORP_IDS.map((id) => scorpMap.get(id)).filter(Boolean);
const selected =
  scorpSelected.length > 0
    ? [...scorpSelected, ...PUBLIC_IDS.slice(0, 4).map((id) => publicMap.get(id)).filter(Boolean)]
    : [
        ...PUBLIC_IDS.map((id) => publicMap.get(id)).filter(Boolean),
        ...publicManifest.workloads
          .filter((w) => !w.imports && !PUBLIC_IDS.includes(w.id))
          .slice(0, Math.max(0, 16 - PUBLIC_IDS.filter((id) => publicMap.has(id)).length))
          .map((w) => ({ ...w, root: PUBLIC_ROOT })),
      ];

function runWasmtime(wasmPath, w, timeoutMs = 30000) {
  return new Promise((resolve) => {
    const child = spawn('./target/release/wasmfyi-wasmtime', ['--backend=cranelift'], {
      cwd: WASMTIME_DIR,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const rl = readline.createInterface({ input: child.stdout });
    let finished = false;
    const done = (r) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      rl.close();
      try { child.kill('SIGKILL'); } catch {}
      resolve(r);
    };
    const timer = setTimeout(() => done({ ok: false, err: 'TIMEOUT' }), timeoutMs);
    const lines = [];
    let waiter = null;
    rl.on('line', (l) => { if (waiter) { const cb = waiter; waiter = null; cb(l); } else lines.push(l); });
    const nextLine = () => lines.length ? Promise.resolve(lines.shift()) : new Promise((r) => { waiter = r; });
    const rpc = async (o) => { child.stdin.write(JSON.stringify(o) + '\n'); return JSON.parse(await nextLine()); };

    (async () => {
      try {
        const c = await rpc({ op: 'compile', path: wasmPath });
        if (!c.ok) return done({ ok: false, err: c.error });
        const ins = await rpc({ op: 'instantiate', module_id: c.module_id, imports: w.imports || 'none' });
        if (!ins.ok) return done({ ok: false, err: ins.error });
        const call = await rpc({
          op: 'call',
          instance_id: ins.instance_id,
          export: w.export || 'benchmark',
          args: w.args || [1],
          warmup: WARMUP,
          samples: SAMPLES,
          repeat: 1,
        });
        if (!call.ok) return done({ ok: false, err: call.error });
        const got = String(Number(call.results?.[0]) >>> 0);
        if (got !== String(w.expected[0])) {
          return done({ ok: false, err: `oracle mismatch got=${got} exp=${w.expected[0]}` });
        }
        await rpc({ op: 'drop', instance_id: ins.instance_id });
        child.stdin.write(JSON.stringify({ op: 'quit' }) + '\n');
        done({ ok: true, compileMs: c.time_ns / 1e6, steadyMs: median(call.samples_ns) / 1e6 });
      } catch (e) {
        done({ ok: false, err: e.message });
      }
    })();
  });
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'oscorp-reg-'));
const results = [];

try {
  for (let i = 0; i < selected.length; i++) {
    const w = selected[i];
    const origPath = path.join(w.root, w.wasm);
    const variants = { orig: origPath };
    const metrics = {};

    for (const lv of LEVELS) {
      const outPath = path.join(tmpDir, `${w.id.replace(/\//g, '_')}_${lv}.wasm`);
      const mPath = path.join(tmpDir, `${w.id.replace(/\//g, '_')}_${lv}.json`);
      execFileSync(OSCORP, ['--seed', SEED, '--level', lv, '--verify', '--metrics-json', mPath, origPath, '-o', outPath], { stdio: 'pipe' });
      variants[lv] = outPath;
      metrics[lv] = JSON.parse(fs.readFileSync(mPath, 'utf8'));
    }

    const row = { id: w.id, bytes: w.bytes, levels: {} };
    const origRes = await runWasmtime(origPath, w);
    if (!origRes.ok) throw new Error(`orig failed on ${w.id}: ${origRes.err}`);
    row.origSteadyMs = +origRes.steadyMs.toFixed(3);
    row.origCompileMs = +origRes.compileMs.toFixed(3);

    for (const lv of LEVELS) {
      const r = await runWasmtime(variants[lv], w);
      if (!r.ok) throw new Error(`${lv} failed on ${w.id}: ${r.err}`);
      row.levels[lv] = {
        steadyMs: +r.steadyMs.toFixed(3),
        compileMs: +r.compileMs.toFixed(3),
        steadyRatio: +(r.steadyMs / origRes.steadyMs).toFixed(4),
        compileRatio: +(r.compileMs / origRes.compileMs).toFixed(4),
        sizeRatio: +metrics[lv].size_ratio.toFixed(4),
        jaccard5: +metrics[lv].opcode_5gram_jaccard_dist.toFixed(3),
        jaccard7: +metrics[lv].opcode_7gram_jaccard_dist.toFixed(3),
      };
    }
    results.push(row);
    console.error(`[${i + 1}/${selected.length}] ${w.id}: safe=${row.levels.safe.steadyRatio}x bal=${row.levels.balanced.steadyRatio}x agg=${row.levels.aggressive.steadyRatio}x`);
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

console.log('\n=== Wasmtime (Cranelift) Regression Gate (30 diverse workloads) ===');
for (const lv of LEVELS) {
  const sRatios = results.map((r) => r.levels[lv].steadyRatio).sort((a, b) => a - b);
  const cRatios = results.map((r) => r.levels[lv].compileRatio).sort((a, b) => a - b);
  const szRatios = results.map((r) => r.levels[lv].sizeRatio);
  const j5 = results.map((r) => r.levels[lv].jaccard5);
  const j7 = results.map((r) => r.levels[lv].jaccard7);
  const p95 = sRatios[Math.min(sRatios.length - 1, Math.floor(sRatios.length * 0.95))];
  const worst = [...results].sort((a, b) => b.levels[lv].steadyRatio - a.levels[lv].steadyRatio).slice(0, 3);
  console.log(
    `${lv.padEnd(10)} | steady geomean=${geomean(sRatios).toFixed(4)}x (median=${median(sRatios).toFixed(4)}x, p95=${p95.toFixed(4)}x, max=${sRatios[sRatios.length - 1].toFixed(4)}x) | compile geomean=${geomean(cRatios).toFixed(3)}x | size=${geomean(szRatios).toFixed(3)}x | J5=${median(j5).toFixed(3)} J7=${median(j7).toFixed(3)}`,
  );
  console.log(`           | worst3: ${worst.map((w) => `${w.id}=${w.levels[lv].steadyRatio}x`).join(', ')}`);
}
