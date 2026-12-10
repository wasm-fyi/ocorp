#!/usr/bin/env node
/**
 * Multi-engine paired steady-state & compile-time regression gate for `oscorp`.
 * Evaluates original vs `safe`, `balanced`, and `aggressive` across:
 *   - Wasmtime (Cranelift)
 *   - V8 (Turboshaft)
 *   - wago
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';

const OSCORP = '/Users/work/Code/Web/oscorp/target/release/oscorp';
const ADAPTERS_ROOT = '/Users/work/Code/Web/wasm.fyi/adapters';
const PUBLIC_ROOT = '/Users/work/Code/Web/wasm.fyi/corpora';

const SEED = '2026';
const LEVELS = ['safe', 'balanced', 'aggressive'];
const WARMUP = 2;
const SAMPLES = 7;

const ENGINES = [
  {
    name: 'wasmtime (cranelift)',
    cmd: path.join(ADAPTERS_ROOT, 'wasmtime/target/release/wasmfyi-wasmtime'),
    args: ['--backend=cranelift'],
    cwd: path.join(ADAPTERS_ROOT, 'wasmtime'),
  },
  {
    name: 'v8 (turboshaft)',
    cmd: 'node',
    args: [
      '--no-liftoff',
      '--no-wasm-tier-up',
      '--no-wasm-lazy-compilation',
      '--wasm-inlining',
      '--wasm-loop-unrolling',
      '--wasm-num-compilation-tasks=1',
      '--no-wasm-async-compilation',
      'adapter.mjs',
      '--backend=turbofan',
    ],
    cwd: path.join(ADAPTERS_ROOT, 'v8'),
  },
  {
    name: 'wago (go)',
    cmd: path.join(ADAPTERS_ROOT, 'wago/run.sh'),
    args: [],
    cwd: path.join(ADAPTERS_ROOT, 'wago'),
  },
];

// Diverse representative public workloads (crypto, compression, raytrace, parsing, physics, math, sorting)
const WORKLOAD_IDS = [
  'classic/sha256',
  'classic/chacha20',
  'classic/blake3',
  'classic/lz4-compress',
  'classic/raytrace',
  'classic/json-parse',
  'classic/nbody',
  'classic/matmul',
  'classic/fft',
  'classic/mandelbrot',
  'classic/sieve',
  'classic/quicksort',
  'classic/crc32',
  'classic/base64',
];

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function geomean(arr) {
  return Math.exp(arr.reduce((a, x) => a + Math.log(x), 0) / arr.length);
}

function runAdapter(engine, wasmPath, w, timeoutMs = 30000) {
  return new Promise((resolve) => {
    const child = spawn(engine.cmd, engine.args, {
      cwd: engine.cwd,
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
    const timer = setTimeout(() => done({ ok: false, error: 'timeout' }), timeoutMs);
    const lines = [];
    let waiter = null;
    rl.on('line', (l) => {
      if (waiter) {
        const cb = waiter;
        waiter = null;
        cb(l);
      } else {
        lines.push(l);
      }
    });
    const nextLine = () =>
      lines.length ? Promise.resolve(lines.shift()) : new Promise((r) => { waiter = r; });
    const rpc = async (o) => {
      child.stdin.write(JSON.stringify(o) + '\n');
      return JSON.parse(await nextLine());
    };

    (async () => {
      try {
        const c = await rpc({ op: 'compile', path: wasmPath });
        if (!c.ok) return done({ ok: false, error: c.error });
        const ins = await rpc({ op: 'instantiate', module_id: c.module_id, imports: w.imports || 'none' });
        if (!ins.ok) return done({ ok: false, error: ins.error });
        const call = await rpc({
          op: 'call',
          instance_id: ins.instance_id,
          export: w.export || 'benchmark',
          args: w.args || [1],
          warmup: WARMUP,
          samples: SAMPLES,
          repeat: 1,
        });
        if (!call.ok) return done({ ok: false, error: call.error });
        const got = String(Number(call.results?.[0]) >>> 0);
        if (w.expected && got !== String(w.expected[0])) {
          return done({ ok: false, error: `oracle mismatch got=${got} exp=${w.expected[0]}` });
        }
        await rpc({ op: 'drop', instance_id: ins.instance_id });
        child.stdin.write(JSON.stringify({ op: 'quit' }) + '\n');
        done({
          ok: true,
          result: got,
          compile_us: c.time_ns / 1e3,
          exec_us: call.samples_ns.map((x) => x / 1e3),
        });
      } catch (e) {
        done({ ok: false, error: e.message });
      }
    })();
  });
}

const manifest = JSON.parse(fs.readFileSync(path.join(PUBLIC_ROOT, 'manifest.json'), 'utf8'));
const wMap = new Map(manifest.workloads.map((w) => [w.id, w]));
let selected = WORKLOAD_IDS.map((id) => wMap.get(id)).filter(Boolean);
if (selected.length < 12) {
  for (const w of manifest.workloads) {
    if (!w.imports && !selected.some((s) => s.id === w.id) && w.id.startsWith('classic/')) {
      selected.push(w);
      if (selected.length >= 12) break;
    }
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'oscorp-multi-'));

// Pre-diversify all workloads once
const variants = new Map(); // id -> { orig, safe, balanced, aggressive }
for (const w of selected) {
  const origPath = path.join(PUBLIC_ROOT, w.wasm);
  const entry = { orig: origPath };
  for (const lvl of LEVELS) {
    const outPath = path.join(tmpDir, `${w.id.replace(/\//g, '__')}.${lvl}.wasm`);
    execFileSync(OSCORP, [origPath, '-o', outPath, '--seed', SEED, '--level', lvl, '--verify'], {
      stdio: 'pipe',
    });
    entry[lvl] = outPath;
  }
  variants.set(w.id, entry);
}

console.log(`Multi-engine regression gate (${selected.length} workloads, seed=${SEED}, warmup=${WARMUP}, samples=${SAMPLES})\n`);

let anyBudgetFail = false;

for (const engine of ENGINES) {
  if (engine.cmd !== 'node' && !fs.existsSync(engine.cmd)) {
    console.log(`[SKIP] ${engine.name}: binary not found at ${engine.cmd}`);
    continue;
  }
  console.log(`=== ${engine.name} ===`);
  const results = Object.fromEntries(LEVELS.map((l) => [l, { exec: [], compile: [], pairs: [] }]));

  for (const w of selected) {
    const v = variants.get(w.id);
    const base = await runAdapter(engine, v.orig, w);
    if (!base.ok || !base.exec_us?.length) {
      console.log(`  [skip ${w.id}: ${base.error || 'no exec_us'}]`);
      continue;
    }
    const baseExec = median(base.exec_us);
    const baseComp = base.compile_us || 1;
    const row = [];

    for (const lvl of LEVELS) {
      const r = await runAdapter(engine, v[lvl], w);
      if (!r.ok || !r.exec_us?.length) {
        console.log(`  [FAIL ${w.id} (${lvl}): ${r.error || 'failed'}]`);
        anyBudgetFail = true;
        continue;
      }
      if (String(r.result) !== String(base.result)) {
        console.log(`  [MISMATCH ${w.id} (${lvl}): base=${base.result} div=${r.result}]`);
        anyBudgetFail = true;
        continue;
      }
      const exRatio = median(r.exec_us) / baseExec;
      const cRatio = (r.compile_us || 1) / baseComp;
      results[lvl].exec.push(exRatio);
      results[lvl].compile.push(cRatio);
      results[lvl].pairs.push({ id: w.id, ratio: exRatio });
      row.push(`${lvl.slice(0, 3)}=${exRatio.toFixed(3)}x`);
    }
    console.log(`  ${w.id.padEnd(24)} ${row.join('  ')}`);
  }

  for (const lvl of LEVELS) {
    const d = results[lvl];
    if (!d.exec.length) continue;
    const gm = geomean(d.exec);
    const med = median(d.exec);
    const cgm = geomean(d.compile);
    const worst = [...d.pairs].sort((a, b) => b.ratio - a.ratio).slice(0, 2);
    console.log(
      `  SUMMARY ${lvl.padEnd(10)} | steady geomean=${gm.toFixed(4)}x (median=${med.toFixed(4)}x) | compile=${cgm.toFixed(3)}x | worst: ${worst.map((x) => `${x.id}=${x.ratio.toFixed(3)}x`).join(', ')}`
    );
  }
  console.log('');
}

fs.rmSync(tmpDir, { recursive: true, force: true });
if (anyBudgetFail) process.exit(1);
