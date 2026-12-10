#!/usr/bin/env node
/**
 * Differential oracle & diversification-metrics verifier for `oscorp`.
 *
 * Usage:
 *   node scripts/verify-corpus.mjs --corpora /Users/work/Code/Web/wasm.fyi/corpora --level balanced --seeds 1,2,3
 *   node scripts/verify-corpus.mjs --corpora /Users/work/Code/Web/scorp --level balanced --seeds 42 --limit 50
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const args = process.argv.slice(2);
function getArg(name, def) {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
}

const OSCORP = getArg('--oscorp', '/Users/work/Code/Web/oscorp/target/release/oscorp');
const CORPORA_ROOT = getArg('--corpora', '/Users/work/Code/Web/wasm.fyi/corpora');
const LEVEL = getArg('--level', 'balanced');
const SEEDS = getArg('--seeds', '1,2,3').split(',').map((s) => s.trim()).filter(Boolean);
const LIMIT = Number(getArg('--limit', '0'));
const STRICT_NAN = args.includes('--strict-nan');

const manifest = JSON.parse(fs.readFileSync(path.join(CORPORA_ROOT, 'manifest.json'), 'utf8'));
const workloads = LIMIT > 0 ? manifest.workloads.slice(0, LIMIT) : manifest.workloads;

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'oscorp-verify-'));
let passed = 0;
let failed = 0;
const metricsList = [];
const failures = [];

function runInV8(wasmPath, w) {
  const bytes = fs.readFileSync(wasmPath);
  const mod = new WebAssembly.Module(bytes);
  const imports = w.imports === 'host_bench' ? { env: { host_add: (a, b) => (a + b) | 0 } } : {};
  const inst = new WebAssembly.Instance(mod, imports);
  const fn = inst.exports[w.export || 'benchmark'];
  const callArgs = (w.args || [1]).map(Number);
  const raw = fn(...callArgs);
  return typeof raw === 'bigint' ? BigInt.asUintN(64, raw).toString() : String(raw >>> 0);
}

try {
  for (const w of workloads) {
    const srcWasm = path.join(CORPORA_ROOT, w.wasm);
    const seedHashes = new Set();
    for (const seed of SEEDS) {
      const outWasm = path.join(tmpDir, `${w.id.replace(/\//g, '_')}_s${seed}.wasm`);
      const metricsPath = path.join(tmpDir, `${w.id.replace(/\//g, '_')}_s${seed}.json`);
      const cliArgs = [
        '--seed', seed,
        '--level', LEVEL,
        '--verify',
        '--metrics-json', metricsPath,
        ...(STRICT_NAN ? ['--strict-nan'] : []),
        srcWasm,
        '-o', outWasm,
      ];
      try {
        execFileSync(OSCORP, cliArgs, { stdio: 'pipe' });
        execFileSync('wasm-tools', ['validate', '--features=mvp', outWasm], { stdio: 'pipe' });
        const got = runInV8(outWasm, w);
        const exp = String(w.expected[0]);
        if (got !== exp) {
          throw new Error(`oracle mismatch: got=${got} exp=${exp}`);
        }
        const m = JSON.parse(fs.readFileSync(metricsPath, 'utf8'));
        seedHashes.add(m.output_blake3);
        metricsList.push({ id: w.id, seed, ...m });
        passed++;
      } catch (err) {
        failed++;
        const msg = err.stderr?.toString()?.trim() || err.message;
        failures.push({ id: w.id, seed, error: msg });
        console.error(`[FAIL] ${w.id} (seed=${seed}): ${msg}`);
      } finally {
        fs.rmSync(outWasm, { force: true });
        fs.rmSync(metricsPath, { force: true });
      }
    }
    if (SEEDS.length > 1 && seedHashes.size < SEEDS.length && !w.id.startsWith('micro/tiny')) {
      // Only informational for tiny modules
    }
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

const median = (arr) => {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};
const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);

const j5 = metricsList.map((m) => m.opcode_5gram_jaccard_dist);
const j7 = metricsList.map((m) => m.opcode_7gram_jaccard_dist);
const sr = metricsList.map((m) => m.size_ratio);
const fh = metricsList.filter((m) => m.nontrivial_funcs > 0).map((m) => m.canonical_func_hash_changed_ratio);

console.log(`\n=== oscorp verify (${LEVEL}, ${SEEDS.length} seed(s), ${workloads.length} workloads) ===`);
console.log(`Passed: ${passed} / ${passed + failed} (Failed: ${failed})`);
console.log(`Size ratio:        median=${median(sr).toFixed(3)}x, mean=${mean(sr).toFixed(3)}x, max=${Math.max(...sr).toFixed(3)}x`);
console.log(`5-gram Jaccard:    median=${median(j5).toFixed(3)}, mean=${mean(j5).toFixed(3)}`);
console.log(`7-gram Jaccard:    median=${median(j7).toFixed(3)}, mean=${mean(j7).toFixed(3)}`);
console.log(`Func hash changed: median=${(median(fh) * 100).toFixed(1)}%, mean=${(mean(fh) * 100).toFixed(1)}%`);

if (failed > 0) {
  process.exit(1);
}
