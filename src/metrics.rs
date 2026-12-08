use serde::Serialize;
use std::collections::HashSet;

use crate::ir::ModuleIR;

#[derive(Debug, Clone, Serialize)]
pub struct Metrics {
    pub seed: u64,
    pub level: String,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub size_ratio: f64,
    pub input_blake3: String,
    pub output_blake3: String,
    pub num_funcs: usize,
    pub opcode_5gram_jaccard_dist: f64,
    pub opcode_7gram_jaccard_dist: f64,
    pub nontrivial_funcs: usize,
    pub canonical_func_hash_changed_ratio: f64,
}

fn collect_ngrams(m: &ModuleIR, n: usize) -> HashSet<Vec<u16>> {
    let mut set = HashSet::new();
    for f in &m.funcs {
        let tags: Vec<u16> = f.ops.iter().map(|op| op.canonical_tag()).collect();
        if tags.len() >= n {
            for w in tags.windows(n) {
                set.insert(w.to_vec());
            }
        }
    }
    set
}

fn jaccard_distance(a: &HashSet<Vec<u16>>, b: &HashSet<Vec<u16>>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    1.0 - (inter / union)
}

fn func_canonical_hashes(m: &ModuleIR) -> HashSet<[u8; 32]> {
    let mut set = HashSet::new();
    for f in &m.funcs {
        if f.ops.len() < 10 {
            continue;
        }
        let mut h = blake3::Hasher::new();
        for op in &f.ops {
            h.update(&op.canonical_tag().to_le_bytes());
        }
        set.insert(*h.finalize().as_bytes());
    }
    set
}

pub fn compute_metrics(
    orig_bytes: &[u8],
    out_bytes: &[u8],
    orig_ir: &ModuleIR,
    out_ir: &ModuleIR,
    seed: u64,
    level: &str,
) -> Metrics {
    let ng5_a = collect_ngrams(orig_ir, 5);
    let ng5_b = collect_ngrams(out_ir, 5);
    let ng7_a = collect_ngrams(orig_ir, 7);
    let ng7_b = collect_ngrams(out_ir, 7);

    let fh_a = func_canonical_hashes(orig_ir);
    let fh_b = func_canonical_hashes(out_ir);
    let nontrivial = fh_a.len();
    let changed = if nontrivial == 0 {
        0.0
    } else {
        let unchanged = fh_a.intersection(&fh_b).count();
        (nontrivial - unchanged) as f64 / nontrivial as f64
    };

    Metrics {
        seed,
        level: level.to_string(),
        input_bytes: orig_bytes.len(),
        output_bytes: out_bytes.len(),
        size_ratio: if orig_bytes.is_empty() {
            1.0
        } else {
            out_bytes.len() as f64 / orig_bytes.len() as f64
        },
        input_blake3: blake3::hash(orig_bytes).to_hex().to_string(),
        output_blake3: blake3::hash(out_bytes).to_hex().to_string(),
        num_funcs: orig_ir.funcs.len(),
        opcode_5gram_jaccard_dist: jaccard_distance(&ng5_a, &ng5_b),
        opcode_7gram_jaccard_dist: jaccard_distance(&ng7_a, &ng7_b),
        nontrivial_funcs: nontrivial,
        canonical_func_hash_changed_ratio: changed,
    }
}
