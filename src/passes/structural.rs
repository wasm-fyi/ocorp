use rand::seq::SliceRandom;
use rand::Rng;

use crate::ir::{
    BlockType, ConstExpr, DataSegment, ElemSegment, ExportKind, FuncBody, FuncType, ImportKind,
    MemArg, ModuleIR, MvpOp, ValType,
};
use crate::rng::derive_rng;

/// Permute all defined function indices (`num_imported..total`), remapping
/// `call`, `export`, `elem`, and `start`.
pub fn permute_functions(m: &mut ModuleIR, seed: u64) {
    let n_imp = m.num_imported_funcs() as usize;
    let n_def = m.funcs.len();
    if n_def < 2 {
        return;
    }
    let mut rng = derive_rng(seed, "structural/permute_funcs", 0);

    // new_pos_of_old_def[old_def] = new_def
    let mut perm: Vec<usize> = (0..n_def).collect();
    perm.shuffle(&mut rng);

    let mut old_to_new = vec![0usize; n_def];
    let mut new_funcs = Vec::with_capacity(n_def);
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        old_to_new[old_pos] = new_pos;
    }
    for &old_pos in &perm {
        new_funcs.push(m.funcs[old_pos].clone());
    }
    m.funcs = new_funcs;

    let remap = |idx: u32| -> u32 {
        let i = idx as usize;
        if i < n_imp {
            idx
        } else {
            (n_imp + old_to_new[i - n_imp]) as u32
        }
    };

    for f in &mut m.funcs {
        for op in &mut f.ops {
            if let MvpOp::Call(target) = op {
                *target = remap(*target);
            }
        }
    }
    for exp in &mut m.exports {
        if exp.kind == ExportKind::Func {
            exp.index = remap(exp.index);
        }
    }
    if let Some(s) = &mut m.start {
        *s = remap(*s);
    }
    for el in &mut m.elems {
        for fidx in &mut el.funcs {
            *fidx = remap(*fidx);
        }
    }
}

/// Permute all defined global indices (`num_imported_globals..total`), remapping
/// `global.get`, `global.set`, and `export`.
pub fn permute_globals(m: &mut ModuleIR, seed: u64) {
    let n_imp = m.num_imported_globals() as usize;
    let n_def = m.globals.len();
    if n_def < 2 {
        return;
    }
    let mut rng = derive_rng(seed, "structural/permute_globals", 0);

    let mut perm: Vec<usize> = (0..n_def).collect();
    perm.shuffle(&mut rng);
    let mut old_to_new = vec![0usize; n_def];
    let mut new_globals = Vec::with_capacity(n_def);
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        old_to_new[old_pos] = new_pos;
    }
    for &old_pos in &perm {
        new_globals.push(m.globals[old_pos]);
    }
    m.globals = new_globals;

    let remap = |idx: u32| -> u32 {
        let i = idx as usize;
        if i < n_imp {
            idx
        } else {
            (n_imp + old_to_new[i - n_imp]) as u32
        }
    };

    for f in &mut m.funcs {
        for op in &mut f.ops {
            match op {
                MvpOp::GlobalGet(g) | MvpOp::GlobalSet(g) => *g = remap(*g),
                _ => {}
            }
        }
    }
    for exp in &mut m.exports {
        if exp.kind == ExportKind::Global {
            exp.index = remap(exp.index);
        }
    }
}

/// Reorder the type section and optionally clone frequently used types (`clone_types = true`).
/// Wasm 1.0 `call_indirect` checks structural type equality, so type splitting is 100% sound.
pub fn shuffle_types(m: &mut ModuleIR, seed: u64, clone_types: bool) {
    let n = m.types.len();
    if n == 0 {
        return;
    }
    let mut rng = derive_rng(seed, "structural/shuffle_types", 0);

    // Optional bounded type cloning (at most +1 clone per type, capped at 32 clones)
    let mut clones_of: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    if clone_types {
        let mut added = 0usize;
        for (i, slot) in clones_of.iter_mut().enumerate().take(n) {
            if added < 32 && rng.gen_bool(0.35) {
                let new_idx = m.types.len();
                let ty = m.types[i].clone();
                m.types.push(ty);
                slot.push(new_idx);
                added += 1;
            }
        }
    }

    // Reassign funcs and call_indirect randomly among clones of their original type
    if clone_types {
        for f in &mut m.funcs {
            let orig = f.type_idx as usize;
            if orig < clones_of.len() && clones_of[orig].len() > 1 {
                f.type_idx = *clones_of[orig].choose(&mut rng).unwrap() as u32;
            }
            for op in &mut f.ops {
                if let MvpOp::CallIndirect(ti) = op {
                    let o = *ti as usize;
                    if o < clones_of.len() && clones_of[o].len() > 1 {
                        *ti = *clones_of[o].choose(&mut rng).unwrap() as u32;
                    }
                }
            }
        }
    }

    // Permute all type indices
    let total = m.types.len();
    if total < 2 {
        return;
    }
    let mut perm: Vec<usize> = (0..total).collect();
    perm.shuffle(&mut rng);
    let mut old_to_new = vec![0usize; total];
    let mut new_types = Vec::with_capacity(total);
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        old_to_new[old_pos] = new_pos;
    }
    for &old_pos in &perm {
        new_types.push(m.types[old_pos].clone());
    }
    m.types = new_types;

    for imp in &mut m.imports {
        if let ImportKind::Func(ti) = &mut imp.kind {
            *ti = old_to_new[*ti as usize] as u32;
        }
    }
    for f in &mut m.funcs {
        f.type_idx = old_to_new[f.type_idx as usize] as u32;
        for op in &mut f.ops {
            if let MvpOp::CallIndirect(ti) = op {
                *ti = old_to_new[*ti as usize] as u32;
            }
        }
    }
}

/// Split contiguous active `elem` segments into shuffled non-overlapping sub-segments
/// writing to the exact same table slot indices (100% sound even with vtables/fn pointers).
pub fn split_and_shuffle_elems(m: &mut ModuleIR, seed: u64) {
    if m.elems.is_empty() {
        return;
    }
    // Only split/reorder when all elem segments have constant i32 offsets and do not overlap
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for el in &m.elems {
        let ConstExpr::I32(off) = el.offset else {
            return;
        };
        let start = (off as u32) as u64;
        let end = start + el.funcs.len() as u64;
        for &(s, e) in &ranges {
            if start < e && s < end {
                return; // overlapping elem segments: preserve original order
            }
        }
        ranges.push((start, end));
    }

    let mut rng = derive_rng(seed, "structural/split_elems", 0);
    let mut out = Vec::new();
    for el in &m.elems {
        let ConstExpr::I32(base) = el.offset else {
            unreachable!()
        };
        let base_u32 = base as u32;
        let len = el.funcs.len();
        if len >= 6 {
            let parts = rng.gen_range(2..=4).min(len);
            let mut cuts = Vec::with_capacity(parts - 1);
            for _ in 0..(parts - 1) {
                cuts.push(rng.gen_range(1..len));
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut prev = 0usize;
            for c in cuts {
                out.push(ElemSegment {
                    offset: ConstExpr::I32(base_u32.wrapping_add(prev as u32) as i32),
                    funcs: el.funcs[prev..c].to_vec(),
                });
                prev = c;
            }
            out.push(ElemSegment {
                offset: ConstExpr::I32(base_u32.wrapping_add(prev as u32) as i32),
                funcs: el.funcs[prev..].to_vec(),
            });
        } else {
            out.push(el.clone());
        }
    }
    out.shuffle(&mut rng);
    m.elems = out;
}

/// Split active `data` segments into shuffled non-overlapping sub-segments (capped at 4x count).
/// Preserves relative order if any original segments overlap or use non-constant offsets.
pub fn split_and_shuffle_data(m: &mut ModuleIR, seed: u64) {
    if m.data.is_empty() {
        return;
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for d in &m.data {
        let ConstExpr::I32(off) = d.offset else {
            return;
        };
        let start = (off as u32) as u64;
        let end = start + d.bytes.len() as u64;
        for &(s, e) in &ranges {
            if start < e && s < end {
                return;
            }
        }
        ranges.push((start, end));
    }

    let mut rng = derive_rng(seed, "structural/split_data", 0);
    let max_segments = (m.data.len() * 4).clamp(8, 128);
    let mut out = Vec::new();
    for d in &m.data {
        let ConstExpr::I32(base) = d.offset else {
            unreachable!()
        };
        let base_u32 = base as u32;
        let len = d.bytes.len();
        if len >= 32 && out.len() + 3 < max_segments {
            let parts = rng.gen_range(2..=4);
            let mut cuts = Vec::with_capacity(parts - 1);
            for _ in 0..(parts - 1) {
                cuts.push(rng.gen_range(1..len));
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut prev = 0usize;
            for c in cuts {
                out.push(DataSegment {
                    offset: ConstExpr::I32(base_u32.wrapping_add(prev as u32) as i32),
                    bytes: d.bytes[prev..c].to_vec(),
                });
                prev = c;
            }
            out.push(DataSegment {
                offset: ConstExpr::I32(base_u32.wrapping_add(prev as u32) as i32),
                bytes: d.bytes[prev..].to_vec(),
            });
        } else {
            out.push(d.clone());
        }
    }
    out.shuffle(&mut rng);
    m.data = out;
}

/// Insert 1..=3 tiny unreachable decoy functions before function permutation so even
/// single-function modules get their function indices and file offsets shifted.
/// 0% steady-state runtime overhead (never called).
pub fn insert_decoy_funcs(m: &mut ModuleIR, seed: u64) {
    let mut rng = derive_rng(seed, "structural/decoy_funcs", 0);
    let count = rng.gen_range(1..=3usize);

    // Ensure () -> () type exists
    let void_ty = FuncType {
        params: vec![],
        results: vec![],
    };
    let void_idx = if let Some(pos) = m.types.iter().position(|t| *t == void_ty) {
        pos as u32
    } else {
        let idx = m.types.len() as u32;
        m.types.push(void_ty);
        idx
    };

    for _ in 0..count {
        let c1: i32 = rng.gen();
        let c2: i32 = rng.gen();
        m.funcs.push(FuncBody {
            type_idx: void_idx,
            local_runs: vec![(1, ValType::I32)],
            ops: vec![
                MvpOp::I32Const(c1),
                MvpOp::I32Const(c2),
                MvpOp::I32Xor,
                MvpOp::LocalSet(0),
            ],
        });
    }
}

/// XOR-mask non-overlapping in-bounds active data segments using a per-segment seeded
/// LCG keystream and emit a one-time `(start)` function that restores linear memory at
/// instantiation time (chaining to any existing `start` function).
/// 0.00% steady-state runtime overhead; eliminates static data 8/16-byte chunk overlap!
pub fn mask_data_segments(m: &mut ModuleIR, seed: u64) {
    if m.data.is_empty() {
        return;
    }
    // Determine minimum initial memory size in bytes (if memory 0 is defined or imported)
    let min_pages: Option<u32> = m
        .imports
        .iter()
        .find_map(|imp| match imp.kind {
            ImportKind::Memory { min, .. } => Some(min),
            _ => None,
        })
        .or_else(|| m.memories.first().map(|mem| mem.min));
    let Some(pages) = min_pages else {
        return;
    };
    let mem_bytes = (pages as u64) * 65536u64;

    // Verify all data segments have constant i32 offsets and do not overlap
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for d in &m.data {
        let ConstExpr::I32(off) = d.offset else {
            return;
        };
        let start = (off as u32) as u64;
        let end = start + d.bytes.len() as u64;
        if end > mem_bytes {
            return;
        }
        for &(s, e) in &ranges {
            if start < e && s < end {
                return;
            }
        }
        ranges.push((start, end));
    }

    let mut rng = derive_rng(seed, "structural/mask_data", 0);
    let mut unmask_ops: Vec<MvpOp> = Vec::new();
    let mut masked_any = false;

    // Locals for unmasker: 0 = ptr (i32), 1 = end (i32), 2 = key (i32)
    for d in &mut m.data {
        if d.bytes.len() < 4 {
            continue;
        }
        let ConstExpr::I32(off) = d.offset else {
            continue;
        };
        let base = off as u32;
        let len = d.bytes.len() as u32;
        let key0: u32 = rng.gen::<u32>() | 1;

        // Mask bytes with LCG: k = k * 1664525 + 1013904223; byte ^= (k >> 16) as u8
        let mut k = key0;
        for b in &mut d.bytes {
            k = k.wrapping_mul(1664525).wrapping_add(1013904223);
            *b ^= ((k >> 16) & 0xff) as u8;
        }
        masked_any = true;

        // Emit byte unmask loop for this segment:
        // ptr = base; end = base + len; key = key0;
        // loop:
        //   key = key * 1664525 + 1013904223
        //   mem[ptr] = mem[ptr] ^ ((key >> 16) & 0xff)
        //   ptr = ptr + 1
        //   br_if 0 (ptr < end)
        unmask_ops.extend([
            MvpOp::I32Const(base as i32),
            MvpOp::LocalSet(0),
            MvpOp::I32Const(base.wrapping_add(len) as i32),
            MvpOp::LocalSet(1),
            MvpOp::I32Const(key0 as i32),
            MvpOp::LocalSet(2),
            MvpOp::Loop(BlockType::Empty),
            MvpOp::LocalGet(2),
            MvpOp::I32Const(1664525),
            MvpOp::I32Mul,
            MvpOp::I32Const(1013904223),
            MvpOp::I32Add,
            MvpOp::LocalTee(2),
            MvpOp::Drop,
            MvpOp::LocalGet(0),
            MvpOp::LocalGet(0),
            MvpOp::I32Load8U(MemArg {
                align: 0,
                offset: 0,
            }),
            MvpOp::LocalGet(2),
            MvpOp::I32Const(16),
            MvpOp::I32ShrU,
            MvpOp::I32Xor,
            MvpOp::I32Store8(MemArg {
                align: 0,
                offset: 0,
            }),
            MvpOp::LocalGet(0),
            MvpOp::I32Const(1),
            MvpOp::I32Add,
            MvpOp::LocalTee(0),
            MvpOp::LocalGet(1),
            MvpOp::I32LtU,
            MvpOp::BrIf(0),
            MvpOp::End,
        ]);
    }

    if !masked_any {
        return;
    }

    // Chain to original start function if present
    if let Some(orig_start) = m.start {
        unmask_ops.push(MvpOp::Call(orig_start));
    }

    let void_ty = FuncType {
        params: vec![],
        results: vec![],
    };
    let void_idx = if let Some(pos) = m.types.iter().position(|t| *t == void_ty) {
        pos as u32
    } else {
        let idx = m.types.len() as u32;
        m.types.push(void_ty);
        idx
    };

    let new_func_idx = m.num_imported_funcs() + m.funcs.len() as u32;
    m.funcs.push(FuncBody {
        type_idx: void_idx,
        local_runs: vec![(3, ValType::I32)],
        ops: unmask_ops,
    });
    m.start = Some(new_func_idx);
}

/// Shuffle export section entry order (exports are looked up by name, never index).
/// 0% runtime cost, breaks export-section byte signatures.
pub fn shuffle_exports(m: &mut ModuleIR, seed: u64) {
    if m.exports.len() < 2 {
        return;
    }
    let mut rng = derive_rng(seed, "structural/shuffle_exports", 0);
    m.exports.shuffle(&mut rng);
}
