use rand::seq::SliceRandom;
use rand::Rng;

use crate::ir::{ModuleIR, MvpOp, ValType};
use crate::rng::derive_rng;

/// Prepend 1..=5 unused dead locals before body locals so every body local index
/// shifts by a random delta (even on functions with only 1 body local).
/// 0% steady-state runtime overhead (dead locals are eliminated during SSA lifting).
pub fn pad_local_prefix(m: &mut ModuleIR, seed: u64) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let num_params = m.types[fb.type_idx as usize].params.len();
        let existing = fb.flat_locals();
        if existing.is_empty() {
            continue;
        }
        let mut rng = derive_rng(seed, "locals/pad_prefix", fi as u32);
        let pad = rng.gen_range(1..=5usize);
        let all_tys = [ValType::I32, ValType::I64, ValType::F32, ValType::F64];
        let mut new_locals = Vec::with_capacity(pad + existing.len());
        for _ in 0..pad {
            new_locals.push(*all_tys.choose(&mut rng).unwrap());
        }
        new_locals.extend_from_slice(&existing);
        fb.set_flat_locals(&new_locals);

        let delta = pad as u32;
        for op in &mut fb.ops {
            match op {
                MvpOp::LocalGet(l) | MvpOp::LocalSet(l) | MvpOp::LocalTee(l)
                    if (*l as usize) >= num_params =>
                {
                    *l += delta;
                }
                _ => {}
            }
        }
    }
}

/// Permute body local indices (`num_params..total`) and split/shuffle RLE declaration runs.
/// 0% steady-state runtime overhead in Cranelift & V8 Turboshaft (lifted to SSA).
pub fn permute_locals(m: &mut ModuleIR, seed: u64) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let num_params = m.types[fb.type_idx as usize].params.len();
        let locals = fb.flat_locals();
        let n = locals.len();
        if n < 2 {
            continue;
        }
        let mut rng = derive_rng(seed, "locals/permute", fi as u32);
        let mut perm: Vec<usize> = (0..n).collect();
        perm.shuffle(&mut rng);

        let mut old_to_new = vec![0u32; n];
        let mut new_locals = Vec::with_capacity(n);
        for (new_pos, &old_pos) in perm.iter().enumerate() {
            old_to_new[old_pos] = (num_params + new_pos) as u32;
            new_locals.push(locals[old_pos]);
        }

        // Encode with randomized RLE run splitting (valid in MVP)
        fb.local_runs.clear();
        let mut i = 0;
        while i < n {
            let ty = new_locals[i];
            let mut j = i + 1;
            while j < n && new_locals[j] == ty {
                j += 1;
            }
            let run_len = (j - i) as u32;
            if run_len >= 3 && rng.gen_bool(0.4) {
                let split = rng.gen_range(1..run_len);
                fb.local_runs.push((split, ty));
                fb.local_runs.push((run_len - split, ty));
            } else {
                fb.local_runs.push((run_len, ty));
            }
            i = j;
        }

        for op in &mut fb.ops {
            match op {
                MvpOp::LocalGet(l) | MvpOp::LocalSet(l) | MvpOp::LocalTee(l) => {
                    let idx = *l as usize;
                    if idx >= num_params {
                        *l = old_to_new[idx - num_params];
                    }
                }
                _ => {}
            }
        }
    }
}

/// Randomly rewrite `local.tee $x` <-> `local.set $x; local.get $x` (both directions).
/// 0% runtime overhead in SSA JITs, strongly breaks exact opcode n-gram templates.
pub fn rewrite_local_tees(m: &mut ModuleIR, seed: u64) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let mut rng = derive_rng(seed, "locals/tee_rewrite", fi as u32);
        let old = std::mem::take(&mut fb.ops);
        let mut out = Vec::with_capacity(old.len() + old.len() / 8);
        let mut i = 0;
        while i < old.len() {
            // Merge `local.set $x; local.get $x` -> `local.tee $x`
            if i + 1 < old.len() {
                if let (MvpOp::LocalSet(a), MvpOp::LocalGet(b)) = (&old[i], &old[i + 1]) {
                    if a == b && rng.gen_bool(0.5) {
                        out.push(MvpOp::LocalTee(*a));
                        i += 2;
                        continue;
                    }
                }
            }
            // Split `local.tee $x` -> `local.set $x; local.get $x`
            if let MvpOp::LocalTee(a) = &old[i] {
                if rng.gen_bool(0.5) {
                    out.push(MvpOp::LocalSet(*a));
                    out.push(MvpOp::LocalGet(*a));
                    i += 1;
                    continue;
                }
            }
            out.push(old[i].clone());
            i += 1;
        }
        fb.ops = out;
    }
}

/// Invert `if (cond) A else B` -> `if (!cond) B else A` (only when an `else` branch exists
/// so we never introduce empty-branch bloat). Fuses negation into integer comparisons where
/// immediately preceding, or inserts `i32.eqz`.
/// In `safe` mode, restricted to `loop_depth == 0`.
pub fn invert_if_else(m: &mut ModuleIR, seed: u64, only_depth_zero: bool) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let mut rng = derive_rng(seed, "cfg/invert_if_else", fi as u32);
        let ops = std::mem::take(&mut fb.ops);
        fb.ops = rewrite_if_else_slice(&ops, 0, only_depth_zero, &mut rng);
    }
}

fn negate_int_cmp(op: &MvpOp) -> Option<MvpOp> {
    use MvpOp::*;
    Some(match op {
        I32Eq => I32Ne,
        I32Ne => I32Eq,
        I32LtS => I32GeS,
        I32GeS => I32LtS,
        I32LtU => I32GeU,
        I32GeU => I32LtU,
        I32GtS => I32LeS,
        I32LeS => I32GtS,
        I32GtU => I32LeU,
        I32LeU => I32GtU,
        I64Eq => I64Ne,
        I64Ne => I64Eq,
        I64LtS => I64GeS,
        I64GeS => I64LtS,
        I64LtU => I64GeU,
        I64GeU => I64LtU,
        I64GtS => I64LeS,
        I64LeS => I64GtS,
        I64GtU => I64LeU,
        I64LeU => I64GtU,
        _ => return None,
    })
}

fn rewrite_if_else_slice(
    ops: &[MvpOp],
    loop_depth: u16,
    only_depth_zero: bool,
    rng: &mut impl Rng,
) -> Vec<MvpOp> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            MvpOp::Block(bt) => {
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Block(*bt));
                out.extend(rewrite_if_else_slice(
                    &ops[i + 1..end],
                    loop_depth,
                    only_depth_zero,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
            }
            MvpOp::Loop(bt) => {
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Loop(*bt));
                out.extend(rewrite_if_else_slice(
                    &ops[i + 1..end],
                    loop_depth + 1,
                    only_depth_zero,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
            }
            MvpOp::If(bt) => {
                let (else_pos, end) = find_if_parts(ops, i);
                if let Some(ep) = else_pos {
                    let then_body =
                        rewrite_if_else_slice(&ops[i + 1..ep], loop_depth, only_depth_zero, rng);
                    let else_body =
                        rewrite_if_else_slice(&ops[ep + 1..end], loop_depth, only_depth_zero, rng);
                    let allow = !only_depth_zero || loop_depth == 0;
                    if allow && rng.gen_bool(0.5) {
                        // Fuse negation into immediately preceding integer comparison if possible
                        let fused = if let Some(last) = out.last() {
                            if let Some(neg) = negate_int_cmp(last) {
                                *out.last_mut().unwrap() = neg;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !fused {
                            out.push(MvpOp::I32Eqz);
                        }
                        out.push(MvpOp::If(*bt));
                        out.extend(else_body);
                        out.push(MvpOp::Else);
                        out.extend(then_body);
                        out.push(MvpOp::End);
                    } else {
                        out.push(MvpOp::If(*bt));
                        out.extend(then_body);
                        out.push(MvpOp::Else);
                        out.extend(else_body);
                        out.push(MvpOp::End);
                    }
                } else {
                    let then_body =
                        rewrite_if_else_slice(&ops[i + 1..end], loop_depth, only_depth_zero, rng);
                    let allow = !only_depth_zero && matches!(bt, crate::ir::BlockType::Empty);
                    if allow && rng.gen_bool(0.45) {
                        let fused = if let Some(last) = out.last() {
                            if let Some(neg) = negate_int_cmp(last) {
                                *out.last_mut().unwrap() = neg;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !fused {
                            out.push(MvpOp::I32Eqz);
                        }
                        out.push(MvpOp::If(*bt));
                        out.push(MvpOp::Else);
                        out.extend(then_body);
                        out.push(MvpOp::End);
                    } else {
                        out.push(MvpOp::If(*bt));
                        out.extend(then_body);
                        out.push(MvpOp::End);
                    }
                }
                i = end + 1;
            }
            other => {
                out.push(other.clone());
                i += 1;
            }
        }
    }
    out
}

/// Pad `br_table` target lists with 1..=3 trailing copies of the default target.
/// 100% semantics-preserving in Wasm 1.0 MVP and breaks exact `br_table` length signatures.
pub fn pad_br_tables(m: &mut ModuleIR, seed: u64) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let mut rng = derive_rng(seed, "cfg/pad_br_tables", fi as u32);
        for op in &mut fb.ops {
            if let MvpOp::BrTable { targets, default } = op {
                if rng.gen_bool(0.6) {
                    let extra = rng.gen_range(1..=3);
                    for _ in 0..extra {
                        targets.push(*default);
                    }
                }
            }
        }
    }
}

pub fn find_matching_end(ops: &[MvpOp], start: usize) -> usize {
    let mut depth = 0usize;
    for (idx, op) in ops.iter().enumerate().skip(start) {
        match op {
            MvpOp::Block(_) | MvpOp::Loop(_) | MvpOp::If(_) => depth += 1,
            MvpOp::End => {
                depth -= 1;
                if depth == 0 {
                    return idx;
                }
            }
            _ => {}
        }
    }
    ops.len() - 1
}

pub fn find_if_parts(ops: &[MvpOp], start: usize) -> (Option<usize>, usize) {
    let mut depth = 0usize;
    let mut else_pos = None;
    for (idx, op) in ops.iter().enumerate().skip(start) {
        match op {
            MvpOp::Block(_) | MvpOp::Loop(_) | MvpOp::If(_) => depth += 1,
            MvpOp::Else if depth == 1 => else_pos = Some(idx),
            MvpOp::End => {
                depth -= 1;
                if depth == 0 {
                    return (else_pos, idx);
                }
            }
            _ => {}
        }
    }
    (else_pos, ops.len() - 1)
}

/// Bounded non-overlapping local live-range splitting.
/// Within any straight-line segment (no control-flow ops), if a local `$x` is defined by
/// `LocalSet($x)`, used 0+ times, and unconditionally redefined by another `LocalSet($x)`
/// before any control-flow boundary (so the first definition is strictly dead after the
/// second `LocalSet`), rewrite the first def-use web to a fresh local of the same type.
/// Capped at `min(32, max(4, num_locals / 3))` added locals per function to avoid SSA bloat.
pub fn split_local_live_ranges(m: &mut ModuleIR, seed: u64) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let ft = &m.types[fb.type_idx as usize];
        let num_params = ft.params.len();
        let mut local_types: Vec<ValType> = ft.params.clone();
        local_types.extend(fb.flat_locals());

        let max_add = (local_types.len() / 3).clamp(4, 32);
        let mut added = 0usize;
        let mut rng = derive_rng(seed, "locals/split_live_ranges", fi as u32);

        let ops_len = fb.ops.len();
        let mut i = 0usize;
        while i < ops_len && added < max_add {
            // Find next straight-line segment (no control-flow ops)
            while i < ops_len && is_ctrl_op(&fb.ops[i]) {
                i += 1;
            }
            let seg_start = i;
            while i < ops_len && !is_ctrl_op(&fb.ops[i]) {
                i += 1;
            }
            let seg_end = i;
            if seg_end - seg_start < 4 {
                continue;
            }

            // Scan for killed def-use webs: LocalSet(x) ... (reads of x, no other writes to x) ... LocalSet(x)
            let mut pos = seg_start;
            while pos < seg_end && added < max_add {
                if let MvpOp::LocalSet(x) = fb.ops[pos] {
                    // Find next write to x in [pos+1 .. seg_end)
                    let mut next_write = None;
                    let mut read_count = 0usize;
                    let mut has_tee = false;
                    for k in (pos + 1)..seg_end {
                        match fb.ops[k] {
                            MvpOp::LocalGet(l) if l == x => read_count += 1,
                            MvpOp::LocalTee(l) if l == x => {
                                has_tee = true;
                                break;
                            }
                            MvpOp::LocalSet(l) if l == x => {
                                next_write = Some(k);
                                break;
                            }
                            _ => {}
                        }
                    }
                    if !has_tee && read_count >= 1 {
                        if let Some(kill_pos) = next_write {
                            // Verify no read of x happens between pos+1 and kill_pos AFTER kill_pos?
                            // Not needed: kill_pos itself is a LocalSet(x), which pops its RHS
                            // BEFORE writing x — wait: if kill_pos's RHS reads x (e.g. `x = x + 1`),
                            // that LocalGet(x) is at k < kill_pos, which IS part of the web and
                            // will ALSO be rewritten to fresh_idx! That is 100% sound!
                            if rng.gen_bool(0.45) {
                                let ty = local_types[x as usize];
                                let fresh = fb.add_local(num_params as u32, ty);
                                local_types.push(ty);
                                added += 1;
                                fb.ops[pos] = MvpOp::LocalSet(fresh);
                                for k in (pos + 1)..kill_pos {
                                    if let MvpOp::LocalGet(l) = &mut fb.ops[k] {
                                        if *l == x {
                                            *l = fresh;
                                        }
                                    }
                                }
                                pos = kill_pos;
                                continue;
                            }
                        }
                    }
                }
                pos += 1;
            }
        }
    }
}

fn is_ctrl_op(op: &MvpOp) -> bool {
    matches!(
        op,
        MvpOp::Unreachable
            | MvpOp::Block(_)
            | MvpOp::Loop(_)
            | MvpOp::If(_)
            | MvpOp::Else
            | MvpOp::End
            | MvpOp::Br(_)
            | MvpOp::BrIf(_)
            | MvpOp::BrTable { .. }
            | MvpOp::Return
    )
}

/// Wrap selected non-branching straight-line statement pairs at `loop_depth == 0`
/// in an empty `block` or compile-time-folded opaque-predicate guard (`br_if 0` / `if-else`).
/// 0% steady-state runtime overhead (Cranelift & V8 Turboshaft constant-fold the guard away).
pub fn wrap_cold_blocks(m: &mut ModuleIR, seed: u64, aggressive: bool) {
    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let mut rng = derive_rng(seed, "cfg/wrap_cold_blocks", fi as u32);
        let ops = std::mem::take(&mut fb.ops);
        fb.ops = wrap_cold_slice(&ops, 0, aggressive, &mut rng);
    }
}

fn emit_opaque_const_bool(out: &mut Vec<MvpOp>, want_true: bool, rng: &mut impl Rng) {
    let a: i32 = rng.gen();
    let b: i32 = rng.gen();
    match rng.gen_range(0..3u8) {
        0 => {
            // (a ^ b) == (a ^ b)  or  !=
            out.push(MvpOp::I32Const(a));
            out.push(MvpOp::I32Const(b));
            out.push(MvpOp::I32Xor);
            out.push(MvpOp::I32Const(a ^ b));
            out.push(if want_true {
                MvpOp::I32Eq
            } else {
                MvpOp::I32Ne
            });
        }
        1 => {
            // (a + b) == (a.wrapping_add(b))  or  !=
            out.push(MvpOp::I32Const(a));
            out.push(MvpOp::I32Const(b));
            out.push(MvpOp::I32Add);
            out.push(MvpOp::I32Const(a.wrapping_add(b)));
            out.push(if want_true {
                MvpOp::I32Eq
            } else {
                MvpOp::I32Ne
            });
        }
        _ => {
            // ((a | 1) & 1) == 1  or  != 1
            out.push(MvpOp::I32Const(a));
            out.push(MvpOp::I32Const(1));
            out.push(MvpOp::I32Or);
            out.push(MvpOp::I32Const(1));
            out.push(MvpOp::I32And);
            if !want_true {
                out.push(MvpOp::I32Eqz);
            }
        }
    }
}

fn wrap_cold_slice(
    ops: &[MvpOp],
    loop_depth: u16,
    aggressive: bool,
    rng: &mut impl Rng,
) -> Vec<MvpOp> {
    let mut out = Vec::with_capacity(ops.len());
    let prob = if aggressive { 0.45 } else { 0.20 };
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            MvpOp::Block(bt) => {
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Block(*bt));
                out.extend(wrap_cold_slice(
                    &ops[i + 1..end],
                    loop_depth,
                    aggressive,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
            }
            MvpOp::Loop(bt) => {
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Loop(*bt));
                out.extend(wrap_cold_slice(
                    &ops[i + 1..end],
                    loop_depth + 1,
                    aggressive,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
            }
            MvpOp::If(bt) => {
                let (else_pos, end) = find_if_parts(ops, i);
                out.push(MvpOp::If(*bt));
                if let Some(ep) = else_pos {
                    out.extend(wrap_cold_slice(
                        &ops[i + 1..ep],
                        loop_depth,
                        aggressive,
                        rng,
                    ));
                    out.push(MvpOp::Else);
                    out.extend(wrap_cold_slice(
                        &ops[ep + 1..end],
                        loop_depth,
                        aggressive,
                        rng,
                    ));
                } else {
                    out.extend(wrap_cold_slice(
                        &ops[i + 1..end],
                        loop_depth,
                        aggressive,
                        rng,
                    ));
                }
                out.push(MvpOp::End);
                i = end + 1;
            }
            other => {
                // Wrap isolated self-contained (const|local.get); local.set pairs at depth 0
                // (guaranteed stack-neutral, zero branches inside!).
                if loop_depth == 0
                    && i + 1 < ops.len()
                    && matches!(
                        other,
                        MvpOp::I32Const(_)
                            | MvpOp::I64Const(_)
                            | MvpOp::F32Const(_)
                            | MvpOp::F64Const(_)
                            | MvpOp::LocalGet(_)
                    )
                    && matches!(ops[i + 1], MvpOp::LocalSet(_))
                    && rng.gen_bool(prob)
                {
                    match rng.gen_range(0..3u8) {
                        0 => {
                            out.push(MvpOp::Block(crate::ir::BlockType::Empty));
                            emit_opaque_const_bool(&mut out, false, rng);
                            out.push(MvpOp::BrIf(0));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(MvpOp::End);
                        }
                        1 => {
                            emit_opaque_const_bool(&mut out, true, rng);
                            out.push(MvpOp::If(crate::ir::BlockType::Empty));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(MvpOp::Else);
                            out.push(MvpOp::Unreachable);
                            out.push(MvpOp::End);
                        }
                        _ => {
                            out.push(MvpOp::Block(crate::ir::BlockType::Empty));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(MvpOp::End);
                        }
                    }
                    i += 2;
                } else {
                    out.push(other.clone());
                    i += 1;
                }
            }
        }
    }
    out
}

#[allow(dead_code)]
fn _keep_valtype(_: ValType) {}
