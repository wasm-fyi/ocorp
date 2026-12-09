use rand::Rng;
use std::collections::{HashMap, HashSet};

use crate::ir::{MemArg, ModuleIR, MvpOp};
use crate::passes::cfg_locals::{find_if_parts, find_matching_end};
use crate::passes::Level;
use crate::rng::derive_rng;

#[derive(Debug, Clone, Default)]
struct Effects {
    reads_locals: HashSet<u32>,
    writes_locals: HashSet<u32>,
    reads_mem: bool,
    writes_mem: bool,
    reads_global: bool,
    writes_global: bool,
    may_trap: bool,
}

impl Effects {
    fn merge(&mut self, other: &Effects) {
        self.reads_locals.extend(&other.reads_locals);
        self.writes_locals.extend(&other.writes_locals);
        self.reads_mem |= other.reads_mem;
        self.writes_mem |= other.writes_mem;
        self.reads_global |= other.reads_global;
        self.writes_global |= other.writes_global;
        self.may_trap |= other.may_trap;
    }

    fn has_side_effect(&self) -> bool {
        !self.writes_locals.is_empty() || self.writes_mem || self.writes_global
    }

    fn is_pure(&self) -> bool {
        !self.may_trap && !self.has_side_effect()
    }
}

fn can_commute(a: &Effects, b: &Effects) -> bool {
    // Trap ordering & trap vs side-effect ordering
    if a.may_trap && (b.may_trap || b.has_side_effect()) {
        return false;
    }
    if b.may_trap && (a.may_trap || a.has_side_effect()) {
        return false;
    }
    // Memory hazards
    if a.writes_mem && (b.reads_mem || b.writes_mem) {
        return false;
    }
    if b.writes_mem && (a.reads_mem || a.writes_mem) {
        return false;
    }
    // Global hazards
    if a.writes_global && (b.reads_global || b.writes_global) {
        return false;
    }
    if b.writes_global && (a.reads_global || a.writes_global) {
        return false;
    }
    // Local RAW / WAR / WAW hazards
    for l in &a.writes_locals {
        if b.reads_locals.contains(l) || b.writes_locals.contains(l) {
            return false;
        }
    }
    for l in &b.writes_locals {
        if a.reads_locals.contains(l) || a.writes_locals.contains(l) {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
struct Expr {
    op: MvpOp,
    args: Vec<Expr>,
    eff: Effects,
}

impl Expr {
    fn leaf(op: MvpOp, eff: Effects) -> Self {
        Self {
            op,
            args: Vec::new(),
            eff,
        }
    }

    fn node(op: MvpOp, args: Vec<Expr>, mut own_eff: Effects) -> Self {
        let mut eff = Effects::default();
        for a in &args {
            eff.merge(&a.eff);
        }
        eff.merge(&own_eff);
        own_eff.reads_locals.clear();
        Self { op, args, eff }
    }

    fn emit(&self, out: &mut Vec<MvpOp>) {
        for a in &self.args {
            a.emit(out);
        }
        out.push(self.op.clone());
    }

    fn is_finite_f32_const(&self) -> bool {
        matches!(self.op, MvpOp::F32Const(bits) if !f32::from_bits(bits).is_nan())
    }

    fn is_finite_f64_const(&self) -> bool {
        matches!(self.op, MvpOp::F64Const(bits) if !f64::from_bits(bits).is_nan())
    }

    fn is_const(&self) -> bool {
        matches!(
            self.op,
            MvpOp::I32Const(_) | MvpOp::I64Const(_) | MvpOp::F32Const(_) | MvpOp::F64Const(_)
        )
    }
}

#[derive(Debug, Clone)]
enum Stmt {
    Effect {
        op: MvpOp,
        args: Vec<Expr>,
        eff: Effects,
    },
    StackVal(Expr),
}

impl Stmt {
    fn eff(&self) -> &Effects {
        match self {
            Stmt::Effect { eff, .. } => eff,
            Stmt::StackVal(e) => &e.eff,
        }
    }
    fn emit(&self, out: &mut Vec<MvpOp>) {
        match self {
            Stmt::Effect { op, args, .. } => {
                for a in args {
                    a.emit(out);
                }
                out.push(op.clone());
            }
            Stmt::StackVal(e) => e.emit(out),
        }
    }
}

pub fn diversify_basic_blocks(m: &mut ModuleIR, seed: u64, level: Level, strict_nan: bool) {
    let func_sigs: Vec<(usize, usize)> = {
        let n_imp = m.num_imported_funcs();
        let total = n_imp as usize + m.funcs.len();
        (0..total)
            .map(|i| {
                let ft = m.func_type(i as u32);
                (ft.params.len(), ft.results.len())
            })
            .collect()
    };
    let type_sigs: Vec<(usize, usize)> = m
        .types
        .iter()
        .map(|ft| (ft.params.len(), ft.results.len()))
        .collect();

    for (fi, fb) in m.funcs.iter_mut().enumerate() {
        let mut rng = derive_rng(seed, "dag/basic_blocks", fi as u32);
        let ops = std::mem::take(&mut fb.ops);
        fb.ops = walk_structured(&ops, 0, &func_sigs, &type_sigs, level, strict_nan, &mut rng);
    }
}

fn walk_structured(
    ops: &[MvpOp],
    loop_depth: u16,
    func_sigs: &[(usize, usize)],
    type_sigs: &[(usize, usize)],
    level: Level,
    strict_nan: bool,
    rng: &mut impl Rng,
) -> Vec<MvpOp> {
    let mut out = Vec::with_capacity(ops.len());
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < ops.len() {
        match &ops[i] {
            MvpOp::Block(bt) => {
                if seg_start < i {
                    process_straight_line(
                        &ops[seg_start..i],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                        &mut out,
                    );
                }
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Block(*bt));
                out.extend(walk_structured(
                    &ops[i + 1..end],
                    loop_depth,
                    func_sigs,
                    type_sigs,
                    level,
                    strict_nan,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
                seg_start = i;
            }
            MvpOp::Loop(bt) => {
                if seg_start < i {
                    process_straight_line(
                        &ops[seg_start..i],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                        &mut out,
                    );
                }
                let end = find_matching_end(ops, i);
                out.push(MvpOp::Loop(*bt));
                out.extend(walk_structured(
                    &ops[i + 1..end],
                    loop_depth + 1,
                    func_sigs,
                    type_sigs,
                    level,
                    strict_nan,
                    rng,
                ));
                out.push(MvpOp::End);
                i = end + 1;
                seg_start = i;
            }
            MvpOp::If(bt) => {
                if seg_start < i {
                    process_straight_line(
                        &ops[seg_start..i],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                        &mut out,
                    );
                }
                let (else_pos, end) = find_if_parts(ops, i);
                out.push(MvpOp::If(*bt));
                if let Some(ep) = else_pos {
                    out.extend(walk_structured(
                        &ops[i + 1..ep],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                    ));
                    out.push(MvpOp::Else);
                    out.extend(walk_structured(
                        &ops[ep + 1..end],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                    ));
                } else {
                    out.extend(walk_structured(
                        &ops[i + 1..end],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                    ));
                }
                out.push(MvpOp::End);
                i = end + 1;
                seg_start = i;
            }
            MvpOp::Br(_)
            | MvpOp::BrIf(_)
            | MvpOp::BrTable { .. }
            | MvpOp::Return
            | MvpOp::Unreachable => {
                if seg_start < i {
                    process_straight_line(
                        &ops[seg_start..i],
                        loop_depth,
                        func_sigs,
                        type_sigs,
                        level,
                        strict_nan,
                        rng,
                        &mut out,
                    );
                }
                out.push(ops[i].clone());
                i += 1;
                seg_start = i;
            }
            _ => {
                i += 1;
            }
        }
    }

    if seg_start < ops.len() {
        process_straight_line(
            &ops[seg_start..],
            loop_depth,
            func_sigs,
            type_sigs,
            level,
            strict_nan,
            rng,
            &mut out,
        );
    }
    out
}

/// Returns `(pops, pushes, own_effects)` for straight-line MVP operators.
fn op_sig(
    op: &MvpOp,
    func_sigs: &[(usize, usize)],
    type_sigs: &[(usize, usize)],
) -> Option<(usize, usize, Effects)> {
    use MvpOp::*;
    let mut e = Effects::default();
    let (pops, pushes) = match op {
        Nop => (0, 0),
        Drop => (1, 0),
        Select => (3, 1),
        LocalGet(l) => {
            e.reads_locals.insert(*l);
            (0, 1)
        }
        LocalSet(l) => {
            e.writes_locals.insert(*l);
            (1, 0)
        }
        LocalTee(l) => {
            e.writes_locals.insert(*l);
            (1, 1)
        }
        GlobalGet(_) => {
            e.reads_global = true;
            (0, 1)
        }
        GlobalSet(_) => {
            e.writes_global = true;
            (1, 0)
        }
        I32Const(_) | I64Const(_) | F32Const(_) | F64Const(_) => (0, 1),
        MemorySize => {
            e.reads_mem = true;
            (0, 1)
        }
        MemoryGrow => {
            e.reads_mem = true;
            e.writes_mem = true;
            (1, 1)
        }
        Call(fidx) => {
            let (p, r) = func_sigs[*fidx as usize];
            e.reads_mem = true;
            e.writes_mem = true;
            e.reads_global = true;
            e.writes_global = true;
            e.may_trap = true;
            (p, r)
        }
        CallIndirect(tidx) => {
            let (p, r) = type_sigs[*tidx as usize];
            e.reads_mem = true;
            e.writes_mem = true;
            e.reads_global = true;
            e.writes_global = true;
            e.may_trap = true;
            (p + 1, r)
        }
        I32Load(_) | I64Load(_) | F32Load(_) | F64Load(_) | I32Load8S(_) | I32Load8U(_)
        | I32Load16S(_) | I32Load16U(_) | I64Load8S(_) | I64Load8U(_) | I64Load16S(_)
        | I64Load16U(_) | I64Load32S(_) | I64Load32U(_) => {
            e.reads_mem = true;
            e.may_trap = true;
            (1, 1)
        }
        I32Store(_) | I64Store(_) | F32Store(_) | F64Store(_) | I32Store8(_) | I32Store16(_)
        | I64Store8(_) | I64Store16(_) | I64Store32(_) => {
            e.writes_mem = true;
            e.may_trap = true;
            (2, 0)
        }
        // Trapping binary ops
        I32DivS | I32DivU | I32RemS | I32RemU | I64DivS | I64DivU | I64RemS | I64RemU => {
            e.may_trap = true;
            (2, 1)
        }
        // Trapping unary conversions
        I32TruncF32S | I32TruncF32U | I32TruncF64S | I32TruncF64U | I64TruncF32S | I64TruncF32U
        | I64TruncF64S | I64TruncF64U => {
            e.may_trap = true;
            (1, 1)
        }
        // Pure unary ops
        I32Eqz | I64Eqz | I32Clz | I32Ctz | I32Popcnt | I64Clz | I64Ctz | I64Popcnt | F32Abs
        | F32Neg | F32Ceil | F32Floor | F32Trunc | F32Nearest | F32Sqrt | F64Abs | F64Neg
        | F64Ceil | F64Floor | F64Trunc | F64Nearest | F64Sqrt | I32WrapI64 | I64ExtendI32S
        | I64ExtendI32U | F32ConvertI32S | F32ConvertI32U | F32ConvertI64S | F32ConvertI64U
        | F32DemoteF64 | F64ConvertI32S | F64ConvertI32U | F64ConvertI64S | F64ConvertI64U
        | F64PromoteF32 | I32ReinterpretF32 | I64ReinterpretF64 | F32ReinterpretI32
        | F64ReinterpretI64 => (1, 1),
        // Pure binary ops
        I32Eq | I32Ne | I32LtS | I32LtU | I32GtS | I32GtU | I32LeS | I32LeU | I32GeS | I32GeU
        | I64Eq | I64Ne | I64LtS | I64LtU | I64GtS | I64GtU | I64LeS | I64LeU | I64GeS | I64GeU
        | F32Eq | F32Ne | F32Lt | F32Gt | F32Le | F32Ge | F64Eq | F64Ne | F64Lt | F64Gt | F64Le
        | F64Ge | I32Add | I32Sub | I32Mul | I32And | I32Or | I32Xor | I32Shl | I32ShrS
        | I32ShrU | I32Rotl | I32Rotr | I64Add | I64Sub | I64Mul | I64And | I64Or | I64Xor
        | I64Shl | I64ShrS | I64ShrU | I64Rotl | I64Rotr | F32Add | F32Sub | F32Mul | F32Div
        | F32Min | F32Max | F32Copysign | F64Add | F64Sub | F64Mul | F64Div | F64Min | F64Max
        | F64Copysign => (2, 1),
        _ => return None,
    };
    Some((pops, pushes, e))
}

#[allow(clippy::too_many_arguments)]
fn process_straight_line(
    ops: &[MvpOp],
    loop_depth: u16,
    func_sigs: &[(usize, usize)],
    type_sigs: &[(usize, usize)],
    level: Level,
    strict_nan: bool,
    rng: &mut impl Rng,
    out: &mut Vec<MvpOp>,
) {
    let mut stack: Vec<Expr> = Vec::new();
    let mut stmts: Vec<Stmt> = Vec::new();

    let flush =
        |stack: &mut Vec<Expr>, stmts: &mut Vec<Stmt>, out: &mut Vec<MvpOp>, rng: &mut _| {
            for expr in stack.drain(..) {
                stmts.push(Stmt::StackVal(expr));
            }
            if !stmts.is_empty() {
                for s in stmts.iter_mut() {
                    match s {
                        Stmt::Effect { args, .. } => {
                            for a in args.iter_mut() {
                                diversify_expr(a, loop_depth, level, strict_nan, rng);
                            }
                        }
                        Stmt::StackVal(e) => diversify_expr(e, loop_depth, level, strict_nan, rng),
                    }
                }
                if level != Level::Safe && loop_depth == 0 {
                    split_proven_mem_offsets(stmts, rng);
                }
                if level != Level::Safe {
                    for s in stmts.iter_mut() {
                        match s {
                            Stmt::Effect { args, .. } => {
                                for a in args.iter_mut() {
                                    obfuscate_constants_and_identities(a, loop_depth, level, rng);
                                }
                            }
                            Stmt::StackVal(e) => {
                                obfuscate_constants_and_identities(e, loop_depth, level, rng);
                            }
                        }
                    }
                }
                if level != Level::Safe && stmts.len() >= 2 && stmts.len() <= 64 {
                    schedule_stmts_kahn(stmts, rng);
                }
                for s in stmts.drain(..) {
                    s.emit(out);
                }
            }
        };

    for op in ops {
        let Some((pops, pushes, own_eff)) = op_sig(op, func_sigs, type_sigs) else {
            flush(&mut stack, &mut stmts, out, rng);
            out.push(op.clone());
            continue;
        };
        if stack.len() < pops {
            // Consumes value from before this straight-line segment: flush & emit verbatim
            flush(&mut stack, &mut stmts, out, rng);
            out.push(op.clone());
            continue;
        }
        let split = stack.len() - pops;
        let args: Vec<Expr> = stack.drain(split..).collect();
        if pushes == 0 {
            let mut eff = Effects::default();
            for a in &args {
                eff.merge(&a.eff);
            }
            eff.merge(&own_eff);
            if stack.is_empty() {
                stmts.push(Stmt::Effect {
                    op: op.clone(),
                    args,
                    eff,
                });
            } else {
                // There are live values underneath on the stack; flush cleanly
                flush(&mut stack, &mut stmts, out, rng);
                let mut tmp = Stmt::Effect {
                    op: op.clone(),
                    args,
                    eff,
                };
                if let Stmt::Effect { args: a, .. } = &mut tmp {
                    for x in a.iter_mut() {
                        diversify_expr(x, loop_depth, level, strict_nan, rng);
                    }
                }
                tmp.emit(out);
            }
        } else if pushes == 1 {
            if args.is_empty() {
                stack.push(Expr::leaf(op.clone(), own_eff));
            } else {
                stack.push(Expr::node(op.clone(), args, own_eff));
            }
        }
    }

    flush(&mut stack, &mut stmts, out, rng);
}

/// Recursively apply sound, zero-cost algebraic & commutative/associative rewrites to an `Expr`.
fn diversify_expr(
    e: &mut Expr,
    loop_depth: u16,
    level: Level,
    strict_nan: bool,
    rng: &mut impl Rng,
) {
    // 1. Recurse into children first
    for a in &mut e.args {
        diversify_expr(a, loop_depth, level, strict_nan, rng);
    }

    // 2. Integer associative re-association: op(op(A, B), C) <-> op(A, op(B, C))
    // Guard against splitting two constants when inside a loop (preserves LICM/constant-fold).
    if is_int_assoc(&e.op) && e.args.len() == 2 && rng.gen_bool(0.45) {
        if e.args[0].op == e.op && e.args[0].args.len() == 2 {
            let can_reassoc = e.args[0].eff.is_pure()
                && e.args[1].eff.is_pure()
                && !(loop_depth > 0
                    && e.args[0].args[0].is_const()
                    && e.args[0].args[1].is_const());
            if can_reassoc {
                let c = e.args.pop().unwrap();
                let mut left = e.args.pop().unwrap();
                let b = left.args.pop().unwrap();
                let a = left.args.pop().unwrap();
                let mut bc_eff = Effects::default();
                bc_eff.merge(&b.eff);
                bc_eff.merge(&c.eff);
                let bc = Expr {
                    op: e.op.clone(),
                    args: vec![b, c],
                    eff: bc_eff,
                };
                e.args = vec![a, bc];
            }
        } else if e.args[1].op == e.op && e.args[1].args.len() == 2 {
            let can_reassoc = e.args[0].eff.is_pure()
                && e.args[1].eff.is_pure()
                && !(loop_depth > 0
                    && e.args[1].args[0].is_const()
                    && e.args[1].args[1].is_const());
            if can_reassoc {
                let mut right = e.args.pop().unwrap();
                let a = e.args.pop().unwrap();
                let c = right.args.pop().unwrap();
                let b = right.args.pop().unwrap();
                let mut ab_eff = Effects::default();
                ab_eff.merge(&a.eff);
                ab_eff.merge(&b.eff);
                let ab = Expr {
                    op: e.op.clone(),
                    args: vec![a, b],
                    eff: ab_eff,
                };
                e.args = vec![ab, c];
            }
        }
    }

    // 3. Constant rotate flip: rotl(x, k) <-> rotr(x, W - (k & (W-1)))
    if e.args.len() == 2 && rng.gen_bool(0.5) {
        match (&e.op, &e.args[1].op) {
            (MvpOp::I32Rotl, MvpOp::I32Const(k)) => {
                let s = (32 - (*k & 31)) & 31;
                e.op = MvpOp::I32Rotr;
                e.args[1].op = MvpOp::I32Const(s);
            }
            (MvpOp::I32Rotr, MvpOp::I32Const(k)) => {
                let s = (32 - (*k & 31)) & 31;
                e.op = MvpOp::I32Rotl;
                e.args[1].op = MvpOp::I32Const(s);
            }
            (MvpOp::I64Rotl, MvpOp::I64Const(k)) => {
                let s = (64 - (*k & 63)) & 63;
                e.op = MvpOp::I64Rotr;
                e.args[1].op = MvpOp::I64Const(s);
            }
            (MvpOp::I64Rotr, MvpOp::I64Const(k)) => {
                let s = (64 - (*k & 63)) & 63;
                e.op = MvpOp::I64Rotl;
                e.args[1].op = MvpOp::I64Const(s);
            }
            _ => {}
        }
    }

    // 4. Additive constant negation: x + c <-> x - (-c)
    if e.args.len() == 2 && rng.gen_bool(0.45) {
        match (&e.op, &e.args[1].op) {
            (MvpOp::I32Add, MvpOp::I32Const(c)) if *c != 0 => {
                e.op = MvpOp::I32Sub;
                e.args[1].op = MvpOp::I32Const(c.wrapping_neg());
            }
            (MvpOp::I32Sub, MvpOp::I32Const(c)) if *c != 0 => {
                e.op = MvpOp::I32Add;
                e.args[1].op = MvpOp::I32Const(c.wrapping_neg());
            }
            (MvpOp::I64Add, MvpOp::I64Const(c)) if *c != 0 => {
                e.op = MvpOp::I64Sub;
                e.args[1].op = MvpOp::I64Const(c.wrapping_neg());
            }
            (MvpOp::I64Sub, MvpOp::I64Const(c)) if *c != 0 => {
                e.op = MvpOp::I64Add;
                e.args[1].op = MvpOp::I64Const(c.wrapping_neg());
            }
            _ => {}
        }
    }

    // 5. Zero-cost strength & equality identities:
    //    - `local.get $x << 1` -> `local.get $x + local.get $x`
    //    - `x * 2^k` <-> `x << k` (strength-reduced back by Cranelift/Turboshaft)
    //    - `i32.eqz(x)` <-> `i32.eq(x, 0)` (and `i64.eqz` <-> `i64.eq(x, 0)`)
    if e.args.len() == 2 && rng.gen_bool(0.45) {
        match (&e.op, &e.args[0].op, &e.args[1].op) {
            (MvpOp::I32Shl, MvpOp::LocalGet(_), MvpOp::I32Const(1)) => {
                let x = e.args[0].clone();
                e.op = MvpOp::I32Add;
                e.args[1] = x;
            }
            (MvpOp::I64Shl, MvpOp::LocalGet(_), MvpOp::I64Const(1)) => {
                let x = e.args[0].clone();
                e.op = MvpOp::I64Add;
                e.args[1] = x;
            }
            (MvpOp::I32Mul, _, MvpOp::I32Const(c)) if *c > 1 && (*c as u32).is_power_of_two() => {
                let k = (*c as u32).trailing_zeros() as i32;
                e.op = MvpOp::I32Shl;
                e.args[1].op = MvpOp::I32Const(k);
            }
            (MvpOp::I32Shl, _, MvpOp::I32Const(k)) if (1..=30).contains(k) => {
                e.op = MvpOp::I32Mul;
                e.args[1].op = MvpOp::I32Const(1i32 << *k);
            }
            (MvpOp::I64Mul, _, MvpOp::I64Const(c)) if *c > 1 && (*c as u64).is_power_of_two() => {
                let k = (*c as u64).trailing_zeros() as i64;
                e.op = MvpOp::I64Shl;
                e.args[1].op = MvpOp::I64Const(k);
            }
            (MvpOp::I64Shl, _, MvpOp::I64Const(k)) if (1..=62).contains(k) => {
                e.op = MvpOp::I64Mul;
                e.args[1].op = MvpOp::I64Const(1i64 << *k);
            }
            (MvpOp::I32Eq, _, MvpOp::I32Const(0)) => {
                let x = e.args.remove(0);
                e.op = MvpOp::I32Eqz;
                e.args = vec![x];
            }
            (MvpOp::I64Eq, _, MvpOp::I64Const(0)) => {
                let x = e.args.remove(0);
                e.op = MvpOp::I64Eqz;
                e.args = vec![x];
            }
            _ => {}
        }
    } else if e.args.len() == 1 && rng.gen_bool(0.45) {
        match &e.op {
            MvpOp::I32Eqz => {
                e.op = MvpOp::I32Eq;
                e.args
                    .push(Expr::leaf(MvpOp::I32Const(0), Effects::default()));
            }
            MvpOp::I64Eqz => {
                e.op = MvpOp::I64Eq;
                e.args
                    .push(Expr::leaf(MvpOp::I64Const(0), Effects::default()));
            }
            _ => {}
        }
    }

    // 6. Commutative operand/subtree swapping (zero staging locals!)
    if e.args.len() == 2 && can_commute(&e.args[0].eff, &e.args[1].eff) && rng.gen_bool(0.5) {
        let do_swap = match &e.op {
            MvpOp::I32Add
            | MvpOp::I32Mul
            | MvpOp::I32And
            | MvpOp::I32Or
            | MvpOp::I32Xor
            | MvpOp::I32Eq
            | MvpOp::I32Ne
            | MvpOp::I64Add
            | MvpOp::I64Mul
            | MvpOp::I64And
            | MvpOp::I64Or
            | MvpOp::I64Xor
            | MvpOp::I64Eq
            | MvpOp::I64Ne
            | MvpOp::F32Eq
            | MvpOp::F32Ne
            | MvpOp::F64Eq
            | MvpOp::F64Ne => true,
            MvpOp::F32Add | MvpOp::F32Mul | MvpOp::F32Min | MvpOp::F32Max => {
                if strict_nan || level == Level::Safe {
                    e.args[0].is_finite_f32_const() || e.args[1].is_finite_f32_const()
                } else {
                    true
                }
            }
            MvpOp::F64Add | MvpOp::F64Mul | MvpOp::F64Min | MvpOp::F64Max => {
                if strict_nan || level == Level::Safe {
                    e.args[0].is_finite_f64_const() || e.args[1].is_finite_f64_const()
                } else {
                    true
                }
            }
            _ => false,
        };
        if do_swap {
            e.args.swap(0, 1);
        }
    }

    // 7. Comparison polarity inversion (100% sound for both ints and floats!)
    if e.args.len() == 2 && can_commute(&e.args[0].eff, &e.args[1].eff) && rng.gen_bool(0.5) {
        if let Some(flipped) = flip_cmp_polarity(&e.op) {
            e.op = flipped;
            e.args.swap(0, 1);
        }
    }

    // 8. `select(v1, v2, c)` -> `select(v2, v1, !c)`
    if matches!(e.op, MvpOp::Select) && e.args.len() == 3 {
        let allow = level != Level::Safe || loop_depth == 0;
        if allow && can_commute(&e.args[0].eff, &e.args[1].eff) && rng.gen_bool(0.5) {
            e.args.swap(0, 1);
            let cond = &mut e.args[2];
            if let Some(neg) = negate_int_cmp_expr(&cond.op) {
                cond.op = neg;
            } else {
                let inner = cond.clone();
                let eff = inner.eff.clone();
                *cond = Expr {
                    op: MvpOp::I32Eqz,
                    args: vec![inner],
                    eff,
                };
            }
        }
    }
}

fn is_int_assoc(op: &MvpOp) -> bool {
    matches!(
        op,
        MvpOp::I32Add
            | MvpOp::I32Mul
            | MvpOp::I32And
            | MvpOp::I32Or
            | MvpOp::I32Xor
            | MvpOp::I64Add
            | MvpOp::I64Mul
            | MvpOp::I64And
            | MvpOp::I64Or
            | MvpOp::I64Xor
    )
}

fn flip_cmp_polarity(op: &MvpOp) -> Option<MvpOp> {
    use MvpOp::*;
    Some(match op {
        I32LtS => I32GtS,
        I32GtS => I32LtS,
        I32LtU => I32GtU,
        I32GtU => I32LtU,
        I32LeS => I32GeS,
        I32GeS => I32LeS,
        I32LeU => I32GeU,
        I32GeU => I32LeU,
        I64LtS => I64GtS,
        I64GtS => I64LtS,
        I64LtU => I64GtU,
        I64GtU => I64LtU,
        I64LeS => I64GeS,
        I64GeS => I64LeS,
        I64LeU => I64GeU,
        I64GeU => I64LeU,
        F32Lt => F32Gt,
        F32Gt => F32Lt,
        F32Le => F32Ge,
        F32Ge => F32Le,
        F64Lt => F64Gt,
        F64Gt => F64Lt,
        F64Le => F64Ge,
        F64Ge => F64Le,
        _ => return None,
    })
}

fn negate_int_cmp_expr(op: &MvpOp) -> Option<MvpOp> {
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

fn memarg_mut(op: &mut MvpOp) -> Option<&mut MemArg> {
    use MvpOp::*;
    match op {
        I32Load(m) | I64Load(m) | F32Load(m) | F64Load(m) | I32Load8S(m) | I32Load8U(m)
        | I32Load16S(m) | I32Load16U(m) | I64Load8S(m) | I64Load8U(m) | I64Load16S(m)
        | I64Load16U(m) | I64Load32S(m) | I64Load32U(m) | I32Store(m) | I64Store(m)
        | F32Store(m) | F64Store(m) | I32Store8(m) | I32Store16(m) | I64Store8(m)
        | I64Store16(m) | I64Store32(m) => Some(m),
        _ => None,
    }
}

/// Dominating-access-proven & constant-pointer Wasm32 address-offset splitting (loop_depth == 0 only).
/// Never introduces 32-bit wraparound or large static offsets past guard-page thresholds.
fn split_proven_mem_offsets(stmts: &mut [Stmt], rng: &mut impl Rng) {
    let mut proven_max_off: HashMap<u32, u32> = HashMap::new();

    fn visit_expr(e: &mut Expr, proven: &mut HashMap<u32, u32>, rng: &mut impl Rng) {
        for a in &mut e.args {
            visit_expr(a, proven, rng);
        }
        // Invalidate any local written by local.tee inside this expr
        if let MvpOp::LocalTee(l) = e.op {
            proven.remove(&l);
        }
        if let Some(m) = memarg_mut(&mut e.op) {
            let k = m.offset;
            if k > 0 && k <= 16384 && !e.args.is_empty() {
                // Case 1: Constant pointer (0 extra instructions, 100% sound if c + d < 2^32)
                if let MvpOp::I32Const(c) = e.args[0].op {
                    let c_u64 = (c as u32) as u64;
                    let max_d = (k as u64).min(u32::MAX as u64 - c_u64) as u32;
                    if max_d >= 1 && rng.gen_bool(0.45) {
                        let d = rng.gen_range(1..=max_d);
                        e.args[0].op = MvpOp::I32Const((c as u32).wrapping_add(d) as i32);
                        m.offset = k - d;
                    }
                } else if let MvpOp::LocalGet(base) = e.args[0].op {
                    // Case 2: Dominating earlier access on the same base local proved base + k_dom < 2^32
                    if let Some(&k_dom) = proven.get(&base) {
                        let max_d = k.min(k_dom);
                        if max_d >= 4 && rng.gen_bool(0.35) {
                            let d = rng.gen_range(1..=max_d);
                            let base_expr = e.args[0].clone();
                            let eff = base_expr.eff.clone();
                            e.args[0] = Expr {
                                op: MvpOp::I32Add,
                                args: vec![
                                    base_expr,
                                    Expr::leaf(MvpOp::I32Const(d as i32), Effects::default()),
                                ],
                                eff,
                            };
                            m.offset = k - d;
                        }
                    }
                    // Record that base + k did not trap (valid for subsequent accesses in this block)
                    proven
                        .entry(base)
                        .and_modify(|v| *v = (*v).max(k))
                        .or_insert(k);
                }
            } else if k == 0 && !e.args.is_empty() {
                if let MvpOp::LocalGet(base) = e.args[0].op {
                    proven.entry(base).or_insert(0);
                }
            }
        }
    }

    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::Effect { op, args, eff } => {
                for a in args.iter_mut() {
                    visit_expr(a, &mut proven_max_off, rng);
                }
                if let Some(m) = memarg_mut(op) {
                    let k = m.offset;
                    if k > 0 && k <= 16384 && !args.is_empty() {
                        if let MvpOp::I32Const(c) = args[0].op {
                            let c_u64 = (c as u32) as u64;
                            let max_d = (k as u64).min(u32::MAX as u64 - c_u64) as u32;
                            if max_d >= 1 && rng.gen_bool(0.45) {
                                let d = rng.gen_range(1..=max_d);
                                args[0].op = MvpOp::I32Const((c as u32).wrapping_add(d) as i32);
                                m.offset = k - d;
                            }
                        } else if let MvpOp::LocalGet(base) = args[0].op {
                            if let Some(&k_dom) = proven_max_off.get(&base) {
                                let max_d = k.min(k_dom);
                                if max_d >= 4 && rng.gen_bool(0.35) {
                                    let d = rng.gen_range(1..=max_d);
                                    let base_expr = args[0].clone();
                                    let beff = base_expr.eff.clone();
                                    args[0] = Expr {
                                        op: MvpOp::I32Add,
                                        args: vec![
                                            base_expr,
                                            Expr::leaf(
                                                MvpOp::I32Const(d as i32),
                                                Effects::default(),
                                            ),
                                        ],
                                        eff: beff,
                                    };
                                    m.offset = k - d;
                                }
                            }
                            proven_max_off
                                .entry(base)
                                .and_modify(|v| *v = (*v).max(k))
                                .or_insert(k);
                        }
                    }
                }
                for l in &eff.writes_locals {
                    proven_max_off.remove(l);
                }
            }
            Stmt::StackVal(e) => {
                visit_expr(e, &mut proven_max_off, rng);
            }
        }
    }
}

/// Seeded Kahn's topological rescheduling over a straight-line basic block's statements.
/// Preserves exact data, local RAW/WAR/WAW, memory, global, trap-chain, and stack-output order.
fn schedule_stmts_kahn(stmts: &mut Vec<Stmt>, rng: &mut impl Rng) {
    let n = stmts.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    let mut last_stack_val: Option<usize> = None;

    for i in 0..n {
        if matches!(stmts[i], Stmt::StackVal(_)) {
            if let Some(prev) = last_stack_val {
                adj[prev].push(i);
                indeg[i] += 1;
            }
            last_stack_val = Some(i);
        }
        for j in (i + 1)..n {
            // Avoid reordering a StackVal ahead of an Effect that might leave stack messy
            // (StackVals must all come after Effects or in exact order relative to other StackVals).
            let must_order = !can_commute(stmts[i].eff(), stmts[j].eff())
                || (matches!(stmts[i], Stmt::Effect { .. })
                    && matches!(stmts[j], Stmt::StackVal(_)));
            if must_order {
                adj[i].push(j);
                indeg[j] += 1;
            }
        }
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);

    while !ready.is_empty() {
        let pick = rng.gen_range(0..ready.len());
        let u = ready.swap_remove(pick);
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push(v);
            }
        }
    }

    if order.len() == n {
        let old = std::mem::take(stmts);
        let mut slots: Vec<Option<Stmt>> = old.into_iter().map(Some).collect();
        *stmts = order
            .into_iter()
            .map(|idx| slots[idx].take().unwrap())
            .collect();
    }
}

/// Compile-time-folded constant materialization obfuscation & cold (`loop_depth == 0`)
/// zero-cost algebraic identity/involution wrapping.
///
/// Cranelift and V8 Turboshaft constant-fold all pure constant trees back into immediate loads
/// and eliminate cold identities/involutions during SSA optimization (0% steady-state overhead).
fn obfuscate_constants_and_identities(
    e: &mut Expr,
    loop_depth: u16,
    level: Level,
    rng: &mut impl Rng,
) {
    for a in &mut e.args {
        obfuscate_constants_and_identities(a, loop_depth, level, rng);
    }

    let aggressive = level == Level::Aggressive;

    // 1. Constant materialization obfuscation
    match e.op {
        MvpOp::I32Const(k) if e.args.is_empty() => {
            let non_trivial = !(-15..=15).contains(&k);
            let prob = if non_trivial {
                if loop_depth == 0 {
                    if aggressive {
                        0.85
                    } else {
                        0.65
                    }
                } else if loop_depth == 1 {
                    if aggressive {
                        0.55
                    } else {
                        0.30
                    }
                } else {
                    0.0
                }
            } else if loop_depth == 0 {
                if aggressive {
                    0.50
                } else {
                    0.25
                }
            } else {
                0.0
            };

            if prob > 0.0 && rng.gen_bool(prob) {
                *e = materialize_i32_const(k, rng);
                return;
            }
        }
        MvpOp::I64Const(k) if e.args.is_empty() => {
            let non_trivial = !(-15..=15).contains(&k);
            let prob = if non_trivial {
                if loop_depth == 0 {
                    if aggressive {
                        0.85
                    } else {
                        0.65
                    }
                } else if loop_depth == 1 {
                    if aggressive {
                        0.55
                    } else {
                        0.30
                    }
                } else {
                    0.0
                }
            } else if loop_depth == 0 {
                if aggressive {
                    0.50
                } else {
                    0.25
                }
            } else {
                0.0
            };

            if prob > 0.0 && rng.gen_bool(prob) {
                *e = materialize_i64_const(k, rng);
                return;
            }
        }
        MvpOp::F32Const(bits)
            if e.args.is_empty() && aggressive && loop_depth == 0 && rng.gen_bool(0.65) =>
        {
            let inner = materialize_i32_const(bits as i32, rng);
            *e = Expr::node(MvpOp::F32ReinterpretI32, vec![inner], Effects::default());
            return;
        }
        MvpOp::F64Const(bits)
            if e.args.is_empty() && aggressive && loop_depth == 0 && rng.gen_bool(0.65) =>
        {
            let inner = materialize_i64_const(bits as i64, rng);
            *e = Expr::node(MvpOp::F64ReinterpretI64, vec![inner], Effects::default());
            return;
        }
        _ => {}
    }

    // 2. Cold (loop_depth == 0) zero-cost algebraic identity / involution wrapping
    if loop_depth == 0 && e.eff.is_pure() {
        let prob = if aggressive { 0.30 } else { 0.12 };
        if is_i32_producing_op(&e.op) && rng.gen_bool(prob) {
            let inner = e.clone();
            *e = wrap_i32_identity(inner, rng);
        } else if is_i64_producing_op(&e.op) && rng.gen_bool(prob) {
            let inner = e.clone();
            *e = wrap_i64_identity(inner, rng);
        }
    }
}

fn materialize_i32_const(k: i32, rng: &mut impl Rng) -> Expr {
    match rng.gen_range(0..4u8) {
        0 => {
            let m: i32 = rng.gen();
            Expr::node(
                MvpOp::I32Xor,
                vec![
                    Expr::leaf(MvpOp::I32Const(k ^ m), Effects::default()),
                    Expr::leaf(MvpOp::I32Const(m), Effects::default()),
                ],
                Effects::default(),
            )
        }
        1 => {
            let d: i32 = rng.gen();
            Expr::node(
                MvpOp::I32Add,
                vec![
                    Expr::leaf(MvpOp::I32Const(k.wrapping_sub(d)), Effects::default()),
                    Expr::leaf(MvpOp::I32Const(d), Effects::default()),
                ],
                Effects::default(),
            )
        }
        2 => {
            let d: i32 = rng.gen();
            Expr::node(
                MvpOp::I32Sub,
                vec![
                    Expr::leaf(MvpOp::I32Const(k.wrapping_add(d)), Effects::default()),
                    Expr::leaf(MvpOp::I32Const(d), Effects::default()),
                ],
                Effects::default(),
            )
        }
        _ => {
            let r: u32 = rng.gen_range(1..32);
            Expr::node(
                MvpOp::I32Rotl,
                vec![
                    Expr::leaf(
                        MvpOp::I32Const((k as u32).rotate_right(r) as i32),
                        Effects::default(),
                    ),
                    Expr::leaf(MvpOp::I32Const(r as i32), Effects::default()),
                ],
                Effects::default(),
            )
        }
    }
}

fn materialize_i64_const(k: i64, rng: &mut impl Rng) -> Expr {
    match rng.gen_range(0..4u8) {
        0 => {
            let m: i64 = rng.gen();
            Expr::node(
                MvpOp::I64Xor,
                vec![
                    Expr::leaf(MvpOp::I64Const(k ^ m), Effects::default()),
                    Expr::leaf(MvpOp::I64Const(m), Effects::default()),
                ],
                Effects::default(),
            )
        }
        1 => {
            let d: i64 = rng.gen();
            Expr::node(
                MvpOp::I64Add,
                vec![
                    Expr::leaf(MvpOp::I64Const(k.wrapping_sub(d)), Effects::default()),
                    Expr::leaf(MvpOp::I64Const(d), Effects::default()),
                ],
                Effects::default(),
            )
        }
        2 => {
            let d: i64 = rng.gen();
            Expr::node(
                MvpOp::I64Sub,
                vec![
                    Expr::leaf(MvpOp::I64Const(k.wrapping_add(d)), Effects::default()),
                    Expr::leaf(MvpOp::I64Const(d), Effects::default()),
                ],
                Effects::default(),
            )
        }
        _ => {
            let r: u32 = rng.gen_range(1..64);
            Expr::node(
                MvpOp::I64Rotl,
                vec![
                    Expr::leaf(
                        MvpOp::I64Const((k as u64).rotate_right(r) as i64),
                        Effects::default(),
                    ),
                    Expr::leaf(MvpOp::I64Const(r as i64), Effects::default()),
                ],
                Effects::default(),
            )
        }
    }
}

fn is_i32_producing_op(op: &MvpOp) -> bool {
    matches!(
        op,
        MvpOp::I32Add
            | MvpOp::I32Sub
            | MvpOp::I32Mul
            | MvpOp::I32And
            | MvpOp::I32Or
            | MvpOp::I32Xor
            | MvpOp::I32Shl
            | MvpOp::I32ShrS
            | MvpOp::I32ShrU
            | MvpOp::I32Rotl
            | MvpOp::I32Rotr
            | MvpOp::I32Clz
            | MvpOp::I32Ctz
            | MvpOp::I32Popcnt
            | MvpOp::I32WrapI64
    )
}

fn is_i64_producing_op(op: &MvpOp) -> bool {
    matches!(
        op,
        MvpOp::I64Add
            | MvpOp::I64Sub
            | MvpOp::I64Mul
            | MvpOp::I64And
            | MvpOp::I64Or
            | MvpOp::I64Xor
            | MvpOp::I64Shl
            | MvpOp::I64ShrS
            | MvpOp::I64ShrU
            | MvpOp::I64Rotl
            | MvpOp::I64Rotr
            | MvpOp::I64Clz
            | MvpOp::I64Ctz
            | MvpOp::I64Popcnt
            | MvpOp::I64ExtendI32S
            | MvpOp::I64ExtendI32U
    )
}

fn wrap_i32_identity(inner: Expr, rng: &mut impl Rng) -> Expr {
    match rng.gen_range(0..4u8) {
        0 => {
            let m: i32 = rng.gen();
            let first = Expr::node(
                MvpOp::I32Xor,
                vec![inner, Expr::leaf(MvpOp::I32Const(m), Effects::default())],
                Effects::default(),
            );
            Expr::node(
                MvpOp::I32Xor,
                vec![first, Expr::leaf(MvpOp::I32Const(m), Effects::default())],
                Effects::default(),
            )
        }
        1 => {
            let d: i32 = rng.gen();
            let first = Expr::node(
                MvpOp::I32Add,
                vec![inner, Expr::leaf(MvpOp::I32Const(d), Effects::default())],
                Effects::default(),
            );
            Expr::node(
                MvpOp::I32Sub,
                vec![first, Expr::leaf(MvpOp::I32Const(d), Effects::default())],
                Effects::default(),
            )
        }
        2 => Expr::node(
            MvpOp::I32Or,
            vec![inner, Expr::leaf(MvpOp::I32Const(0), Effects::default())],
            Effects::default(),
        ),
        _ => Expr::node(
            MvpOp::I32And,
            vec![inner, Expr::leaf(MvpOp::I32Const(-1), Effects::default())],
            Effects::default(),
        ),
    }
}

fn wrap_i64_identity(inner: Expr, rng: &mut impl Rng) -> Expr {
    match rng.gen_range(0..4u8) {
        0 => {
            let m: i64 = rng.gen();
            let first = Expr::node(
                MvpOp::I64Xor,
                vec![inner, Expr::leaf(MvpOp::I64Const(m), Effects::default())],
                Effects::default(),
            );
            Expr::node(
                MvpOp::I64Xor,
                vec![first, Expr::leaf(MvpOp::I64Const(m), Effects::default())],
                Effects::default(),
            )
        }
        1 => {
            let d: i64 = rng.gen();
            let first = Expr::node(
                MvpOp::I64Add,
                vec![inner, Expr::leaf(MvpOp::I64Const(d), Effects::default())],
                Effects::default(),
            );
            Expr::node(
                MvpOp::I64Sub,
                vec![first, Expr::leaf(MvpOp::I64Const(d), Effects::default())],
                Effects::default(),
            )
        }
        2 => Expr::node(
            MvpOp::I64Or,
            vec![inner, Expr::leaf(MvpOp::I64Const(0), Effects::default())],
            Effects::default(),
        ),
        _ => Expr::node(
            MvpOp::I64And,
            vec![inner, Expr::leaf(MvpOp::I64Const(-1), Effects::default())],
            Effects::default(),
        ),
    }
}
