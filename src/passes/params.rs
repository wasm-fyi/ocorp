use std::collections::{HashMap, HashSet};
use rand::seq::SliceRandom;
use rand::Rng;

use crate::ir::{ExportKind, FuncType, ModuleIR, MvpOp, ValType};
use crate::rng::derive_rng;

/// Permute parameter order on internal (defined, non-exported, non-elem, non-start)
/// functions with >= 2 parameters.
/// At every direct call site, arguments are safely staged into temporary locals in their
/// original evaluation order and pushed in the permuted order, guaranteeing 100% identical
/// evaluation/trap order (and Cranelift/Turboshaft SSA-elides the temporary locals).
pub fn permute_internal_params(m: &mut ModuleIR, seed: u64) {
    let n_imp = m.num_imported_funcs();
    let mut escaping: HashSet<u32> = HashSet::new();

    for exp in &m.exports {
        if exp.kind == ExportKind::Func {
            escaping.insert(exp.index);
        }
    }
    if let Some(s) = m.start {
        escaping.insert(s);
    }
    for el in &m.elems {
        for &fidx in &el.funcs {
            escaping.insert(fidx);
        }
    }

    let mut rng = derive_rng(seed, "interproc/permute_params", 0);

    // Map func_idx -> (new_pos_of_old_param, old_param_types, new_param_types)
    // where `perm[new_pos] = old_pos`
    let mut permuted: HashMap<u32, (Vec<usize>, Vec<ValType>)> = HashMap::new();

    for def_i in 0..m.funcs.len() {
        let fidx = n_imp + def_i as u32;
        if escaping.contains(&fidx) {
            continue;
        }
        let ft = m.types[m.funcs[def_i].type_idx as usize].clone();
        if ft.params.len() < 2 || ft.params.len() > 16 {
            continue;
        }
        if !rng.gen_bool(0.55) {
            continue;
        }

        let k = ft.params.len();
        let mut perm: Vec<usize> = (0..k).collect();
        perm.shuffle(&mut rng);
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            perm.swap(0, 1);
        }

        let new_params: Vec<ValType> = perm.iter().map(|&old| ft.params[old]).collect();
        let new_ft = FuncType {
            params: new_params,
            results: ft.results.clone(),
        };

        // Reuse an existing matching type or append a new one
        let new_type_idx = if let Some(pos) = m.types.iter().position(|t| *t == new_ft) {
            pos as u32
        } else {
            let idx = m.types.len() as u32;
            m.types.push(new_ft);
            idx
        };

        // Build old_param -> new_param map for rewriting the callee's body
        let mut old_to_new = vec![0u32; k];
        for (new_pos, &old_pos) in perm.iter().enumerate() {
            old_to_new[old_pos] = new_pos as u32;
        }

        let fb = &mut m.funcs[def_i];
        fb.type_idx = new_type_idx;
        for op in &mut fb.ops {
            match op {
                MvpOp::LocalGet(l) | MvpOp::LocalSet(l) | MvpOp::LocalTee(l) => {
                    if (*l as usize) < k {
                        *l = old_to_new[*l as usize];
                    }
                }
                _ => {}
            }
        }

        permuted.insert(fidx, (perm, ft.params));
    }

    if permuted.is_empty() {
        return;
    }

    // Rewrite every direct Call(target) in all defined functions using reusable per-type temp pools
    for def_i in 0..m.funcs.len() {
        let has_matching_call = m.funcs[def_i]
            .ops
            .iter()
            .any(|op| matches!(op, MvpOp::Call(t) if permuted.contains_key(t)));
        if !has_matching_call {
            continue;
        }

        let num_params = m.types[m.funcs[def_i].type_idx as usize].params.len() as u32;
        let fb = &mut m.funcs[def_i];

        // Determine max simultaneous temps needed per ValType across any single call site
        let mut max_need = [0usize; 4];
        for op in &fb.ops {
            if let MvpOp::Call(target) = op {
                if let Some((_, old_params)) = permuted.get(target) {
                    let mut cnt = [0usize; 4];
                    for &ty in old_params {
                        cnt[ty_slot(ty)] += 1;
                    }
                    for s in 0..4 {
                        if cnt[s] > max_need[s] {
                            max_need[s] = cnt[s];
                        }
                    }
                }
            }
        }

        let mut pools: [Vec<u32>; 4] = Default::default();
        let all_tys = [ValType::I32, ValType::I64, ValType::F32, ValType::F64];
        for (s, &ty) in all_tys.iter().enumerate() {
            for _ in 0..max_need[s] {
                let idx = fb.add_local(num_params, ty);
                pools[s].push(idx);
            }
        }

        let old_ops = std::mem::take(&mut fb.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + 32);
        for op in old_ops {
            if let MvpOp::Call(target) = op {
                if let Some((perm, old_params)) = permuted.get(&target) {
                    // Assign a distinct temp local for each old param index
                    let mut used = [0usize; 4];
                    let mut arg_temp = vec![0u32; old_params.len()];
                    for (idx, &ty) in old_params.iter().enumerate() {
                        let s = ty_slot(ty);
                        arg_temp[idx] = pools[s][used[s]];
                        used[s] += 1;
                    }
                    // Pop stack top-to-bottom: last argument is on top of stack
                    for idx in (0..old_params.len()).rev() {
                        new_ops.push(MvpOp::LocalSet(arg_temp[idx]));
                    }
                    // Push in new permuted order: perm[0], perm[1], ...
                    for &old_idx in perm {
                        new_ops.push(MvpOp::LocalGet(arg_temp[old_idx]));
                    }
                    new_ops.push(MvpOp::Call(target));
                    continue;
                }
            }
            new_ops.push(op);
        }
        fb.ops = new_ops;
    }
}

fn ty_slot(ty: ValType) -> usize {
    match ty {
        ValType::I32 => 0,
        ValType::I64 => 1,
        ValType::F32 => 2,
        ValType::F64 => 3,
    }
}
