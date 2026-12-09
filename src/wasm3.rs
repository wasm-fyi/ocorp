//! Full WebAssembly 2.0 & 3.0 bytecode diversification pipeline built atop
//! `wasmparser` + `wasm_encoder::reencode::Reencode`.
//!
//! Preserves every Wasm 2.0 and 3.0 section and opcode losslessly (SIMD, relaxed-SIMD,
//! bulk-memory, sign-ext, saturating-fptoint, multi-value, reference-types, tail-call,
//! extended-const, multi-memory, memory64, exceptions, GC structs/arrays/i31/rec-groups)
//! while applying sound, performance-neutral structural, local, CFG, scalar+SIMD algebraic,
//! and legal-width LEB128 diversification passes.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;

use anyhow::{anyhow, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use wasm_encoder as enc;
use wasm_encoder::reencode::{self, Reencode};
use wasmparser as wp;

use crate::metrics::Metrics;
use crate::passes::{Config, Level};
use crate::rng::derive_rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmVersion {
    Auto,
    V1,
    V2,
    V3,
}

impl WasmVersion {
    pub fn features(self) -> wp::WasmFeatures {
        match self {
            Self::V1 => wp::WasmFeatures::WASM1,
            Self::V2 => wp::WasmFeatures::WASM2,
            Self::V3 | Self::Auto => wp::WasmFeatures::WASM3,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::V1 => "1.0",
            Self::V2 => "2.0",
            Self::V3 => "3.0",
        }
    }
}

pub fn validate_version(bytes: &[u8], ver: WasmVersion) -> Result<()> {
    let mut validator = wp::Validator::new_with_features(ver.features());
    validator
        .validate_all(bytes)
        .map_err(|e| anyhow!("Wasm {} validation failed: {e}", ver.as_str()))?;
    Ok(())
}

/// Detect the lowest WebAssembly spec version (1.0, 2.0, or 3.0) that validates `bytes`.
pub fn detect_version(bytes: &[u8]) -> Result<WasmVersion> {
    if validate_version(bytes, WasmVersion::V1).is_ok() {
        return Ok(WasmVersion::V1);
    }
    if validate_version(bytes, WasmVersion::V2).is_ok() {
        return Ok(WasmVersion::V2);
    }
    validate_version(bytes, WasmVersion::V3)?;
    Ok(WasmVersion::V3)
}

struct ModuleAnalysis {
    num_imported_funcs: u32,
    num_defined_funcs: u32,
    num_imported_globals: u32,
    num_defined_globals: u32,
    /// Number of parameters for each defined function (indexed by defined func idx).
    def_func_num_params: Vec<u32>,
    /// True if it is safe to permute defined globals (no global init expr reads a defined global).
    can_permute_globals: bool,
    /// True if the module contains a DataCountSection (bulk-memory `memory.init`/`data.drop`).
    has_data_count: bool,
}

fn analyze_module(bytes: &[u8]) -> Result<ModuleAnalysis> {
    let mut type_param_counts: Vec<u32> = Vec::new();
    let mut num_imported_funcs = 0u32;
    let mut num_imported_globals = 0u32;
    let mut def_func_types: Vec<u32> = Vec::new();
    let mut num_defined_globals = 0u32;
    let mut global_init_refs_defined = false;
    let mut has_data_count = false;

    for payload in wp::Parser::new(0).parse_all(bytes) {
        match payload? {
            wp::Payload::TypeSection(reader) => {
                for rec in reader {
                    for sub in rec?.into_types() {
                        match &sub.composite_type.inner {
                            wp::CompositeInnerType::Func(ft) => {
                                type_param_counts.push(ft.params().len() as u32);
                            }
                            _ => type_param_counts.push(0),
                        }
                    }
                }
            }
            wp::Payload::ImportSection(reader) => {
                for imp in reader.into_imports() {
                    let imp = imp?;
                    match imp.ty {
                        wp::TypeRef::Func(_) | wp::TypeRef::FuncExact(_) => {
                            num_imported_funcs += 1;
                        }
                        wp::TypeRef::Global(_) => num_imported_globals += 1,
                        _ => {}
                    }
                }
            }
            wp::Payload::FunctionSection(reader) => {
                for ty in reader {
                    def_func_types.push(ty?);
                }
            }
            wp::Payload::GlobalSection(reader) => {
                for g in reader {
                    let g = g?;
                    num_defined_globals += 1;
                    let mut ops = g.init_expr.get_operators_reader();
                    while !ops.eof() {
                        if let wp::Operator::GlobalGet { global_index } = ops.read()? {
                            if global_index >= num_imported_globals {
                                global_init_refs_defined = true;
                            }
                        }
                    }
                }
            }
            wp::Payload::DataCountSection { .. } => {
                has_data_count = true;
            }
            _ => {}
        }
    }

    let def_func_num_params = def_func_types
        .iter()
        .map(|&ti| type_param_counts.get(ti as usize).copied().unwrap_or(0))
        .collect();

    Ok(ModuleAnalysis {
        num_imported_funcs,
        num_defined_funcs: def_func_types.len() as u32,
        num_imported_globals,
        num_defined_globals,
        def_func_num_params,
        can_permute_globals: !global_init_refs_defined,
        has_data_count,
    })
}

struct Wasm3Reencoder {
    cfg: Config,
    analysis: ModuleAnalysis,
    /// `func_old_to_new[old_def] = new_def`
    func_old_to_new: Vec<u32>,
    /// `func_new_to_old[new_def] = old_def`
    func_new_to_old: Vec<u32>,
    /// `glob_old_to_new[old_def] = new_def`
    glob_old_to_new: Vec<u32>,
    /// `glob_new_to_old[new_def] = old_def`
    glob_new_to_old: Vec<u32>,
}

impl Wasm3Reencoder {
    fn new(cfg: Config, analysis: ModuleAnalysis) -> Self {
        let nf = analysis.num_defined_funcs as usize;
        let mut func_new_to_old: Vec<u32> = (0..nf as u32).collect();
        if nf >= 2 {
            let mut rng = derive_rng(cfg.seed, "wasm3/permute_funcs", 0);
            func_new_to_old.shuffle(&mut rng);
            if func_new_to_old
                .iter()
                .enumerate()
                .all(|(i, &v)| i == v as usize)
            {
                func_new_to_old.swap(0, 1);
            }
        }
        let mut func_old_to_new = vec![0u32; nf];
        for (new_pos, &old_pos) in func_new_to_old.iter().enumerate() {
            func_old_to_new[old_pos as usize] = new_pos as u32;
        }

        let ng = analysis.num_defined_globals as usize;
        let mut glob_new_to_old: Vec<u32> = (0..ng as u32).collect();
        if ng >= 2 && analysis.can_permute_globals {
            let mut rng = derive_rng(cfg.seed, "wasm3/permute_globals", 0);
            glob_new_to_old.shuffle(&mut rng);
            if glob_new_to_old
                .iter()
                .enumerate()
                .all(|(i, &v)| i == v as usize)
            {
                glob_new_to_old.swap(0, 1);
            }
        }
        let mut glob_old_to_new = vec![0u32; ng];
        for (new_pos, &old_pos) in glob_new_to_old.iter().enumerate() {
            glob_old_to_new[old_pos as usize] = new_pos as u32;
        }

        Self {
            cfg,
            analysis,
            func_old_to_new,
            func_new_to_old,
            glob_old_to_new,
            glob_new_to_old,
        }
    }
}

impl Reencode for Wasm3Reencoder {
    type Error = Infallible;

    fn function_index(&mut self, func: u32) -> Result<u32, reencode::Error<Self::Error>> {
        if func < self.analysis.num_imported_funcs {
            Ok(func)
        } else {
            let old_def = (func - self.analysis.num_imported_funcs) as usize;
            Ok(self.analysis.num_imported_funcs + self.func_old_to_new[old_def])
        }
    }

    fn global_index(&mut self, global: u32) -> Result<u32, reencode::Error<Self::Error>> {
        if global < self.analysis.num_imported_globals {
            Ok(global)
        } else {
            let old_def = (global - self.analysis.num_imported_globals) as usize;
            Ok(self.analysis.num_imported_globals + self.glob_old_to_new[old_def])
        }
    }

    fn parse_custom_section(
        &mut self,
        module: &mut enc::Module,
        section: wp::CustomSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        if self.cfg.keep_custom {
            reencode::utils::parse_custom_section(self, module, section)?;
        }
        Ok(())
    }

    fn parse_function_section(
        &mut self,
        functions: &mut enc::FunctionSection,
        section: wp::FunctionSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        let mut orig: Vec<u32> = Vec::new();
        for ty in section {
            orig.push(ty?);
        }
        for &old_def in &self.func_new_to_old.clone() {
            let ty = self.type_index(orig[old_def as usize])?;
            functions.function(ty);
        }
        Ok(())
    }

    fn parse_global_section(
        &mut self,
        globals: &mut enc::GlobalSection,
        section: wp::GlobalSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        let mut orig: Vec<wp::Global<'_>> = Vec::new();
        for g in section {
            orig.push(g?);
        }
        for &old_def in &self.glob_new_to_old.clone() {
            let g = orig[old_def as usize].clone();
            let gty = self.global_type(g.ty)?;
            let init = self.const_expr(g.init_expr)?;
            globals.global(gty, &init);
        }
        Ok(())
    }

    fn parse_export_section(
        &mut self,
        exports: &mut enc::ExportSection,
        section: wp::ExportSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        let mut items: Vec<(String, enc::ExportKind, u32)> = Vec::new();
        for exp in section {
            let exp = exp?;
            let kind = self.export_kind(exp.kind)?;
            let idx = match exp.kind {
                wp::ExternalKind::Func | wp::ExternalKind::FuncExact => {
                    self.function_index(exp.index)?
                }
                wp::ExternalKind::Table => self.table_index(exp.index)?,
                wp::ExternalKind::Memory => self.memory_index(exp.index)?,
                wp::ExternalKind::Global => self.global_index(exp.index)?,
                wp::ExternalKind::Tag => self.tag_index(exp.index)?,
            };
            items.push((exp.name.to_string(), kind, idx));
        }
        if items.len() >= 2 {
            let mut rng = derive_rng(self.cfg.seed, "wasm3/shuffle_exports", 0);
            items.shuffle(&mut rng);
        }
        for (name, kind, idx) in items {
            exports.export(&name, kind, idx);
        }
        Ok(())
    }

    fn parse_data_section(
        &mut self,
        data_sec: &mut enc::DataSection,
        section: wp::DataSectionReader<'_>,
    ) -> Result<(), reencode::Error<Self::Error>> {
        if self.analysis.has_data_count {
            return reencode::utils::parse_data_section(self, data_sec, section);
        }
        let mut raw_segs: Vec<wp::Data<'_>> = Vec::new();
        for d in section {
            raw_segs.push(d?);
        }
        // Check if every segment is active with a simple i32.const offset and non-overlapping
        let mut parsed: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(raw_segs.len());
        let mut ranges: Vec<(u32, u64, u64)> = Vec::new();
        let mut all_simple_active = !raw_segs.is_empty();
        for seg in &raw_segs {
            match &seg.kind {
                wp::DataKind::Active {
                    memory_index,
                    offset_expr,
                } => {
                    let mut ops = offset_expr.get_operators_reader();
                    let first = ops.read()?;
                    let second = ops.read()?;
                    if let (wp::Operator::I32Const { value }, wp::Operator::End) = (first, second) {
                        let start = (value as u32) as u64;
                        let end = start + seg.data.len() as u64;
                        if end <= u32::MAX as u64
                            && !ranges
                                .iter()
                                .any(|&(m, s, e)| m == *memory_index && start < e && s < end)
                        {
                            ranges.push((*memory_index, start, end));
                            parsed.push((*memory_index, value as u32, seg.data.to_vec()));
                        } else {
                            all_simple_active = false;
                            break;
                        }
                    } else {
                        all_simple_active = false;
                        break;
                    }
                }
                wp::DataKind::Passive => {
                    all_simple_active = false;
                    break;
                }
            }
        }
        if !all_simple_active {
            for seg in raw_segs {
                self.parse_data(data_sec, seg)?;
            }
            return Ok(());
        }

        let mut rng = derive_rng(self.cfg.seed, "wasm3/split_data", 0);
        let mut pieces: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        for (mem_idx, base, bytes) in parsed {
            let mem_idx = self.memory_index(mem_idx)?;
            if bytes.len() >= 16 {
                let mut pos = 0usize;
                let max_splits = 6usize;
                let mut count = 0usize;
                while pos < bytes.len() {
                    let rem = bytes.len() - pos;
                    let take = if count + 1 >= max_splits || rem <= 8 {
                        rem
                    } else {
                        rng.gen_range(4..=(rem / 2).max(4))
                    };
                    pieces.push((mem_idx, base + pos as u32, bytes[pos..pos + take].to_vec()));
                    pos += take;
                    count += 1;
                }
            } else {
                pieces.push((mem_idx, base, bytes));
            }
        }
        pieces.shuffle(&mut rng);
        for (mem_idx, off, bytes) in pieces {
            data_sec.active(mem_idx, &enc::ConstExpr::i32_const(off as i32), bytes);
        }
        Ok(())
    }

    fn parse_core_module(
        &mut self,
        module: &mut enc::Module,
        parser: wp::Parser,
        data: &[u8],
    ) -> Result<(), reencode::Error<Self::Error>> {
        let mut code_bodies: Vec<wp::FunctionBody<'_>> = Vec::new();
        let mut expecting_code = false;

        for payload in parser.parse_all(data) {
            match payload? {
                wp::Payload::CodeSectionStart { .. } => {
                    expecting_code = true;
                }
                wp::Payload::CodeSectionEntry(body) => {
                    code_bodies.push(body);
                }
                other => {
                    if expecting_code {
                        self.emit_permuted_code_section(module, &code_bodies)?;
                        code_bodies.clear();
                        expecting_code = false;
                    }
                    self.handle_non_code_payload(module, other)?;
                }
            }
        }
        if expecting_code {
            self.emit_permuted_code_section(module, &code_bodies)?;
        }
        Ok(())
    }
}

impl Wasm3Reencoder {
    fn handle_non_code_payload(
        &mut self,
        module: &mut enc::Module,
        payload: wp::Payload<'_>,
    ) -> Result<(), reencode::Error<Infallible>> {
        match payload {
            wp::Payload::TypeSection(section) => {
                let mut types = enc::TypeSection::new();
                self.parse_type_section(&mut types, section)?;
                module.section(&types);
            }
            wp::Payload::ImportSection(section) => {
                let mut imports = enc::ImportSection::new();
                self.parse_import_section(&mut imports, section)?;
                module.section(&imports);
            }
            wp::Payload::FunctionSection(section) => {
                let mut functions = enc::FunctionSection::new();
                self.parse_function_section(&mut functions, section)?;
                module.section(&functions);
            }
            wp::Payload::TableSection(section) => {
                let mut tables = enc::TableSection::new();
                self.parse_table_section(&mut tables, section)?;
                module.section(&tables);
            }
            wp::Payload::MemorySection(section) => {
                let mut memories = enc::MemorySection::new();
                self.parse_memory_section(&mut memories, section)?;
                module.section(&memories);
            }
            wp::Payload::TagSection(section) => {
                let mut tags = enc::TagSection::new();
                self.parse_tag_section(&mut tags, section)?;
                module.section(&tags);
            }
            wp::Payload::GlobalSection(section) => {
                let mut globals = enc::GlobalSection::new();
                self.parse_global_section(&mut globals, section)?;
                module.section(&globals);
            }
            wp::Payload::ExportSection(section) => {
                let mut exports = enc::ExportSection::new();
                self.parse_export_section(&mut exports, section)?;
                module.section(&exports);
            }
            wp::Payload::StartSection { func, .. } => {
                let f = self.start_section(func)?;
                module.section(&enc::StartSection { function_index: f });
            }
            wp::Payload::ElementSection(section) => {
                let mut elements = enc::ElementSection::new();
                self.parse_element_section(&mut elements, section)?;
                module.section(&elements);
            }
            wp::Payload::DataCountSection { count, .. } => {
                let c = self.data_count(count)?;
                module.section(&enc::DataCountSection { count: c });
            }
            wp::Payload::DataSection(section) => {
                let mut data_sec = enc::DataSection::new();
                self.parse_data_section(&mut data_sec, section)?;
                module.section(&data_sec);
            }
            wp::Payload::CustomSection(section) => {
                self.parse_custom_section(module, section)?;
            }
            wp::Payload::Version { .. } | wp::Payload::End(_) => {}
            _ => {}
        }
        Ok(())
    }

    fn emit_permuted_code_section(
        &mut self,
        module: &mut enc::Module,
        bodies: &[wp::FunctionBody<'_>],
    ) -> Result<(), reencode::Error<Infallible>> {
        let mut code_sec = enc::CodeSection::new();
        let order = self.func_new_to_old.clone();
        for (new_idx, &old_def) in order.iter().enumerate() {
            let body = bodies[old_def as usize].clone();
            let num_params = self.analysis.def_func_num_params[old_def as usize];
            let f = self.diversify_func_body(new_idx as u32, num_params, body)?;
            code_sec.function(&f);
        }
        module.section(&code_sec);
        Ok(())
    }

    fn diversify_func_body<'a>(
        &mut self,
        func_slot: u32,
        num_params: u32,
        body: wp::FunctionBody<'a>,
    ) -> Result<enc::Function, reencode::Error<Infallible>> {
        // 1. Read body locals
        let mut flat_locals: Vec<enc::ValType> = Vec::new();
        for local in body.get_locals_reader()? {
            let (cnt, vt) = local?;
            let ev = self.val_type(vt)?;
            for _ in 0..cnt {
                flat_locals.push(ev);
            }
        }

        // 2. Read & reencode all instructions via Reencode (remaps func/global/type/tag/mem indices!)
        let mut instrs: Vec<enc::Instruction<'a>> = Vec::new();
        let mut ops_reader = body.get_operators_reader()?;
        while !ops_reader.eof() {
            let op = ops_reader.read()?;
            let ins = self.instruction(op)?;
            instrs.push(ins);
        }
        // Pop trailing End
        let had_end = matches!(instrs.last(), Some(enc::Instruction::End));
        if had_end {
            instrs.pop();
        }

        let mut rng = derive_rng(self.cfg.seed, "wasm3/func_body", func_slot);

        // 3. Dead-local prefix padding (balanced/aggressive) + body local index permutation
        let orig_body_len = flat_locals.len();
        let mut pad_count = 0usize;
        if self.cfg.level != Level::Safe && orig_body_len > 0 {
            pad_count = rng.gen_range(1..=4usize);
        }
        let all_scalar = [
            enc::ValType::I32,
            enc::ValType::I64,
            enc::ValType::F32,
            enc::ValType::F64,
        ];
        let mut padded_locals: Vec<enc::ValType> = Vec::with_capacity(pad_count + orig_body_len);
        for _ in 0..pad_count {
            padded_locals.push(*all_scalar.choose(&mut rng).unwrap());
        }
        padded_locals.extend_from_slice(&flat_locals);

        let total_body = padded_locals.len();
        let mut local_old_to_new: HashMap<u32, u32> = HashMap::new();
        let final_locals: Vec<enc::ValType> = if total_body >= 2 {
            let mut perm: Vec<usize> = (0..total_body).collect();
            perm.shuffle(&mut rng);
            let mut out = Vec::with_capacity(total_body);
            for (new_pos, &old_padded_pos) in perm.iter().enumerate() {
                out.push(padded_locals[old_padded_pos]);
                if old_padded_pos >= pad_count {
                    let old_local_idx = num_params + (old_padded_pos - pad_count) as u32;
                    let new_local_idx = num_params + new_pos as u32;
                    local_old_to_new.insert(old_local_idx, new_local_idx);
                }
            }
            out
        } else {
            padded_locals
        };

        if !local_old_to_new.is_empty() {
            for ins in &mut instrs {
                match ins {
                    enc::Instruction::LocalGet(l)
                    | enc::Instruction::LocalSet(l)
                    | enc::Instruction::LocalTee(l) => {
                        if let Some(&nl) = local_old_to_new.get(l) {
                            *l = nl;
                        }
                    }
                    _ => {}
                }
            }
        }

        // 4. `br_table` tail padding (balanced/aggressive)
        if self.cfg.level != Level::Safe {
            for ins in &mut instrs {
                if let enc::Instruction::BrTable(targets, default) = ins {
                    if rng.gen_bool(0.55) {
                        let mut v = targets.to_vec();
                        let extra = rng.gen_range(1..=3usize);
                        for _ in 0..extra {
                            v.push(*default);
                        }
                        *targets = v.into();
                    }
                }
            }
        }

        // 4b. Control-flow diversification: if/else inversion + cold opaque-predicate guards
        let mut local_is_defaultable: Vec<bool> = vec![true; num_params as usize];
        for vt in &final_locals {
            let def = matches!(
                vt,
                enc::ValType::I32
                    | enc::ValType::I64
                    | enc::ValType::F32
                    | enc::ValType::F64
                    | enc::ValType::V128
            ) || matches!(vt, enc::ValType::Ref(rt) if rt.nullable);
            local_is_defaultable.push(def);
        }
        instrs = invert_wasm3_if_else(&instrs, 0, self.cfg.level == Level::Safe, &mut rng);
        if self.cfg.level != Level::Safe {
            instrs = wrap_wasm3_cold_blocks(
                &instrs,
                0,
                self.cfg.level == Level::Aggressive,
                &local_is_defaultable,
                &mut rng,
            );
        }

        // 5. Peephole algebraic, scalar+SIMD commutative & constant materialization diversification
        instrs = diversify_wasm3_ops(instrs, self.cfg.level, self.cfg.strict_nan, &mut rng);
        if self.cfg.level != Level::Safe {
            instrs = obfuscate_wasm3_constants(instrs, self.cfg.level, &mut rng);
        }

        // 6. `local.tee` <-> `local.set` + `local.get` rewriting (sound for ALL Wasm 3.0 types!)
        instrs = rewrite_wasm3_local_tees(instrs, &mut rng);

        // 7. Encode locals with randomized RLE splitting
        let mut local_runs: Vec<(u32, enc::ValType)> = Vec::new();
        let mut i = 0;
        while i < final_locals.len() {
            let ty = final_locals[i];
            let mut j = i + 1;
            while j < final_locals.len() && final_locals[j] == ty {
                j += 1;
            }
            let run_len = (j - i) as u32;
            if run_len >= 3 && rng.gen_bool(0.4) {
                let split = rng.gen_range(1..run_len);
                local_runs.push((split, ty));
                local_runs.push((run_len - split, ty));
            } else {
                local_runs.push((run_len, ty));
            }
            i = j;
        }

        let leb_prob = match self.cfg.level {
            Level::Safe => 0.0,
            Level::Balanced => 0.50,
            Level::Aggressive => 0.80,
        };

        let mut f = enc::Function::new(local_runs);
        let mut raw_buf = Vec::with_capacity(16);
        for ins in &instrs {
            if leb_prob > 0.0
                && try_emit_padded_wasm3(&mut f, ins, &mut raw_buf, &mut rng, leb_prob)
            {
                continue;
            }
            f.instruction(ins);
        }
        if had_end {
            f.instruction(&enc::Instruction::End);
        }
        Ok(f)
    }
}

/// Sound peephole algebraic + scalar & SIMD commutative swaps for Wasm 2.0 / 3.0.
fn diversify_wasm3_ops<'a>(
    ops: Vec<enc::Instruction<'a>>,
    level: Level,
    strict_nan: bool,
    rng: &mut impl Rng,
) -> Vec<enc::Instruction<'a>> {
    use enc::Instruction as I;
    let mut out: Vec<I<'a>> = Vec::with_capacity(ops.len());
    let mut i = 0;

    while i < ops.len() {
        // Pattern 1: pure leaf + pure leaf + commutative binary op (scalar OR SIMD v128!)
        if i + 2 < ops.len() && is_pure_leaf(&ops[i]) && is_pure_leaf(&ops[i + 1]) {
            if is_commutable_wasm3_binop(&ops[i + 2], level, strict_nan, &ops[i], &ops[i + 1])
                && rng.gen_bool(0.5)
            {
                out.push(ops[i + 1].clone());
                out.push(ops[i].clone());
                out.push(ops[i + 2].clone());
                i += 3;
                continue;
            }
            if let Some(flipped) = flip_wasm3_cmp(&ops[i + 2]) {
                if rng.gen_bool(0.5) {
                    out.push(ops[i + 1].clone());
                    out.push(ops[i].clone());
                    out.push(flipped);
                    i += 3;
                    continue;
                }
            }
        }

        // Pattern 2: constant rotate flip (`i32.const k; i32.rotl` <-> `i32.const (32-k); i32.rotr`)
        if i + 1 < ops.len() && rng.gen_bool(0.5) {
            match (&ops[i], &ops[i + 1]) {
                (I::I32Const(k), I::I32Rotl) => {
                    out.push(I::I32Const((32 - (*k & 31)) & 31));
                    out.push(I::I32Rotr);
                    i += 2;
                    continue;
                }
                (I::I32Const(k), I::I32Rotr) => {
                    out.push(I::I32Const((32 - (*k & 31)) & 31));
                    out.push(I::I32Rotl);
                    i += 2;
                    continue;
                }
                (I::I64Const(k), I::I64Rotl) => {
                    out.push(I::I64Const((64 - (*k & 63)) & 63));
                    out.push(I::I64Rotr);
                    i += 2;
                    continue;
                }
                (I::I64Const(k), I::I64Rotr) => {
                    out.push(I::I64Const((64 - (*k & 63)) & 63));
                    out.push(I::I64Rotl);
                    i += 2;
                    continue;
                }
                // Additive constant negation: `i32.const c; i32.add` <-> `i32.const -c; i32.sub`
                (I::I32Const(c), I::I32Add) if *c != 0 => {
                    out.push(I::I32Const(c.wrapping_neg()));
                    out.push(I::I32Sub);
                    i += 2;
                    continue;
                }
                (I::I32Const(c), I::I32Sub) if *c != 0 => {
                    out.push(I::I32Const(c.wrapping_neg()));
                    out.push(I::I32Add);
                    i += 2;
                    continue;
                }
                (I::I64Const(c), I::I64Add) if *c != 0 => {
                    out.push(I::I64Const(c.wrapping_neg()));
                    out.push(I::I64Sub);
                    i += 2;
                    continue;
                }
                (I::I64Const(c), I::I64Sub) if *c != 0 => {
                    out.push(I::I64Const(c.wrapping_neg()));
                    out.push(I::I64Add);
                    i += 2;
                    continue;
                }
                // `i32.const 0; i32.eq` -> `i32.eqz` (and `i64`)
                (I::I32Const(0), I::I32Eq) => {
                    out.push(I::I32Eqz);
                    i += 2;
                    continue;
                }
                (I::I64Const(0), I::I64Eq) => {
                    out.push(I::I64Eqz);
                    i += 2;
                    continue;
                }
                // `i32.const 2^k; i32.mul` <-> `i32.const k; i32.shl`
                (I::I32Const(c), I::I32Mul) if *c > 1 && (*c as u32).is_power_of_two() => {
                    out.push(I::I32Const((*c as u32).trailing_zeros() as i32));
                    out.push(I::I32Shl);
                    i += 2;
                    continue;
                }
                (I::I32Const(k), I::I32Shl) if (1..=30).contains(k) => {
                    out.push(I::I32Const(1i32 << *k));
                    out.push(I::I32Mul);
                    i += 2;
                    continue;
                }
                (I::I64Const(c), I::I64Mul) if *c > 1 && (*c as u64).is_power_of_two() => {
                    out.push(I::I64Const((*c as u64).trailing_zeros() as i64));
                    out.push(I::I64Shl);
                    i += 2;
                    continue;
                }
                (I::I64Const(k), I::I64Shl) if (1..=62).contains(k) => {
                    out.push(I::I64Const(1i64 << *k));
                    out.push(I::I64Mul);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Pattern 3: `i32.eqz` -> `i32.const 0; i32.eq` (and `i64`)
        if rng.gen_bool(0.45) {
            match &ops[i] {
                I::I32Eqz => {
                    out.push(I::I32Const(0));
                    out.push(I::I32Eq);
                    i += 1;
                    continue;
                }
                I::I64Eqz => {
                    out.push(I::I64Const(0));
                    out.push(I::I64Eq);
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }

        out.push(ops[i].clone());
        i += 1;
    }
    out
}

fn is_wasm3_block_opener(ins: &enc::Instruction<'_>) -> bool {
    matches!(
        ins,
        enc::Instruction::Block(_)
            | enc::Instruction::Loop(_)
            | enc::Instruction::If(_)
            | enc::Instruction::TryTable(_, _)
            | enc::Instruction::Try(_)
    )
}

fn find_wasm3_matching_end(ops: &[enc::Instruction<'_>], start: usize) -> usize {
    let mut depth = 0usize;
    for (idx, op) in ops.iter().enumerate().skip(start) {
        if is_wasm3_block_opener(op) {
            depth += 1;
        } else if matches!(op, enc::Instruction::End) {
            depth -= 1;
            if depth == 0 {
                return idx;
            }
        }
    }
    ops.len() - 1
}

fn find_wasm3_if_parts(ops: &[enc::Instruction<'_>], start: usize) -> (Option<usize>, usize) {
    let mut depth = 0usize;
    let mut else_pos = None;
    for (idx, op) in ops.iter().enumerate().skip(start) {
        if is_wasm3_block_opener(op) {
            depth += 1;
        } else if matches!(op, enc::Instruction::Else) && depth == 1 {
            else_pos = Some(idx);
        } else if matches!(op, enc::Instruction::End) {
            depth -= 1;
            if depth == 0 {
                return (else_pos, idx);
            }
        }
    }
    (else_pos, ops.len() - 1)
}

fn negate_wasm3_int_cmp<'a>(ins: &enc::Instruction<'a>) -> Option<enc::Instruction<'a>> {
    use enc::Instruction as I;
    Some(match ins {
        I::I32Eq => I::I32Ne,
        I::I32Ne => I::I32Eq,
        I::I32LtS => I::I32GeS,
        I::I32GeS => I::I32LtS,
        I::I32LtU => I::I32GeU,
        I::I32GeU => I::I32LtU,
        I::I32GtS => I::I32LeS,
        I::I32LeS => I::I32GtS,
        I::I32GtU => I::I32LeU,
        I::I32LeU => I::I32GtU,
        I::I64Eq => I::I64Ne,
        I::I64Ne => I::I64Eq,
        I::I64LtS => I::I64GeS,
        I::I64GeS => I::I64LtS,
        I::I64LtU => I::I64GeU,
        I::I64GeU => I::I64LtU,
        I::I64GtS => I::I64LeS,
        I::I64LeS => I::I64GtS,
        I::I64GtU => I::I64LeU,
        I::I64LeU => I::I64GtU,
        _ => return None,
    })
}

fn invert_wasm3_if_else<'a>(
    ops: &[enc::Instruction<'a>],
    loop_depth: u16,
    only_depth_zero: bool,
    rng: &mut impl Rng,
) -> Vec<enc::Instruction<'a>> {
    use enc::Instruction as I;
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            I::Block(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Block(*bt));
                out.extend(invert_wasm3_if_else(
                    &ops[i + 1..end],
                    loop_depth,
                    only_depth_zero,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::Loop(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Loop(*bt));
                out.extend(invert_wasm3_if_else(
                    &ops[i + 1..end],
                    loop_depth + 1,
                    only_depth_zero,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::TryTable(bt, catches) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::TryTable(*bt, catches.clone()));
                out.extend(invert_wasm3_if_else(
                    &ops[i + 1..end],
                    loop_depth,
                    only_depth_zero,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::Try(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Try(*bt));
                out.extend(ops[i + 1..=end].iter().cloned());
                i = end + 1;
            }
            I::If(bt) => {
                let (else_pos, end) = find_wasm3_if_parts(ops, i);
                if let Some(ep) = else_pos {
                    let then_b =
                        invert_wasm3_if_else(&ops[i + 1..ep], loop_depth, only_depth_zero, rng);
                    let else_b =
                        invert_wasm3_if_else(&ops[ep + 1..end], loop_depth, only_depth_zero, rng);
                    let allow = !only_depth_zero || loop_depth == 0;
                    if allow && rng.gen_bool(0.5) {
                        let fused = out
                            .last()
                            .and_then(negate_wasm3_int_cmp)
                            .map(|neg| {
                                *out.last_mut().unwrap() = neg;
                            })
                            .is_some();
                        if !fused {
                            out.push(I::I32Eqz);
                        }
                        out.push(I::If(*bt));
                        out.extend(else_b);
                        out.push(I::Else);
                        out.extend(then_b);
                        out.push(I::End);
                    } else {
                        out.push(I::If(*bt));
                        out.extend(then_b);
                        out.push(I::Else);
                        out.extend(else_b);
                        out.push(I::End);
                    }
                } else {
                    let then_b =
                        invert_wasm3_if_else(&ops[i + 1..end], loop_depth, only_depth_zero, rng);
                    let allow = !only_depth_zero && matches!(bt, enc::BlockType::Empty);
                    if allow && rng.gen_bool(0.45) {
                        let fused = out
                            .last()
                            .and_then(negate_wasm3_int_cmp)
                            .map(|neg| {
                                *out.last_mut().unwrap() = neg;
                            })
                            .is_some();
                        if !fused {
                            out.push(I::I32Eqz);
                        }
                        out.push(I::If(*bt));
                        out.push(I::Else);
                        out.extend(then_b);
                        out.push(I::End);
                    } else {
                        out.push(I::If(*bt));
                        out.extend(then_b);
                        out.push(I::End);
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

fn emit_wasm3_opaque_bool<'a>(
    out: &mut Vec<enc::Instruction<'a>>,
    want_true: bool,
    rng: &mut impl Rng,
) {
    use enc::Instruction as I;
    let a: i32 = rng.gen();
    let b: i32 = rng.gen();
    match rng.gen_range(0..3u8) {
        0 => {
            out.push(I::I32Const(a));
            out.push(I::I32Const(b));
            out.push(I::I32Xor);
            out.push(I::I32Const(a ^ b));
            out.push(if want_true { I::I32Eq } else { I::I32Ne });
        }
        1 => {
            out.push(I::I32Const(a));
            out.push(I::I32Const(b));
            out.push(I::I32Add);
            out.push(I::I32Const(a.wrapping_add(b)));
            out.push(if want_true { I::I32Eq } else { I::I32Ne });
        }
        _ => {
            out.push(I::I32Const(a));
            out.push(I::I32Const(1));
            out.push(I::I32Or);
            out.push(I::I32Const(1));
            out.push(I::I32And);
            if !want_true {
                out.push(I::I32Eqz);
            }
        }
    }
}

fn wrap_wasm3_cold_blocks<'a>(
    ops: &[enc::Instruction<'a>],
    loop_depth: u16,
    aggressive: bool,
    local_is_defaultable: &[bool],
    rng: &mut impl Rng,
) -> Vec<enc::Instruction<'a>> {
    use enc::Instruction as I;
    let mut out = Vec::with_capacity(ops.len());
    let prob = if aggressive { 0.45 } else { 0.22 };
    let mut i = 0;
    while i < ops.len() {
        match &ops[i] {
            I::Block(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Block(*bt));
                out.extend(wrap_wasm3_cold_blocks(
                    &ops[i + 1..end],
                    loop_depth,
                    aggressive,
                    local_is_defaultable,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::Loop(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Loop(*bt));
                out.extend(wrap_wasm3_cold_blocks(
                    &ops[i + 1..end],
                    loop_depth + 1,
                    aggressive,
                    local_is_defaultable,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::TryTable(bt, catches) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::TryTable(*bt, catches.clone()));
                out.extend(wrap_wasm3_cold_blocks(
                    &ops[i + 1..end],
                    loop_depth,
                    aggressive,
                    local_is_defaultable,
                    rng,
                ));
                out.push(I::End);
                i = end + 1;
            }
            I::Try(bt) => {
                let end = find_wasm3_matching_end(ops, i);
                out.push(I::Try(*bt));
                out.extend(ops[i + 1..=end].iter().cloned());
                i = end + 1;
            }
            I::If(bt) => {
                let (else_pos, end) = find_wasm3_if_parts(ops, i);
                out.push(I::If(*bt));
                if let Some(ep) = else_pos {
                    out.extend(wrap_wasm3_cold_blocks(
                        &ops[i + 1..ep],
                        loop_depth,
                        aggressive,
                        local_is_defaultable,
                        rng,
                    ));
                    out.push(I::Else);
                    out.extend(wrap_wasm3_cold_blocks(
                        &ops[ep + 1..end],
                        loop_depth,
                        aggressive,
                        local_is_defaultable,
                        rng,
                    ));
                } else {
                    out.extend(wrap_wasm3_cold_blocks(
                        &ops[i + 1..end],
                        loop_depth,
                        aggressive,
                        local_is_defaultable,
                        rng,
                    ));
                }
                out.push(I::End);
                i = end + 1;
            }
            other => {
                let target_is_defaultable = match ops.get(i + 1) {
                    Some(I::LocalSet(l)) => local_is_defaultable
                        .get(*l as usize)
                        .copied()
                        .unwrap_or(false),
                    _ => false,
                };
                if loop_depth == 0
                    && target_is_defaultable
                    && matches!(
                        other,
                        I::I32Const(_)
                            | I::I64Const(_)
                            | I::F32Const(_)
                            | I::F64Const(_)
                            | I::V128Const(_)
                            | I::LocalGet(_)
                    )
                    && rng.gen_bool(prob)
                {
                    match rng.gen_range(0..3u8) {
                        0 => {
                            out.push(I::Block(enc::BlockType::Empty));
                            emit_wasm3_opaque_bool(&mut out, false, rng);
                            out.push(I::BrIf(0));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(I::End);
                        }
                        1 => {
                            emit_wasm3_opaque_bool(&mut out, true, rng);
                            out.push(I::If(enc::BlockType::Empty));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(I::Else);
                            out.push(I::Unreachable);
                            out.push(I::End);
                        }
                        _ => {
                            out.push(I::Block(enc::BlockType::Empty));
                            out.push(other.clone());
                            out.push(ops[i + 1].clone());
                            out.push(I::End);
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

/// Compile-time-folded constant materialization for scalar + SIMD `v128` constants
/// and cold (`loop_depth == 0`) zero-cost involution wrapping.
fn obfuscate_wasm3_constants<'a>(
    ops: Vec<enc::Instruction<'a>>,
    level: Level,
    rng: &mut impl Rng,
) -> Vec<enc::Instruction<'a>> {
    use enc::Instruction as I;
    let aggressive = level == Level::Aggressive;
    let mut out: Vec<I<'a>> = Vec::with_capacity(ops.len() + ops.len() / 4);
    let mut block_stack: Vec<bool> = Vec::new(); // true if Loop
    let mut loop_depth: u16 = 0;

    for ins in ops {
        match &ins {
            I::Loop(_) => {
                block_stack.push(true);
                loop_depth += 1;
                out.push(ins);
                continue;
            }
            I::Block(_) | I::If(_) | I::TryTable(_, _) | I::Try(_) => {
                block_stack.push(false);
                out.push(ins);
                continue;
            }
            I::End => {
                if let Some(is_loop) = block_stack.pop() {
                    if is_loop {
                        loop_depth = loop_depth.saturating_sub(1);
                    }
                }
                out.push(ins);
                continue;
            }
            _ => {}
        }

        match ins {
            I::I32Const(k) => {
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
                        0.45
                    } else {
                        0.25
                    }
                } else {
                    0.0
                };
                if prob > 0.0 && rng.gen_bool(prob) {
                    match rng.gen_range(0..3u8) {
                        0 => {
                            let m: i32 = rng.gen();
                            out.push(I::I32Const(k ^ m));
                            out.push(I::I32Const(m));
                            out.push(I::I32Xor);
                        }
                        1 => {
                            let d: i32 = rng.gen();
                            out.push(I::I32Const(k.wrapping_sub(d)));
                            out.push(I::I32Const(d));
                            out.push(I::I32Add);
                        }
                        _ => {
                            let r: u32 = rng.gen_range(1..32);
                            out.push(I::I32Const((k as u32).rotate_right(r) as i32));
                            out.push(I::I32Const(r as i32));
                            out.push(I::I32Rotl);
                        }
                    }
                    continue;
                }
                out.push(I::I32Const(k));
            }
            I::I64Const(k) => {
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
                        0.45
                    } else {
                        0.25
                    }
                } else {
                    0.0
                };
                if prob > 0.0 && rng.gen_bool(prob) {
                    match rng.gen_range(0..3u8) {
                        0 => {
                            let m: i64 = rng.gen();
                            out.push(I::I64Const(k ^ m));
                            out.push(I::I64Const(m));
                            out.push(I::I64Xor);
                        }
                        1 => {
                            let d: i64 = rng.gen();
                            out.push(I::I64Const(k.wrapping_sub(d)));
                            out.push(I::I64Const(d));
                            out.push(I::I64Add);
                        }
                        _ => {
                            let r: u32 = rng.gen_range(1..64);
                            out.push(I::I64Const((k as u64).rotate_right(r) as i64));
                            out.push(I::I64Const(r as i64));
                            out.push(I::I64Rotl);
                        }
                    }
                    continue;
                }
                out.push(I::I64Const(k));
            }
            I::V128Const(v) => {
                let prob = if loop_depth == 0 {
                    if aggressive {
                        0.85
                    } else {
                        0.65
                    }
                } else if loop_depth == 1 {
                    if aggressive {
                        0.50
                    } else {
                        0.25
                    }
                } else {
                    0.0
                };
                if prob > 0.0 && rng.gen_bool(prob) {
                    let mask: i128 = rng.gen();
                    out.push(I::V128Const(v ^ mask));
                    out.push(I::V128Const(mask));
                    out.push(I::V128Xor);
                    continue;
                }
                out.push(I::V128Const(v));
            }
            I::F32Const(f) if aggressive && loop_depth == 0 && rng.gen_bool(0.65) => {
                let bits = f.bits() as i32;
                let m: i32 = rng.gen();
                out.push(I::I32Const(bits ^ m));
                out.push(I::I32Const(m));
                out.push(I::I32Xor);
                out.push(I::F32ReinterpretI32);
            }
            I::F64Const(f) if aggressive && loop_depth == 0 && rng.gen_bool(0.65) => {
                let bits = f.bits() as i64;
                let m: i64 = rng.gen();
                out.push(I::I64Const(bits ^ m));
                out.push(I::I64Const(m));
                out.push(I::I64Xor);
                out.push(I::F64ReinterpretI64);
            }
            other => {
                let is_cold_v128 = loop_depth == 0
                    && matches!(
                        other,
                        I::V128Xor
                            | I::V128And
                            | I::V128Or
                            | I::I32x4Add
                            | I::I32x4Sub
                            | I::I32x4Mul
                            | I::I64x2Add
                            | I::I64x2Sub
                    );
                out.push(other);
                if is_cold_v128 && rng.gen_bool(if aggressive { 0.35 } else { 0.15 }) {
                    // Double V128Not involution — folds away in Cranelift & Turboshaft
                    out.push(I::V128Not);
                    out.push(I::V128Not);
                }
            }
        }
    }
    out
}

fn is_pure_leaf(ins: &enc::Instruction<'_>) -> bool {
    use enc::Instruction as I;
    matches!(
        ins,
        I::LocalGet(_)
            | I::I32Const(_)
            | I::I64Const(_)
            | I::F32Const(_)
            | I::F64Const(_)
            | I::V128Const(_)
    )
}

fn is_commutable_wasm3_binop(
    ins: &enc::Instruction<'_>,
    level: Level,
    strict_nan: bool,
    lhs: &enc::Instruction<'_>,
    rhs: &enc::Instruction<'_>,
) -> bool {
    use enc::Instruction as I;
    match ins {
        // Scalar integer + float eq/ne
        I::I32Add | I::I32Mul | I::I32And | I::I32Or | I::I32Xor | I::I32Eq | I::I32Ne
        | I::I64Add | I::I64Mul | I::I64And | I::I64Or | I::I64Xor | I::I64Eq | I::I64Ne
        | I::F32Eq | I::F32Ne | I::F64Eq | I::F64Ne
        // SIMD bitwise & integer commutative ops (100% bit-for-bit sound)
        | I::V128And | I::V128Or | I::V128Xor
        | I::I8x16Add | I::I8x16AddSatS | I::I8x16AddSatU | I::I8x16MinS | I::I8x16MinU | I::I8x16MaxS | I::I8x16MaxU | I::I8x16Eq | I::I8x16Ne | I::I8x16AvgrU
        | I::I16x8Add | I::I16x8AddSatS | I::I16x8AddSatU | I::I16x8Mul | I::I16x8MinS | I::I16x8MinU | I::I16x8MaxS | I::I16x8MaxU | I::I16x8Eq | I::I16x8Ne | I::I16x8AvgrU
        | I::I32x4Add | I::I32x4Mul | I::I32x4MinS | I::I32x4MinU | I::I32x4MaxS | I::I32x4MaxU | I::I32x4Eq | I::I32x4Ne
        | I::I64x2Add | I::I64x2Mul | I::I64x2Eq | I::I64x2Ne
        | I::F32x4Eq | I::F32x4Ne | I::F64x2Eq | I::F64x2Ne => true,
        // Scalar float add/mul/min/max
        I::F32Add | I::F32Mul | I::F32Min | I::F32Max => {
            if strict_nan || level == Level::Safe {
                matches!(lhs, I::F32Const(v) if !f32::from_bits(v.bits()).is_nan())
                    || matches!(rhs, I::F32Const(v) if !f32::from_bits(v.bits()).is_nan())
            } else {
                true
            }
        }
        I::F64Add | I::F64Mul | I::F64Min | I::F64Max => {
            if strict_nan || level == Level::Safe {
                matches!(lhs, I::F64Const(v) if !f64::from_bits(v.bits()).is_nan())
                    || matches!(rhs, I::F64Const(v) if !f64::from_bits(v.bits()).is_nan())
            } else {
                true
            }
        }
        // SIMD float add/mul (gated by strict_nan)
        I::F32x4Add | I::F32x4Mul | I::F64x2Add | I::F64x2Mul => {
            !strict_nan && level != Level::Safe
        }
        _ => false,
    }
}

fn flip_wasm3_cmp(ins: &enc::Instruction<'_>) -> Option<enc::Instruction<'static>> {
    use enc::Instruction as I;
    Some(match ins {
        I::I32LtS => I::I32GtS,
        I::I32GtS => I::I32LtS,
        I::I32LtU => I::I32GtU,
        I::I32GtU => I::I32LtU,
        I::I32LeS => I::I32GeS,
        I::I32GeS => I::I32LeS,
        I::I32LeU => I::I32GeU,
        I::I32GeU => I::I32LeU,
        I::I64LtS => I::I64GtS,
        I::I64GtS => I::I64LtS,
        I::I64LtU => I::I64GtU,
        I::I64GtU => I::I64LtU,
        I::I64LeS => I::I64GeS,
        I::I64GeS => I::I64LeS,
        I::I64LeU => I::I64GeU,
        I::I64GeU => I::I64LeU,
        I::F32Lt => I::F32Gt,
        I::F32Gt => I::F32Lt,
        I::F32Le => I::F32Ge,
        I::F32Ge => I::F32Le,
        I::F64Lt => I::F64Gt,
        I::F64Gt => I::F64Lt,
        I::F64Le => I::F64Ge,
        I::F64Ge => I::F64Le,
        // SIMD lane comparisons (100% sound for both int & float SIMD lanes!)
        I::I8x16LtS => I::I8x16GtS,
        I::I8x16GtS => I::I8x16LtS,
        I::I8x16LtU => I::I8x16GtU,
        I::I8x16GtU => I::I8x16LtU,
        I::I8x16LeS => I::I8x16GeS,
        I::I8x16GeS => I::I8x16LeS,
        I::I8x16LeU => I::I8x16GeU,
        I::I8x16GeU => I::I8x16LeU,
        I::I16x8LtS => I::I16x8GtS,
        I::I16x8GtS => I::I16x8LtS,
        I::I16x8LtU => I::I16x8GtU,
        I::I16x8GtU => I::I16x8LtU,
        I::I16x8LeS => I::I16x8GeS,
        I::I16x8GeS => I::I16x8LeS,
        I::I16x8LeU => I::I16x8GeU,
        I::I16x8GeU => I::I16x8LeU,
        I::I32x4LtS => I::I32x4GtS,
        I::I32x4GtS => I::I32x4LtS,
        I::I32x4LtU => I::I32x4GtU,
        I::I32x4GtU => I::I32x4LtU,
        I::I32x4LeS => I::I32x4GeS,
        I::I32x4GeS => I::I32x4LeS,
        I::I32x4LeU => I::I32x4GeU,
        I::I32x4GeU => I::I32x4LeU,
        I::I64x2LtS => I::I64x2GtS,
        I::I64x2GtS => I::I64x2LtS,
        I::I64x2LeS => I::I64x2GeS,
        I::I64x2GeS => I::I64x2LeS,
        I::F32x4Lt => I::F32x4Gt,
        I::F32x4Gt => I::F32x4Lt,
        I::F32x4Le => I::F32x4Ge,
        I::F32x4Ge => I::F32x4Le,
        I::F64x2Lt => I::F64x2Gt,
        I::F64x2Gt => I::F64x2Lt,
        I::F64x2Le => I::F64x2Ge,
        I::F64x2Ge => I::F64x2Le,
        _ => return None,
    })
}

fn rewrite_wasm3_local_tees<'a>(
    ops: Vec<enc::Instruction<'a>>,
    rng: &mut impl Rng,
) -> Vec<enc::Instruction<'a>> {
    use enc::Instruction as I;
    let mut out = Vec::with_capacity(ops.len() + ops.len() / 8);
    let mut i = 0;
    while i < ops.len() {
        if i + 1 < ops.len() {
            if let (I::LocalSet(a), I::LocalGet(b)) = (&ops[i], &ops[i + 1]) {
                if a == b && rng.gen_bool(0.5) {
                    out.push(I::LocalTee(*a));
                    i += 2;
                    continue;
                }
            }
        }
        if let I::LocalTee(a) = &ops[i] {
            if rng.gen_bool(0.5) {
                out.push(I::LocalSet(*a));
                out.push(I::LocalGet(*a));
                i += 1;
                continue;
            }
        }
        out.push(ops[i].clone());
        i += 1;
    }
    out
}

fn min_uleb32_len(mut v: u32) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn write_uleb32_padded(buf: &mut Vec<u8>, mut v: u32, rng: &mut impl Rng, prob: f64) {
    let min_l = min_uleb32_len(v);
    let target = if min_l < 5 && rng.gen_bool(prob) {
        let extra = if min_l + 2 <= 5 && rng.gen_bool(0.35) {
            2
        } else {
            1
        };
        (min_l + extra).min(5)
    } else {
        min_l
    };
    for i in 0..target {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if i + 1 < target {
            byte |= 0x80;
        }
        buf.push(byte);
    }
}

fn min_sleb32_len(mut v: i32) -> usize {
    let mut n = 0;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        n += 1;
        if (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0) {
            return n;
        }
    }
}

fn write_sleb32_padded(buf: &mut Vec<u8>, mut v: i32, rng: &mut impl Rng, prob: f64) {
    let min_l = min_sleb32_len(v);
    let target = if min_l < 5 && rng.gen_bool(prob) {
        let extra = if min_l + 2 <= 5 && rng.gen_bool(0.35) {
            2
        } else {
            1
        };
        (min_l + extra).min(5)
    } else {
        min_l
    };
    for i in 0..target {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if i + 1 < target {
            byte |= 0x80;
        }
        buf.push(byte);
    }
}

fn min_sleb64_len(mut v: i64) -> usize {
    let mut n = 0;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        n += 1;
        if (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0) {
            return n;
        }
    }
}

fn write_sleb64_padded(buf: &mut Vec<u8>, mut v: i64, rng: &mut impl Rng, prob: f64) {
    let min_l = min_sleb64_len(v);
    let target = if min_l < 10 && rng.gen_bool(prob) {
        let extra = if min_l + 2 <= 10 && rng.gen_bool(0.35) {
            2
        } else {
            1
        };
        (min_l + extra).min(10)
    } else {
        min_l
    };
    for i in 0..target {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if i + 1 < target {
            byte |= 0x80;
        }
        buf.push(byte);
    }
}

fn try_emit_padded_wasm3(
    f: &mut enc::Function,
    ins: &enc::Instruction<'_>,
    buf: &mut Vec<u8>,
    rng: &mut impl Rng,
    prob: f64,
) -> bool {
    use enc::Instruction as I;
    buf.clear();
    match *ins {
        I::LocalGet(idx) => {
            buf.push(0x20);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::LocalSet(idx) => {
            buf.push(0x21);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::LocalTee(idx) => {
            buf.push(0x22);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::GlobalGet(idx) => {
            buf.push(0x23);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::GlobalSet(idx) => {
            buf.push(0x24);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::Br(d) => {
            buf.push(0x0c);
            write_uleb32_padded(buf, d, rng, prob);
        }
        I::BrIf(d) => {
            buf.push(0x0d);
            write_uleb32_padded(buf, d, rng, prob);
        }
        I::Call(idx) => {
            buf.push(0x10);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::ReturnCall(idx) => {
            buf.push(0x12);
            write_uleb32_padded(buf, idx, rng, prob);
        }
        I::I32Const(v) => {
            buf.push(0x41);
            write_sleb32_padded(buf, v, rng, prob);
        }
        I::I64Const(v) => {
            buf.push(0x42);
            write_sleb64_padded(buf, v, rng, prob);
        }
        _ => return false,
    }
    f.raw(buf.iter().copied());
    true
}

fn collect_wasm3_op_tags(bytes: &[u8]) -> Result<(Vec<Vec<u64>>, usize)> {
    let mut funcs = Vec::new();
    for payload in wp::Parser::new(0).parse_all(bytes) {
        if let wp::Payload::CodeSectionEntry(body) = payload? {
            let mut tags = Vec::new();
            let mut r = body.get_operators_reader()?;
            while !r.eof() {
                let op = r.read()?;
                // Hash the opcode variant discriminant (index-erased!)
                let mut h = blake3::Hasher::new();
                let d = std::mem::discriminant(&op);
                let d_str = format!("{d:?}");
                h.update(d_str.as_bytes());
                let digest = h.finalize();
                tags.push(u64::from_le_bytes(
                    digest.as_bytes()[0..8].try_into().unwrap(),
                ));
            }
            funcs.push(tags);
        }
    }
    let n = funcs.len();
    Ok((funcs, n))
}

fn ngrams_u64(funcs: &[Vec<u64>], n: usize) -> HashSet<Vec<u64>> {
    let mut s = HashSet::new();
    for f in funcs {
        if f.len() >= n {
            for w in f.windows(n) {
                s.insert(w.to_vec());
            }
        }
    }
    s
}

fn jaccard_u64(a: &HashSet<Vec<u64>>, b: &HashSet<Vec<u64>>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    1.0 - (inter / union)
}

pub fn diversify_wasm3_bytes(
    input: &[u8],
    cfg: &Config,
    target_version: WasmVersion,
    verify: bool,
) -> Result<(Vec<u8>, Metrics)> {
    validate_version(input, target_version)?;
    let analysis = analyze_module(input)?;
    let mut reencoder = Wasm3Reencoder::new(cfg.clone(), analysis);
    let mut out_mod = enc::Module::new();
    reencoder
        .parse_core_module(&mut out_mod, wp::Parser::new(0), input)
        .map_err(|e| anyhow!("Wasm 3.0 reencode failed: {e}"))?;
    let out_bytes = out_mod.finish();

    if verify {
        validate_version(&out_bytes, target_version)?;
    }

    let (orig_funcs, num_funcs) = collect_wasm3_op_tags(input)?;
    let (out_funcs, _) = collect_wasm3_op_tags(&out_bytes)?;
    let j5 = jaccard_u64(&ngrams_u64(&orig_funcs, 5), &ngrams_u64(&out_funcs, 5));
    let j7 = jaccard_u64(&ngrams_u64(&orig_funcs, 7), &ngrams_u64(&out_funcs, 7));

    let hash_funcs = |fs: &[Vec<u64>]| -> HashSet<[u8; 32]> {
        fs.iter()
            .filter(|f| f.len() >= 10)
            .map(|f| {
                let mut h = blake3::Hasher::new();
                for t in f {
                    h.update(&t.to_le_bytes());
                }
                *h.finalize().as_bytes()
            })
            .collect()
    };
    let fh_a = hash_funcs(&orig_funcs);
    let fh_b = hash_funcs(&out_funcs);
    let nontrivial = fh_a.len();
    let changed = if nontrivial == 0 {
        0.0
    } else {
        (nontrivial - fh_a.intersection(&fh_b).count()) as f64 / nontrivial as f64
    };

    let level_str = match cfg.level {
        Level::Safe => "safe",
        Level::Balanced => "balanced",
        Level::Aggressive => "aggressive",
    };

    let m = Metrics {
        seed: cfg.seed,
        level: level_str.to_string(),
        input_bytes: input.len(),
        output_bytes: out_bytes.len(),
        size_ratio: if input.is_empty() {
            1.0
        } else {
            out_bytes.len() as f64 / input.len() as f64
        },
        input_blake3: blake3::hash(input).to_hex().to_string(),
        output_blake3: blake3::hash(&out_bytes).to_hex().to_string(),
        num_funcs,
        opcode_5gram_jaccard_dist: j5,
        opcode_7gram_jaccard_dist: j7,
        nontrivial_funcs: nontrivial,
        canonical_func_hash_changed_ratio: changed,
    };

    Ok((out_bytes, m))
}
