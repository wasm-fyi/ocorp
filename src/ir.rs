use anyhow::{anyhow, bail, Context, Result};
use wasm_encoder as enc;
use wasmparser as wp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
}

impl ValType {
    pub fn from_wp(v: wp::ValType) -> Result<Self> {
        match v {
            wp::ValType::I32 => Ok(Self::I32),
            wp::ValType::I64 => Ok(Self::I64),
            wp::ValType::F32 => Ok(Self::F32),
            wp::ValType::F64 => Ok(Self::F64),
            other => bail!("non-MVP value type: {:?}", other),
        }
    }
    pub fn to_enc(self) -> enc::ValType {
        match self {
            Self::I32 => enc::ValType::I32,
            Self::I64 => enc::ValType::I64,
            Self::F32 => enc::ValType::F32,
            Self::F64 => enc::ValType::F64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockType {
    Empty,
    Result(ValType),
}

impl BlockType {
    pub fn from_wp(bt: wp::BlockType) -> Result<Self> {
        match bt {
            wp::BlockType::Empty => Ok(Self::Empty),
            wp::BlockType::Type(t) => Ok(Self::Result(ValType::from_wp(t)?)),
            wp::BlockType::FuncType(_) => bail!("multi-value block type is non-MVP"),
        }
    }
    pub fn to_enc(self) -> enc::BlockType {
        match self {
            Self::Empty => enc::BlockType::Empty,
            Self::Result(t) => enc::BlockType::Result(t.to_enc()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemArg {
    pub align: u32,
    pub offset: u32,
}

impl MemArg {
    pub fn from_wp(m: wp::MemArg) -> Result<Self> {
        if m.target != wp::MemArgTarget::Memory(0) {
            bail!("multi-memory ({:?}) is non-MVP", m.target);
        }
        let offset = u32::try_from(m.offset).context("memory64 offset is non-MVP")?;
        Ok(Self {
            align: m.align as u32,
            offset,
        })
    }
    pub fn to_enc(self) -> enc::MemArg {
        enc::MemArg {
            offset: self.offset as u64,
            align: self.align,
            target: enc::MemArgTarget::Memory(0),
            ordering: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstExpr {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    GlobalGet(u32),
}

impl ConstExpr {
    pub fn from_wp(ce: wp::ConstExpr<'_>) -> Result<Self> {
        let mut reader = ce.get_operators_reader();
        let op = reader.read()?;
        let end = reader.read()?;
        if !matches!(end, wp::Operator::End) {
            bail!("extended const expression is non-MVP");
        }
        match op {
            wp::Operator::I32Const { value } => Ok(Self::I32(value)),
            wp::Operator::I64Const { value } => Ok(Self::I64(value)),
            wp::Operator::F32Const { value } => Ok(Self::F32(value.bits())),
            wp::Operator::F64Const { value } => Ok(Self::F64(value.bits())),
            wp::Operator::GlobalGet { global_index } => Ok(Self::GlobalGet(global_index)),
            other => bail!("non-MVP const expr op: {:?}", other),
        }
    }
    pub fn to_enc(self) -> enc::ConstExpr {
        match self {
            Self::I32(v) => enc::ConstExpr::i32_const(v),
            Self::I64(v) => enc::ConstExpr::i64_const(v),
            Self::F32(bits) => enc::ConstExpr::f32_const(enc::Ieee32::new(bits)),
            Self::F64(bits) => enc::ConstExpr::f64_const(enc::Ieee64::new(bits)),
            Self::GlobalGet(idx) => enc::ConstExpr::global_get(idx),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportKind {
    Func(u32),
    Table { min: u32, max: Option<u32> },
    Memory { min: u32, max: Option<u32> },
    Global { val_type: ValType, mutable: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub kind: ImportKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableDef {
    pub min: u32,
    pub max: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryDef {
    pub min: u32,
    pub max: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalDef {
    pub val_type: ValType,
    pub mutable: bool,
    pub init: ConstExpr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Func,
    Table,
    Memory,
    Global,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub name: String,
    pub kind: ExportKind,
    pub index: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElemSegment {
    pub offset: ConstExpr,
    pub funcs: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataSegment {
    pub offset: ConstExpr,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncBody {
    pub type_idx: u32,
    /// Declared locals as RLE runs (count, type) — preserved explicitly for RLE shuffling.
    pub local_runs: Vec<(u32, ValType)>,
    /// Flat sequence of MVP operators (excluding the trailing function `End`).
    pub ops: Vec<MvpOp>,
}

impl FuncBody {
    pub fn flat_locals(&self) -> Vec<ValType> {
        let mut out = Vec::new();
        for &(cnt, ty) in &self.local_runs {
            for _ in 0..cnt {
                out.push(ty);
            }
        }
        out
    }

    pub fn set_flat_locals(&mut self, locals: &[ValType]) {
        self.local_runs.clear();
        for &ty in locals {
            if let Some(last) = self.local_runs.last_mut() {
                if last.1 == ty {
                    last.0 += 1;
                    continue;
                }
            }
            self.local_runs.push((1, ty));
        }
    }

    pub fn add_local(&mut self, num_params: u32, ty: ValType) -> u32 {
        let existing: u32 = self.local_runs.iter().map(|(c, _)| *c).sum();
        if let Some(last) = self.local_runs.last_mut() {
            if last.1 == ty {
                last.0 += 1;
                return num_params + existing;
            }
        }
        self.local_runs.push((1, ty));
        num_params + existing
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomSection {
    pub name: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct ModuleIR {
    pub types: Vec<FuncType>,
    pub imports: Vec<Import>,
    pub funcs: Vec<FuncBody>,
    pub tables: Vec<TableDef>,
    pub memories: Vec<MemoryDef>,
    pub globals: Vec<GlobalDef>,
    pub exports: Vec<Export>,
    pub start: Option<u32>,
    pub elems: Vec<ElemSegment>,
    pub data: Vec<DataSegment>,
    pub custom_sections: Vec<CustomSection>,
}

impl ModuleIR {
    pub fn num_imported_funcs(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.kind, ImportKind::Func(_)))
            .count() as u32
    }
    pub fn num_imported_globals(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.kind, ImportKind::Global { .. }))
            .count() as u32
    }
    pub fn func_type_idx(&self, func_idx: u32) -> u32 {
        let n_imp = self.num_imported_funcs();
        if func_idx < n_imp {
            let mut k = 0u32;
            for imp in &self.imports {
                if let ImportKind::Func(t) = imp.kind {
                    if k == func_idx {
                        return t;
                    }
                    k += 1;
                }
            }
            unreachable!()
        } else {
            self.funcs[(func_idx - n_imp) as usize].type_idx
        }
    }
    pub fn func_type(&self, func_idx: u32) -> &FuncType {
        &self.types[self.func_type_idx(func_idx) as usize]
    }
    pub fn global_type(&self, global_idx: u32) -> (ValType, bool) {
        let n_imp = self.num_imported_globals();
        if global_idx < n_imp {
            let mut k = 0u32;
            for imp in &self.imports {
                if let ImportKind::Global { val_type, mutable } = imp.kind {
                    if k == global_idx {
                        return (val_type, mutable);
                    }
                    k += 1;
                }
            }
            unreachable!()
        } else {
            let g = &self.globals[(global_idx - n_imp) as usize];
            (g.val_type, g.mutable)
        }
    }
}

/// Complete Wasm 1.0 (MVP) instruction set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MvpOp {
    // Control
    Unreachable,
    Nop,
    Block(BlockType),
    Loop(BlockType),
    If(BlockType),
    Else,
    End,
    Br(u32),
    BrIf(u32),
    BrTable { targets: Vec<u32>, default: u32 },
    Return,
    Call(u32),
    CallIndirect(u32),

    // Parametric
    Drop,
    Select,

    // Variable
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),

    // Memory
    I32Load(MemArg),
    I64Load(MemArg),
    F32Load(MemArg),
    F64Load(MemArg),
    I32Load8S(MemArg),
    I32Load8U(MemArg),
    I32Load16S(MemArg),
    I32Load16U(MemArg),
    I64Load8S(MemArg),
    I64Load8U(MemArg),
    I64Load16S(MemArg),
    I64Load16U(MemArg),
    I64Load32S(MemArg),
    I64Load32U(MemArg),
    I32Store(MemArg),
    I64Store(MemArg),
    F32Store(MemArg),
    F64Store(MemArg),
    I32Store8(MemArg),
    I32Store16(MemArg),
    I64Store8(MemArg),
    I64Store16(MemArg),
    I64Store32(MemArg),
    MemorySize,
    MemoryGrow,

    // Constants
    I32Const(i32),
    I64Const(i64),
    F32Const(u32),
    F64Const(u64),

    // i32 comparisons
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,

    // i64 comparisons
    I64Eqz,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,

    // f32 comparisons
    F32Eq,
    F32Ne,
    F32Lt,
    F32Gt,
    F32Le,
    F32Ge,

    // f64 comparisons
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,

    // i32 arithmetic
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,

    // i64 arithmetic
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,

    // f32 arithmetic
    F32Abs,
    F32Neg,
    F32Ceil,
    F32Floor,
    F32Trunc,
    F32Nearest,
    F32Sqrt,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Copysign,

    // f64 arithmetic
    F64Abs,
    F64Neg,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F64Sqrt,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,

    // Conversions
    I32WrapI64,
    I32TruncF32S,
    I32TruncF32U,
    I32TruncF64S,
    I32TruncF64U,
    I64ExtendI32S,
    I64ExtendI32U,
    I64TruncF32S,
    I64TruncF32U,
    I64TruncF64S,
    I64TruncF64U,
    F32ConvertI32S,
    F32ConvertI32U,
    F32ConvertI64S,
    F32ConvertI64U,
    F32DemoteF64,
    F64ConvertI32S,
    F64ConvertI32U,
    F64ConvertI64S,
    F64ConvertI64U,
    F64PromoteF32,
    I32ReinterpretF32,
    I64ReinterpretF64,
    F32ReinterpretI32,
    F64ReinterpretI64,
}

impl MvpOp {
    /// Index-erased canonical opcode tag for diversification metrics (n-gram Jaccard / hashing).
    pub fn canonical_tag(&self) -> u16 {
        use MvpOp::*;
        match self {
            Unreachable => 1,
            Nop => 2,
            Block(_) => 3,
            Loop(_) => 4,
            If(_) => 5,
            Else => 6,
            End => 7,
            Br(_) => 8,
            BrIf(_) => 9,
            BrTable { .. } => 10,
            Return => 11,
            Call(_) => 12,
            CallIndirect(_) => 13,
            Drop => 14,
            Select => 15,
            LocalGet(_) => 16,
            LocalSet(_) => 17,
            LocalTee(_) => 18,
            GlobalGet(_) => 19,
            GlobalSet(_) => 20,
            I32Load(_) => 21,
            I64Load(_) => 22,
            F32Load(_) => 23,
            F64Load(_) => 24,
            I32Load8S(_) => 25,
            I32Load8U(_) => 26,
            I32Load16S(_) => 27,
            I32Load16U(_) => 28,
            I64Load8S(_) => 29,
            I64Load8U(_) => 30,
            I64Load16S(_) => 31,
            I64Load16U(_) => 32,
            I64Load32S(_) => 33,
            I64Load32U(_) => 34,
            I32Store(_) => 35,
            I64Store(_) => 36,
            F32Store(_) => 37,
            F64Store(_) => 38,
            I32Store8(_) => 39,
            I32Store16(_) => 40,
            I64Store8(_) => 41,
            I64Store16(_) => 42,
            I64Store32(_) => 43,
            MemorySize => 44,
            MemoryGrow => 45,
            I32Const(_) => 46,
            I64Const(_) => 47,
            F32Const(_) => 48,
            F64Const(_) => 49,
            I32Eqz => 50,
            I32Eq => 51,
            I32Ne => 52,
            I32LtS => 53,
            I32LtU => 54,
            I32GtS => 55,
            I32GtU => 56,
            I32LeS => 57,
            I32LeU => 58,
            I32GeS => 59,
            I32GeU => 60,
            I64Eqz => 61,
            I64Eq => 62,
            I64Ne => 63,
            I64LtS => 64,
            I64LtU => 65,
            I64GtS => 66,
            I64GtU => 67,
            I64LeS => 68,
            I64LeU => 69,
            I64GeS => 70,
            I64GeU => 71,
            F32Eq => 72,
            F32Ne => 73,
            F32Lt => 74,
            F32Gt => 75,
            F32Le => 76,
            F32Ge => 77,
            F64Eq => 78,
            F64Ne => 79,
            F64Lt => 80,
            F64Gt => 81,
            F64Le => 82,
            F64Ge => 83,
            I32Clz => 84,
            I32Ctz => 85,
            I32Popcnt => 86,
            I32Add => 87,
            I32Sub => 88,
            I32Mul => 89,
            I32DivS => 90,
            I32DivU => 91,
            I32RemS => 92,
            I32RemU => 93,
            I32And => 94,
            I32Or => 95,
            I32Xor => 96,
            I32Shl => 97,
            I32ShrS => 98,
            I32ShrU => 99,
            I32Rotl => 100,
            I32Rotr => 101,
            I64Clz => 102,
            I64Ctz => 103,
            I64Popcnt => 104,
            I64Add => 105,
            I64Sub => 106,
            I64Mul => 107,
            I64DivS => 108,
            I64DivU => 109,
            I64RemS => 110,
            I64RemU => 111,
            I64And => 112,
            I64Or => 113,
            I64Xor => 114,
            I64Shl => 115,
            I64ShrS => 116,
            I64ShrU => 117,
            I64Rotl => 118,
            I64Rotr => 119,
            F32Abs => 120,
            F32Neg => 121,
            F32Ceil => 122,
            F32Floor => 123,
            F32Trunc => 124,
            F32Nearest => 125,
            F32Sqrt => 126,
            F32Add => 127,
            F32Sub => 128,
            F32Mul => 129,
            F32Div => 130,
            F32Min => 131,
            F32Max => 132,
            F32Copysign => 133,
            F64Abs => 134,
            F64Neg => 135,
            F64Ceil => 136,
            F64Floor => 137,
            F64Trunc => 138,
            F64Nearest => 139,
            F64Sqrt => 140,
            F64Add => 141,
            F64Sub => 142,
            F64Mul => 143,
            F64Div => 144,
            F64Min => 145,
            F64Max => 146,
            F64Copysign => 147,
            I32WrapI64 => 148,
            I32TruncF32S => 149,
            I32TruncF32U => 150,
            I32TruncF64S => 151,
            I32TruncF64U => 152,
            I64ExtendI32S => 153,
            I64ExtendI32U => 154,
            I64TruncF32S => 155,
            I64TruncF32U => 156,
            I64TruncF64S => 157,
            I64TruncF64U => 158,
            F32ConvertI32S => 159,
            F32ConvertI32U => 160,
            F32ConvertI64S => 161,
            F32ConvertI64U => 162,
            F32DemoteF64 => 163,
            F64ConvertI32S => 164,
            F64ConvertI32U => 165,
            F64ConvertI64S => 166,
            F64ConvertI64U => 167,
            F64PromoteF32 => 168,
            I32ReinterpretF32 => 169,
            I64ReinterpretF64 => 170,
            F32ReinterpretI32 => 171,
            F64ReinterpretI64 => 172,
        }
    }

    pub fn from_wp(op: wp::Operator<'_>) -> Result<Self> {
        use wp::Operator as W;
        Ok(match op {
            W::Unreachable => Self::Unreachable,
            W::Nop => Self::Nop,
            W::Block { blockty } => Self::Block(BlockType::from_wp(blockty)?),
            W::Loop { blockty } => Self::Loop(BlockType::from_wp(blockty)?),
            W::If { blockty } => Self::If(BlockType::from_wp(blockty)?),
            W::Else => Self::Else,
            W::End => Self::End,
            W::Br { relative_depth } => Self::Br(relative_depth),
            W::BrIf { relative_depth } => Self::BrIf(relative_depth),
            W::BrTable { targets } => {
                let mut t = Vec::new();
                for x in targets.targets() {
                    t.push(x?);
                }
                Self::BrTable {
                    targets: t,
                    default: targets.default(),
                }
            }
            W::Return => Self::Return,
            W::Call { function_index } => Self::Call(function_index),
            W::CallIndirect {
                type_index,
                table_index,
                ..
            } => {
                if table_index != 0 {
                    bail!("multi-table call_indirect is non-MVP");
                }
                Self::CallIndirect(type_index)
            }
            W::Drop => Self::Drop,
            W::Select => Self::Select,
            W::LocalGet { local_index } => Self::LocalGet(local_index),
            W::LocalSet { local_index } => Self::LocalSet(local_index),
            W::LocalTee { local_index } => Self::LocalTee(local_index),
            W::GlobalGet { global_index } => Self::GlobalGet(global_index),
            W::GlobalSet { global_index } => Self::GlobalSet(global_index),
            W::I32Load { memarg } => Self::I32Load(MemArg::from_wp(memarg)?),
            W::I64Load { memarg } => Self::I64Load(MemArg::from_wp(memarg)?),
            W::F32Load { memarg } => Self::F32Load(MemArg::from_wp(memarg)?),
            W::F64Load { memarg } => Self::F64Load(MemArg::from_wp(memarg)?),
            W::I32Load8S { memarg } => Self::I32Load8S(MemArg::from_wp(memarg)?),
            W::I32Load8U { memarg } => Self::I32Load8U(MemArg::from_wp(memarg)?),
            W::I32Load16S { memarg } => Self::I32Load16S(MemArg::from_wp(memarg)?),
            W::I32Load16U { memarg } => Self::I32Load16U(MemArg::from_wp(memarg)?),
            W::I64Load8S { memarg } => Self::I64Load8S(MemArg::from_wp(memarg)?),
            W::I64Load8U { memarg } => Self::I64Load8U(MemArg::from_wp(memarg)?),
            W::I64Load16S { memarg } => Self::I64Load16S(MemArg::from_wp(memarg)?),
            W::I64Load16U { memarg } => Self::I64Load16U(MemArg::from_wp(memarg)?),
            W::I64Load32S { memarg } => Self::I64Load32S(MemArg::from_wp(memarg)?),
            W::I64Load32U { memarg } => Self::I64Load32U(MemArg::from_wp(memarg)?),
            W::I32Store { memarg } => Self::I32Store(MemArg::from_wp(memarg)?),
            W::I64Store { memarg } => Self::I64Store(MemArg::from_wp(memarg)?),
            W::F32Store { memarg } => Self::F32Store(MemArg::from_wp(memarg)?),
            W::F64Store { memarg } => Self::F64Store(MemArg::from_wp(memarg)?),
            W::I32Store8 { memarg } => Self::I32Store8(MemArg::from_wp(memarg)?),
            W::I32Store16 { memarg } => Self::I32Store16(MemArg::from_wp(memarg)?),
            W::I64Store8 { memarg } => Self::I64Store8(MemArg::from_wp(memarg)?),
            W::I64Store16 { memarg } => Self::I64Store16(MemArg::from_wp(memarg)?),
            W::I64Store32 { memarg } => Self::I64Store32(MemArg::from_wp(memarg)?),
            W::MemorySize { mem } => {
                if mem != 0 {
                    bail!("multi-memory memory.size is non-MVP");
                }
                Self::MemorySize
            }
            W::MemoryGrow { mem } => {
                if mem != 0 {
                    bail!("multi-memory memory.grow is non-MVP");
                }
                Self::MemoryGrow
            }
            W::I32Const { value } => Self::I32Const(value),
            W::I64Const { value } => Self::I64Const(value),
            W::F32Const { value } => Self::F32Const(value.bits()),
            W::F64Const { value } => Self::F64Const(value.bits()),
            W::I32Eqz => Self::I32Eqz,
            W::I32Eq => Self::I32Eq,
            W::I32Ne => Self::I32Ne,
            W::I32LtS => Self::I32LtS,
            W::I32LtU => Self::I32LtU,
            W::I32GtS => Self::I32GtS,
            W::I32GtU => Self::I32GtU,
            W::I32LeS => Self::I32LeS,
            W::I32LeU => Self::I32LeU,
            W::I32GeS => Self::I32GeS,
            W::I32GeU => Self::I32GeU,
            W::I64Eqz => Self::I64Eqz,
            W::I64Eq => Self::I64Eq,
            W::I64Ne => Self::I64Ne,
            W::I64LtS => Self::I64LtS,
            W::I64LtU => Self::I64LtU,
            W::I64GtS => Self::I64GtS,
            W::I64GtU => Self::I64GtU,
            W::I64LeS => Self::I64LeS,
            W::I64LeU => Self::I64LeU,
            W::I64GeS => Self::I64GeS,
            W::I64GeU => Self::I64GeU,
            W::F32Eq => Self::F32Eq,
            W::F32Ne => Self::F32Ne,
            W::F32Lt => Self::F32Lt,
            W::F32Gt => Self::F32Gt,
            W::F32Le => Self::F32Le,
            W::F32Ge => Self::F32Ge,
            W::F64Eq => Self::F64Eq,
            W::F64Ne => Self::F64Ne,
            W::F64Lt => Self::F64Lt,
            W::F64Gt => Self::F64Gt,
            W::F64Le => Self::F64Le,
            W::F64Ge => Self::F64Ge,
            W::I32Clz => Self::I32Clz,
            W::I32Ctz => Self::I32Ctz,
            W::I32Popcnt => Self::I32Popcnt,
            W::I32Add => Self::I32Add,
            W::I32Sub => Self::I32Sub,
            W::I32Mul => Self::I32Mul,
            W::I32DivS => Self::I32DivS,
            W::I32DivU => Self::I32DivU,
            W::I32RemS => Self::I32RemS,
            W::I32RemU => Self::I32RemU,
            W::I32And => Self::I32And,
            W::I32Or => Self::I32Or,
            W::I32Xor => Self::I32Xor,
            W::I32Shl => Self::I32Shl,
            W::I32ShrS => Self::I32ShrS,
            W::I32ShrU => Self::I32ShrU,
            W::I32Rotl => Self::I32Rotl,
            W::I32Rotr => Self::I32Rotr,
            W::I64Clz => Self::I64Clz,
            W::I64Ctz => Self::I64Ctz,
            W::I64Popcnt => Self::I64Popcnt,
            W::I64Add => Self::I64Add,
            W::I64Sub => Self::I64Sub,
            W::I64Mul => Self::I64Mul,
            W::I64DivS => Self::I64DivS,
            W::I64DivU => Self::I64DivU,
            W::I64RemS => Self::I64RemS,
            W::I64RemU => Self::I64RemU,
            W::I64And => Self::I64And,
            W::I64Or => Self::I64Or,
            W::I64Xor => Self::I64Xor,
            W::I64Shl => Self::I64Shl,
            W::I64ShrS => Self::I64ShrS,
            W::I64ShrU => Self::I64ShrU,
            W::I64Rotl => Self::I64Rotl,
            W::I64Rotr => Self::I64Rotr,
            W::F32Abs => Self::F32Abs,
            W::F32Neg => Self::F32Neg,
            W::F32Ceil => Self::F32Ceil,
            W::F32Floor => Self::F32Floor,
            W::F32Trunc => Self::F32Trunc,
            W::F32Nearest => Self::F32Nearest,
            W::F32Sqrt => Self::F32Sqrt,
            W::F32Add => Self::F32Add,
            W::F32Sub => Self::F32Sub,
            W::F32Mul => Self::F32Mul,
            W::F32Div => Self::F32Div,
            W::F32Min => Self::F32Min,
            W::F32Max => Self::F32Max,
            W::F32Copysign => Self::F32Copysign,
            W::F64Abs => Self::F64Abs,
            W::F64Neg => Self::F64Neg,
            W::F64Ceil => Self::F64Ceil,
            W::F64Floor => Self::F64Floor,
            W::F64Trunc => Self::F64Trunc,
            W::F64Nearest => Self::F64Nearest,
            W::F64Sqrt => Self::F64Sqrt,
            W::F64Add => Self::F64Add,
            W::F64Sub => Self::F64Sub,
            W::F64Mul => Self::F64Mul,
            W::F64Div => Self::F64Div,
            W::F64Min => Self::F64Min,
            W::F64Max => Self::F64Max,
            W::F64Copysign => Self::F64Copysign,
            W::I32WrapI64 => Self::I32WrapI64,
            W::I32TruncF32S => Self::I32TruncF32S,
            W::I32TruncF32U => Self::I32TruncF32U,
            W::I32TruncF64S => Self::I32TruncF64S,
            W::I32TruncF64U => Self::I32TruncF64U,
            W::I64ExtendI32S => Self::I64ExtendI32S,
            W::I64ExtendI32U => Self::I64ExtendI32U,
            W::I64TruncF32S => Self::I64TruncF32S,
            W::I64TruncF32U => Self::I64TruncF32U,
            W::I64TruncF64S => Self::I64TruncF64S,
            W::I64TruncF64U => Self::I64TruncF64U,
            W::F32ConvertI32S => Self::F32ConvertI32S,
            W::F32ConvertI32U => Self::F32ConvertI32U,
            W::F32ConvertI64S => Self::F32ConvertI64S,
            W::F32ConvertI64U => Self::F32ConvertI64U,
            W::F32DemoteF64 => Self::F32DemoteF64,
            W::F64ConvertI32S => Self::F64ConvertI32S,
            W::F64ConvertI32U => Self::F64ConvertI32U,
            W::F64ConvertI64S => Self::F64ConvertI64S,
            W::F64ConvertI64U => Self::F64ConvertI64U,
            W::F64PromoteF32 => Self::F64PromoteF32,
            W::I32ReinterpretF32 => Self::I32ReinterpretF32,
            W::I64ReinterpretF64 => Self::I64ReinterpretF64,
            W::F32ReinterpretI32 => Self::F32ReinterpretI32,
            W::F64ReinterpretI64 => Self::F64ReinterpretI64,
            other => bail!("non-MVP operator: {:?}", other),
        })
    }

    pub fn emit(&self, f: &mut enc::Function) {
        use enc::Instruction as I;
        match self {
            Self::Unreachable => f.instruction(&I::Unreachable),
            Self::Nop => f.instruction(&I::Nop),
            Self::Block(bt) => f.instruction(&I::Block(bt.to_enc())),
            Self::Loop(bt) => f.instruction(&I::Loop(bt.to_enc())),
            Self::If(bt) => f.instruction(&I::If(bt.to_enc())),
            Self::Else => f.instruction(&I::Else),
            Self::End => f.instruction(&I::End),
            Self::Br(d) => f.instruction(&I::Br(*d)),
            Self::BrIf(d) => f.instruction(&I::BrIf(*d)),
            Self::BrTable { targets, default } => {
                f.instruction(&I::BrTable(targets.as_slice().into(), *default))
            }
            Self::Return => f.instruction(&I::Return),
            Self::Call(idx) => f.instruction(&I::Call(*idx)),
            Self::CallIndirect(ty) => f.instruction(&I::CallIndirect {
                type_index: *ty,
                table_index: 0,
            }),
            Self::Drop => f.instruction(&I::Drop),
            Self::Select => f.instruction(&I::Select),
            Self::LocalGet(i) => f.instruction(&I::LocalGet(*i)),
            Self::LocalSet(i) => f.instruction(&I::LocalSet(*i)),
            Self::LocalTee(i) => f.instruction(&I::LocalTee(*i)),
            Self::GlobalGet(i) => f.instruction(&I::GlobalGet(*i)),
            Self::GlobalSet(i) => f.instruction(&I::GlobalSet(*i)),
            Self::I32Load(m) => f.instruction(&I::I32Load(m.to_enc())),
            Self::I64Load(m) => f.instruction(&I::I64Load(m.to_enc())),
            Self::F32Load(m) => f.instruction(&I::F32Load(m.to_enc())),
            Self::F64Load(m) => f.instruction(&I::F64Load(m.to_enc())),
            Self::I32Load8S(m) => f.instruction(&I::I32Load8S(m.to_enc())),
            Self::I32Load8U(m) => f.instruction(&I::I32Load8U(m.to_enc())),
            Self::I32Load16S(m) => f.instruction(&I::I32Load16S(m.to_enc())),
            Self::I32Load16U(m) => f.instruction(&I::I32Load16U(m.to_enc())),
            Self::I64Load8S(m) => f.instruction(&I::I64Load8S(m.to_enc())),
            Self::I64Load8U(m) => f.instruction(&I::I64Load8U(m.to_enc())),
            Self::I64Load16S(m) => f.instruction(&I::I64Load16S(m.to_enc())),
            Self::I64Load16U(m) => f.instruction(&I::I64Load16U(m.to_enc())),
            Self::I64Load32S(m) => f.instruction(&I::I64Load32S(m.to_enc())),
            Self::I64Load32U(m) => f.instruction(&I::I64Load32U(m.to_enc())),
            Self::I32Store(m) => f.instruction(&I::I32Store(m.to_enc())),
            Self::I64Store(m) => f.instruction(&I::I64Store(m.to_enc())),
            Self::F32Store(m) => f.instruction(&I::F32Store(m.to_enc())),
            Self::F64Store(m) => f.instruction(&I::F64Store(m.to_enc())),
            Self::I32Store8(m) => f.instruction(&I::I32Store8(m.to_enc())),
            Self::I32Store16(m) => f.instruction(&I::I32Store16(m.to_enc())),
            Self::I64Store8(m) => f.instruction(&I::I64Store8(m.to_enc())),
            Self::I64Store16(m) => f.instruction(&I::I64Store16(m.to_enc())),
            Self::I64Store32(m) => f.instruction(&I::I64Store32(m.to_enc())),
            Self::MemorySize => f.instruction(&I::MemorySize(0)),
            Self::MemoryGrow => f.instruction(&I::MemoryGrow(0)),
            Self::I32Const(v) => f.instruction(&I::I32Const(*v)),
            Self::I64Const(v) => f.instruction(&I::I64Const(*v)),
            Self::F32Const(b) => f.instruction(&I::F32Const(enc::Ieee32::new(*b))),
            Self::F64Const(b) => f.instruction(&I::F64Const(enc::Ieee64::new(*b))),
            Self::I32Eqz => f.instruction(&I::I32Eqz),
            Self::I32Eq => f.instruction(&I::I32Eq),
            Self::I32Ne => f.instruction(&I::I32Ne),
            Self::I32LtS => f.instruction(&I::I32LtS),
            Self::I32LtU => f.instruction(&I::I32LtU),
            Self::I32GtS => f.instruction(&I::I32GtS),
            Self::I32GtU => f.instruction(&I::I32GtU),
            Self::I32LeS => f.instruction(&I::I32LeS),
            Self::I32LeU => f.instruction(&I::I32LeU),
            Self::I32GeS => f.instruction(&I::I32GeS),
            Self::I32GeU => f.instruction(&I::I32GeU),
            Self::I64Eqz => f.instruction(&I::I64Eqz),
            Self::I64Eq => f.instruction(&I::I64Eq),
            Self::I64Ne => f.instruction(&I::I64Ne),
            Self::I64LtS => f.instruction(&I::I64LtS),
            Self::I64LtU => f.instruction(&I::I64LtU),
            Self::I64GtS => f.instruction(&I::I64GtS),
            Self::I64GtU => f.instruction(&I::I64GtU),
            Self::I64LeS => f.instruction(&I::I64LeS),
            Self::I64LeU => f.instruction(&I::I64LeU),
            Self::I64GeS => f.instruction(&I::I64GeS),
            Self::I64GeU => f.instruction(&I::I64GeU),
            Self::F32Eq => f.instruction(&I::F32Eq),
            Self::F32Ne => f.instruction(&I::F32Ne),
            Self::F32Lt => f.instruction(&I::F32Lt),
            Self::F32Gt => f.instruction(&I::F32Gt),
            Self::F32Le => f.instruction(&I::F32Le),
            Self::F32Ge => f.instruction(&I::F32Ge),
            Self::F64Eq => f.instruction(&I::F64Eq),
            Self::F64Ne => f.instruction(&I::F64Ne),
            Self::F64Lt => f.instruction(&I::F64Lt),
            Self::F64Gt => f.instruction(&I::F64Gt),
            Self::F64Le => f.instruction(&I::F64Le),
            Self::F64Ge => f.instruction(&I::F64Ge),
            Self::I32Clz => f.instruction(&I::I32Clz),
            Self::I32Ctz => f.instruction(&I::I32Ctz),
            Self::I32Popcnt => f.instruction(&I::I32Popcnt),
            Self::I32Add => f.instruction(&I::I32Add),
            Self::I32Sub => f.instruction(&I::I32Sub),
            Self::I32Mul => f.instruction(&I::I32Mul),
            Self::I32DivS => f.instruction(&I::I32DivS),
            Self::I32DivU => f.instruction(&I::I32DivU),
            Self::I32RemS => f.instruction(&I::I32RemS),
            Self::I32RemU => f.instruction(&I::I32RemU),
            Self::I32And => f.instruction(&I::I32And),
            Self::I32Or => f.instruction(&I::I32Or),
            Self::I32Xor => f.instruction(&I::I32Xor),
            Self::I32Shl => f.instruction(&I::I32Shl),
            Self::I32ShrS => f.instruction(&I::I32ShrS),
            Self::I32ShrU => f.instruction(&I::I32ShrU),
            Self::I32Rotl => f.instruction(&I::I32Rotl),
            Self::I32Rotr => f.instruction(&I::I32Rotr),
            Self::I64Clz => f.instruction(&I::I64Clz),
            Self::I64Ctz => f.instruction(&I::I64Ctz),
            Self::I64Popcnt => f.instruction(&I::I64Popcnt),
            Self::I64Add => f.instruction(&I::I64Add),
            Self::I64Sub => f.instruction(&I::I64Sub),
            Self::I64Mul => f.instruction(&I::I64Mul),
            Self::I64DivS => f.instruction(&I::I64DivS),
            Self::I64DivU => f.instruction(&I::I64DivU),
            Self::I64RemS => f.instruction(&I::I64RemS),
            Self::I64RemU => f.instruction(&I::I64RemU),
            Self::I64And => f.instruction(&I::I64And),
            Self::I64Or => f.instruction(&I::I64Or),
            Self::I64Xor => f.instruction(&I::I64Xor),
            Self::I64Shl => f.instruction(&I::I64Shl),
            Self::I64ShrS => f.instruction(&I::I64ShrS),
            Self::I64ShrU => f.instruction(&I::I64ShrU),
            Self::I64Rotl => f.instruction(&I::I64Rotl),
            Self::I64Rotr => f.instruction(&I::I64Rotr),
            Self::F32Abs => f.instruction(&I::F32Abs),
            Self::F32Neg => f.instruction(&I::F32Neg),
            Self::F32Ceil => f.instruction(&I::F32Ceil),
            Self::F32Floor => f.instruction(&I::F32Floor),
            Self::F32Trunc => f.instruction(&I::F32Trunc),
            Self::F32Nearest => f.instruction(&I::F32Nearest),
            Self::F32Sqrt => f.instruction(&I::F32Sqrt),
            Self::F32Add => f.instruction(&I::F32Add),
            Self::F32Sub => f.instruction(&I::F32Sub),
            Self::F32Mul => f.instruction(&I::F32Mul),
            Self::F32Div => f.instruction(&I::F32Div),
            Self::F32Min => f.instruction(&I::F32Min),
            Self::F32Max => f.instruction(&I::F32Max),
            Self::F32Copysign => f.instruction(&I::F32Copysign),
            Self::F64Abs => f.instruction(&I::F64Abs),
            Self::F64Neg => f.instruction(&I::F64Neg),
            Self::F64Ceil => f.instruction(&I::F64Ceil),
            Self::F64Floor => f.instruction(&I::F64Floor),
            Self::F64Trunc => f.instruction(&I::F64Trunc),
            Self::F64Nearest => f.instruction(&I::F64Nearest),
            Self::F64Sqrt => f.instruction(&I::F64Sqrt),
            Self::F64Add => f.instruction(&I::F64Add),
            Self::F64Sub => f.instruction(&I::F64Sub),
            Self::F64Mul => f.instruction(&I::F64Mul),
            Self::F64Div => f.instruction(&I::F64Div),
            Self::F64Min => f.instruction(&I::F64Min),
            Self::F64Max => f.instruction(&I::F64Max),
            Self::F64Copysign => f.instruction(&I::F64Copysign),
            Self::I32WrapI64 => f.instruction(&I::I32WrapI64),
            Self::I32TruncF32S => f.instruction(&I::I32TruncF32S),
            Self::I32TruncF32U => f.instruction(&I::I32TruncF32U),
            Self::I32TruncF64S => f.instruction(&I::I32TruncF64S),
            Self::I32TruncF64U => f.instruction(&I::I32TruncF64U),
            Self::I64ExtendI32S => f.instruction(&I::I64ExtendI32S),
            Self::I64ExtendI32U => f.instruction(&I::I64ExtendI32U),
            Self::I64TruncF32S => f.instruction(&I::I64TruncF32S),
            Self::I64TruncF32U => f.instruction(&I::I64TruncF32U),
            Self::I64TruncF64S => f.instruction(&I::I64TruncF64S),
            Self::I64TruncF64U => f.instruction(&I::I64TruncF64U),
            Self::F32ConvertI32S => f.instruction(&I::F32ConvertI32S),
            Self::F32ConvertI32U => f.instruction(&I::F32ConvertI32U),
            Self::F32ConvertI64S => f.instruction(&I::F32ConvertI64S),
            Self::F32ConvertI64U => f.instruction(&I::F32ConvertI64U),
            Self::F32DemoteF64 => f.instruction(&I::F32DemoteF64),
            Self::F64ConvertI32S => f.instruction(&I::F64ConvertI32S),
            Self::F64ConvertI32U => f.instruction(&I::F64ConvertI32U),
            Self::F64ConvertI64S => f.instruction(&I::F64ConvertI64S),
            Self::F64ConvertI64U => f.instruction(&I::F64ConvertI64U),
            Self::F64PromoteF32 => f.instruction(&I::F64PromoteF32),
            Self::I32ReinterpretF32 => f.instruction(&I::I32ReinterpretF32),
            Self::I64ReinterpretF64 => f.instruction(&I::I64ReinterpretF64),
            Self::F32ReinterpretI32 => f.instruction(&I::F32ReinterpretI32),
            Self::F64ReinterpretI64 => f.instruction(&I::F64ReinterpretI64),
        };
    }
}

pub fn validate_mvp(bytes: &[u8]) -> Result<()> {
    let mut validator = wp::Validator::new_with_features(wp::WasmFeatures::WASM1);
    validator
        .validate_all(bytes)
        .map_err(|e| anyhow!("strict Wasm 1.0 (MVP) validation failed: {e}"))?;
    Ok(())
}

pub fn parse_mvp(bytes: &[u8]) -> Result<ModuleIR> {
    validate_mvp(bytes)?;
    let mut m = ModuleIR::default();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut body_idx = 0usize;

    for payload in wp::Parser::new(0).parse_all(bytes) {
        match payload? {
            wp::Payload::TypeSection(reader) => {
                for rec_group in reader {
                    for sub_ty in rec_group?.into_types() {
                        match sub_ty.composite_type.inner {
                            wp::CompositeInnerType::Func(ft) => {
                                let params = ft
                                    .params()
                                    .iter()
                                    .copied()
                                    .map(ValType::from_wp)
                                    .collect::<Result<Vec<_>>>()?;
                                let results = ft
                                    .results()
                                    .iter()
                                    .copied()
                                    .map(ValType::from_wp)
                                    .collect::<Result<Vec<_>>>()?;
                                if results.len() > 1 {
                                    bail!("multi-value return is non-MVP");
                                }
                                m.types.push(FuncType { params, results });
                            }
                            other => bail!("non-MVP composite type: {:?}", other),
                        }
                    }
                }
            }
            wp::Payload::ImportSection(reader) => {
                for imp in reader.into_imports() {
                    let imp = imp?;
                    let kind = match imp.ty {
                        wp::TypeRef::Func(idx) | wp::TypeRef::FuncExact(idx) => {
                            ImportKind::Func(idx)
                        }
                        wp::TypeRef::Table(t) => ImportKind::Table {
                            min: u32::try_from(t.initial)?,
                            max: t.maximum.map(u32::try_from).transpose()?,
                        },
                        wp::TypeRef::Memory(mem) => ImportKind::Memory {
                            min: u32::try_from(mem.initial)?,
                            max: mem.maximum.map(u32::try_from).transpose()?,
                        },
                        wp::TypeRef::Global(g) => ImportKind::Global {
                            val_type: ValType::from_wp(g.content_type)?,
                            mutable: g.mutable,
                        },
                        wp::TypeRef::Tag(_) => bail!("exception tags are non-MVP"),
                    };
                    m.imports.push(Import {
                        module: imp.module.to_string(),
                        name: imp.name.to_string(),
                        kind,
                    });
                }
            }
            wp::Payload::FunctionSection(reader) => {
                for ty_idx in reader {
                    func_type_indices.push(ty_idx?);
                }
            }
            wp::Payload::TableSection(reader) => {
                for tbl in reader {
                    let tbl = tbl?;
                    m.tables.push(TableDef {
                        min: u32::try_from(tbl.ty.initial)?,
                        max: tbl.ty.maximum.map(u32::try_from).transpose()?,
                    });
                }
            }
            wp::Payload::MemorySection(reader) => {
                for mem in reader {
                    let mem = mem?;
                    m.memories.push(MemoryDef {
                        min: u32::try_from(mem.initial)?,
                        max: mem.maximum.map(u32::try_from).transpose()?,
                    });
                }
            }
            wp::Payload::GlobalSection(reader) => {
                for g in reader {
                    let g = g?;
                    m.globals.push(GlobalDef {
                        val_type: ValType::from_wp(g.ty.content_type)?,
                        mutable: g.ty.mutable,
                        init: ConstExpr::from_wp(g.init_expr)?,
                    });
                }
            }
            wp::Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp?;
                    let kind = match exp.kind {
                        wp::ExternalKind::Func | wp::ExternalKind::FuncExact => ExportKind::Func,
                        wp::ExternalKind::Table => ExportKind::Table,
                        wp::ExternalKind::Memory => ExportKind::Memory,
                        wp::ExternalKind::Global => ExportKind::Global,
                        wp::ExternalKind::Tag => bail!("tag export is non-MVP"),
                    };
                    m.exports.push(Export {
                        name: exp.name.to_string(),
                        kind,
                        index: exp.index,
                    });
                }
            }
            wp::Payload::StartSection { func, .. } => {
                m.start = Some(func);
            }
            wp::Payload::ElementSection(reader) => {
                for elem in reader {
                    let elem = elem?;
                    let offset = match elem.kind {
                        wp::ElementKind::Active {
                            table_index,
                            offset_expr,
                        } => {
                            if table_index.unwrap_or(0) != 0 {
                                bail!("multi-table elem is non-MVP");
                            }
                            ConstExpr::from_wp(offset_expr)?
                        }
                        _ => bail!("non-active elem segment is non-MVP"),
                    };
                    let mut funcs = Vec::new();
                    match elem.items {
                        wp::ElementItems::Functions(r) => {
                            for fidx in r {
                                funcs.push(fidx?);
                            }
                        }
                        wp::ElementItems::Expressions(_, _) => {
                            bail!("elem expressions are non-MVP")
                        }
                    }
                    m.elems.push(ElemSegment { offset, funcs });
                }
            }
            wp::Payload::CodeSectionEntry(body) => {
                let mut local_runs = Vec::new();
                for l in body.get_locals_reader()? {
                    let (cnt, vt) = l?;
                    local_runs.push((cnt, ValType::from_wp(vt)?));
                }
                let mut ops = Vec::new();
                let mut ops_reader = body.get_operators_reader()?;
                while !ops_reader.eof() {
                    ops.push(MvpOp::from_wp(ops_reader.read()?)?);
                }
                // Strip the trailing function-closing End
                if !matches!(ops.pop(), Some(MvpOp::End)) {
                    bail!("function body did not end with End");
                }
                let type_idx = *func_type_indices
                    .get(body_idx)
                    .ok_or_else(|| anyhow!("code entry out of bounds"))?;
                body_idx += 1;
                m.funcs.push(FuncBody {
                    type_idx,
                    local_runs,
                    ops,
                });
            }
            wp::Payload::DataSection(reader) => {
                for d in reader {
                    let d = d?;
                    let offset = match d.kind {
                        wp::DataKind::Active {
                            memory_index,
                            offset_expr,
                        } => {
                            if memory_index != 0 {
                                bail!("multi-memory data segment is non-MVP");
                            }
                            ConstExpr::from_wp(offset_expr)?
                        }
                        wp::DataKind::Passive => bail!("passive data segment is non-MVP"),
                    };
                    m.data.push(DataSegment {
                        offset,
                        bytes: d.data.to_vec(),
                    });
                }
            }
            wp::Payload::CustomSection(c) => {
                m.custom_sections.push(CustomSection {
                    name: c.name().to_string(),
                    data: c.data().to_vec(),
                });
            }
            wp::Payload::Version { .. }
            | wp::Payload::CodeSectionStart { .. }
            | wp::Payload::End(_) => {}
            other => bail!("non-MVP section: {:?}", other),
        }
    }

    Ok(m)
}

pub fn encode_mvp(m: &ModuleIR, keep_custom: bool) -> Vec<u8> {
    encode_mvp_with_leb(m, keep_custom, None)
}

/// Encode `ModuleIR` to strict Wasm 1.0 (MVP) bytes.
/// When `leb_pad` is `Some((seed, prob))`, randomly pads legal-width ULEB128/SLEB128
/// immediates in the Code section (up to Wasm 1.0's legal 5-byte u32/i32 and 10-byte i64
/// limits) — 0% steady-state runtime cost, crushes raw 8/16-byte chunk overlap!
pub fn encode_mvp_with_leb(
    m: &ModuleIR,
    keep_custom: bool,
    leb_pad: Option<(u64, f64)>,
) -> Vec<u8> {
    let mut out = enc::Module::new();

    if !m.types.is_empty() {
        let mut s = enc::TypeSection::new();
        for ft in &m.types {
            let p: Vec<_> = ft.params.iter().map(|t| t.to_enc()).collect();
            let r: Vec<_> = ft.results.iter().map(|t| t.to_enc()).collect();
            s.ty().function(p, r);
        }
        out.section(&s);
    }

    if !m.imports.is_empty() {
        let mut s = enc::ImportSection::new();
        for imp in &m.imports {
            let entity = match imp.kind {
                ImportKind::Func(idx) => enc::EntityType::Function(idx),
                ImportKind::Table { min, max } => enc::EntityType::Table(enc::TableType {
                    element_type: enc::RefType::FUNCREF,
                    minimum: min as u64,
                    maximum: max.map(|x| x as u64),
                    table64: false,
                    shared: false,
                }),
                ImportKind::Memory { min, max } => enc::EntityType::Memory(enc::MemoryType {
                    minimum: min as u64,
                    maximum: max.map(|x| x as u64),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
                ImportKind::Global { val_type, mutable } => {
                    enc::EntityType::Global(enc::GlobalType {
                        val_type: val_type.to_enc(),
                        mutable,
                        shared: false,
                    })
                }
            };
            s.import(&imp.module, &imp.name, entity);
        }
        out.section(&s);
    }

    if !m.funcs.is_empty() {
        let mut s = enc::FunctionSection::new();
        for f in &m.funcs {
            s.function(f.type_idx);
        }
        out.section(&s);
    }

    if !m.tables.is_empty() {
        let mut s = enc::TableSection::new();
        for t in &m.tables {
            s.table(enc::TableType {
                element_type: enc::RefType::FUNCREF,
                minimum: t.min as u64,
                maximum: t.max.map(|x| x as u64),
                table64: false,
                shared: false,
            });
        }
        out.section(&s);
    }

    if !m.memories.is_empty() {
        let mut s = enc::MemorySection::new();
        for mem in &m.memories {
            s.memory(enc::MemoryType {
                minimum: mem.min as u64,
                maximum: mem.max.map(|x| x as u64),
                memory64: false,
                shared: false,
                page_size_log2: None,
            });
        }
        out.section(&s);
    }

    if !m.globals.is_empty() {
        let mut s = enc::GlobalSection::new();
        for g in &m.globals {
            s.global(
                enc::GlobalType {
                    val_type: g.val_type.to_enc(),
                    mutable: g.mutable,
                    shared: false,
                },
                &g.init.to_enc(),
            );
        }
        out.section(&s);
    }

    if !m.exports.is_empty() {
        let mut s = enc::ExportSection::new();
        for exp in &m.exports {
            let kind = match exp.kind {
                ExportKind::Func => enc::ExportKind::Func,
                ExportKind::Table => enc::ExportKind::Table,
                ExportKind::Memory => enc::ExportKind::Memory,
                ExportKind::Global => enc::ExportKind::Global,
            };
            s.export(&exp.name, kind, exp.index);
        }
        out.section(&s);
    }

    if let Some(start_fn) = m.start {
        out.section(&enc::StartSection {
            function_index: start_fn,
        });
    }

    if !m.elems.is_empty() {
        let mut s = enc::ElementSection::new();
        for elem in &m.elems {
            s.active(
                None,
                &elem.offset.to_enc(),
                enc::Elements::Functions(elem.funcs.as_slice().into()),
            );
        }
        out.section(&s);
    }

    if !m.funcs.is_empty() {
        if let Some((seed, prob)) = leb_pad {
            let code_payload = encode_code_section_padded(&m.funcs, seed, prob);
            out.section(&enc::RawSection {
                id: enc::SectionId::Code as u8,
                data: &code_payload,
            });
        } else {
            let mut s = enc::CodeSection::new();
            for fb in &m.funcs {
                let mut f = enc::Function::new(fb.local_runs.iter().map(|&(c, t)| (c, t.to_enc())));
                for op in &fb.ops {
                    op.emit(&mut f);
                }
                f.instruction(&enc::Instruction::End);
                s.function(&f);
            }
            out.section(&s);
        }
    }

    if !m.data.is_empty() {
        let mut s = enc::DataSection::new();
        for d in &m.data {
            s.active(0, &d.offset.to_enc(), d.bytes.iter().copied());
        }
        out.section(&s);
    }

    if keep_custom {
        for c in &m.custom_sections {
            out.section(&enc::CustomSection {
                name: c.name.as_str().into(),
                data: c.data.as_slice().into(),
            });
        }
    }

    out.finish()
}

fn write_uleb32_exact(buf: &mut Vec<u8>, mut v: u32, len: usize) {
    for i in 0..len {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if i + 1 < len {
            byte |= 0x80;
        }
        buf.push(byte);
    }
}

fn min_uleb32_len(mut v: u32) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn write_uleb32_padded(buf: &mut Vec<u8>, v: u32, rng: &mut impl rand::Rng, prob: f64) {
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
    write_uleb32_exact(buf, v, target);
}

fn min_sleb32_len(mut v: i32) -> usize {
    let mut n = 0;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        n += 1;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            return n;
        }
    }
}

fn write_sleb32_padded(buf: &mut Vec<u8>, mut v: i32, rng: &mut impl rand::Rng, prob: f64) {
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
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            return n;
        }
    }
}

fn write_sleb64_padded(buf: &mut Vec<u8>, mut v: i64, rng: &mut impl rand::Rng, prob: f64) {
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

fn mem_opcode_and_arg(op: &MvpOp) -> Option<(u8, MemArg)> {
    use MvpOp::*;
    Some(match *op {
        I32Load(m) => (0x28, m),
        I64Load(m) => (0x29, m),
        F32Load(m) => (0x2a, m),
        F64Load(m) => (0x2b, m),
        I32Load8S(m) => (0x2c, m),
        I32Load8U(m) => (0x2d, m),
        I32Load16S(m) => (0x2e, m),
        I32Load16U(m) => (0x2f, m),
        I64Load8S(m) => (0x30, m),
        I64Load8U(m) => (0x31, m),
        I64Load16S(m) => (0x32, m),
        I64Load16U(m) => (0x33, m),
        I64Load32S(m) => (0x34, m),
        I64Load32U(m) => (0x35, m),
        I32Store(m) => (0x36, m),
        I64Store(m) => (0x37, m),
        F32Store(m) => (0x38, m),
        F64Store(m) => (0x39, m),
        I32Store8(m) => (0x3a, m),
        I32Store16(m) => (0x3b, m),
        I64Store8(m) => (0x3c, m),
        I64Store16(m) => (0x3d, m),
        I64Store32(m) => (0x3e, m),
        _ => return None,
    })
}

fn encode_code_section_padded(funcs: &[FuncBody], seed: u64, prob: f64) -> Vec<u8> {
    let mut section = Vec::new();
    let n = funcs.len() as u32;
    write_uleb32_exact(&mut section, n, min_uleb32_len(n));

    let mut raw_buf = Vec::with_capacity(16);
    for (fi, fb) in funcs.iter().enumerate() {
        let mut rng = crate::rng::derive_rng(seed, "encode/leb_pad", fi as u32);
        let mut f = enc::Function::new(fb.local_runs.iter().map(|&(c, t)| (c, t.to_enc())));

        for op in &fb.ops {
            raw_buf.clear();
            match *op {
                MvpOp::LocalGet(idx) => {
                    raw_buf.push(0x20);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::LocalSet(idx) => {
                    raw_buf.push(0x21);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::LocalTee(idx) => {
                    raw_buf.push(0x22);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::GlobalGet(idx) => {
                    raw_buf.push(0x23);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::GlobalSet(idx) => {
                    raw_buf.push(0x24);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::Br(d) => {
                    raw_buf.push(0x0c);
                    write_uleb32_padded(&mut raw_buf, d, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::BrIf(d) => {
                    raw_buf.push(0x0d);
                    write_uleb32_padded(&mut raw_buf, d, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::Call(idx) => {
                    raw_buf.push(0x10);
                    write_uleb32_padded(&mut raw_buf, idx, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::I32Const(v) => {
                    raw_buf.push(0x41);
                    write_sleb32_padded(&mut raw_buf, v, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                MvpOp::I64Const(v) => {
                    raw_buf.push(0x42);
                    write_sleb64_padded(&mut raw_buf, v, &mut rng, prob);
                    f.raw(raw_buf.iter().copied());
                }
                _ => {
                    if let Some((opcode, ma)) = mem_opcode_and_arg(op) {
                        raw_buf.push(opcode);
                        write_uleb32_padded(&mut raw_buf, ma.align, &mut rng, prob * 0.5);
                        write_uleb32_padded(&mut raw_buf, ma.offset, &mut rng, prob);
                        f.raw(raw_buf.iter().copied());
                    } else {
                        op.emit(&mut f);
                    }
                }
            }
        }
        f.instruction(&enc::Instruction::End);

        let mut body_bytes = Vec::new();
        wasm_encoder::Encode::encode(&f, &mut body_bytes);
        section.extend_from_slice(&body_bytes);
    }
    section
}
