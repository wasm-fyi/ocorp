use ocorp::ir::{
    encode_mvp, validate_mvp, BlockType, ConstExpr, DataSegment, Export, ExportKind, FuncBody,
    FuncType, GlobalDef, MemArg, MemoryDef, ModuleIR, MvpOp, ValType,
};
use ocorp::{diversify_bytes, Config, Level};

fn build_rich_test_module() -> Vec<u8> {
    let mut m = ModuleIR::default();
    // Type 0: (i32, i32) -> i32
    m.types.push(FuncType {
        params: vec![ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    });
    // Type 1: (i32, i32, i32) -> i32 (internal helper with 3 params for param permutation)
    m.types.push(FuncType {
        params: vec![ValType::I32, ValType::I32, ValType::I32],
        results: vec![ValType::I32],
    });
    // Type 2: (f32, f32) -> i32 (float cmp + NaN edge case)
    m.types.push(FuncType {
        params: vec![ValType::F32, ValType::F32],
        results: vec![ValType::I32],
    });

    m.memories.push(MemoryDef {
        min: 1,
        max: Some(4),
    });
    m.globals.push(GlobalDef {
        val_type: ValType::I32,
        mutable: true,
        init: ConstExpr::I32(10),
    });
    m.globals.push(GlobalDef {
        val_type: ValType::I32,
        mutable: true,
        init: ConstExpr::I32(20),
    });
    m.data.push(DataSegment {
        offset: ConstExpr::I32(0),
        bytes: (0..64u8).collect(),
    });

    // Func 0: exported compute(a, b) -> i32
    m.funcs.push(FuncBody {
        type_idx: 0,
        local_runs: vec![(4, ValType::I32)],
        ops: vec![
            // Killed def-use web on local 2 (for live-range splitting)
            MvpOp::LocalGet(0),
            MvpOp::I32Const(7),
            MvpOp::I32Add,
            MvpOp::LocalSet(2),
            MvpOp::LocalGet(2),
            MvpOp::I32Const(3),
            MvpOp::I32Rotl,
            MvpOp::LocalSet(3),
            MvpOp::LocalGet(1),
            MvpOp::I32Const(-1),
            MvpOp::I32Xor,
            MvpOp::LocalSet(2),
            // Dominating memory access at offset 16 then offset 8 (for offset splitting)
            MvpOp::I32Const(0),
            MvpOp::LocalSet(4),
            MvpOp::LocalGet(4),
            MvpOp::I32Load(MemArg {
                align: 2,
                offset: 16,
            }),
            MvpOp::LocalGet(4),
            MvpOp::I32Load(MemArg {
                align: 2,
                offset: 8,
            }),
            MvpOp::I32Add,
            MvpOp::LocalTee(5),
            // Call internal 3-param helper
            MvpOp::LocalGet(2),
            MvpOp::LocalGet(3),
            MvpOp::Call(1),
            // if/else branch
            MvpOp::LocalGet(0),
            MvpOp::LocalGet(1),
            MvpOp::I32LtS,
            MvpOp::If(BlockType::Result(ValType::I32)),
            MvpOp::LocalGet(5),
            MvpOp::I32Const(1),
            MvpOp::I32Shl,
            MvpOp::Else,
            MvpOp::LocalGet(5),
            MvpOp::I32Const(5),
            MvpOp::I32Sub,
            MvpOp::End,
            MvpOp::I32Xor,
        ],
    });

    // Func 1: internal helper(x, y, z) -> i32
    m.funcs.push(FuncBody {
        type_idx: 1,
        local_runs: vec![(2, ValType::I32)],
        ops: vec![
            MvpOp::LocalGet(0),
            MvpOp::LocalGet(1),
            MvpOp::I32Add,
            MvpOp::LocalGet(2),
            MvpOp::I32Add,
            MvpOp::LocalTee(3),
            MvpOp::LocalGet(1),
            MvpOp::LocalGet(0),
            MvpOp::LocalGet(1),
            MvpOp::LocalGet(2),
            MvpOp::I32GtU,
            MvpOp::Select,
            MvpOp::I32Xor,
            MvpOp::LocalGet(3),
            MvpOp::I32Add,
        ],
    });

    // Func 2: exported fcmp(a, b) -> i32
    m.funcs.push(FuncBody {
        type_idx: 2,
        local_runs: vec![],
        ops: vec![MvpOp::LocalGet(0), MvpOp::LocalGet(1), MvpOp::F32Lt],
    });

    m.exports.push(Export {
        name: "compute".into(),
        kind: ExportKind::Func,
        index: 0,
    });
    m.exports.push(Export {
        name: "fcmp".into(),
        kind: ExportKind::Func,
        index: 2,
    });
    m.exports.push(Export {
        name: "memory".into(),
        kind: ExportKind::Memory,
        index: 0,
    });

    encode_mvp(&m, false)
}

#[test]
fn deterministic_per_seed_and_distinct_across_seeds() {
    let orig = build_rich_test_module();
    validate_mvp(&orig).expect("orig must be valid MVP");

    for level in [Level::Safe, Level::Balanced, Level::Aggressive] {
        let cfg1 = Config {
            seed: 1001,
            level,
            strict_nan: false,
            keep_custom: false,
        };
        let cfg2 = Config {
            seed: 1001,
            level,
            strict_nan: false,
            keep_custom: false,
        };
        let cfg3 = Config {
            seed: 2002,
            level,
            strict_nan: false,
            keep_custom: false,
        };

        let (out1, m1) = diversify_bytes(&orig, &cfg1, true).unwrap();
        let (out2, _m2) = diversify_bytes(&orig, &cfg2, true).unwrap();
        let (out3, m3) = diversify_bytes(&orig, &cfg3, true).unwrap();

        assert_eq!(out1, out2, "same seed must produce byte-identical output");
        assert_ne!(
            m1.output_blake3, m3.output_blake3,
            "different seeds must diverge"
        );
        assert_ne!(
            m1.output_blake3, m1.input_blake3,
            "output must differ from input"
        );
        validate_mvp(&out1).unwrap();
        validate_mvp(&out3).unwrap();
    }
}

#[test]
fn strict_nan_preserves_non_const_float_order() {
    let mut m = ModuleIR::default();
    m.types.push(FuncType {
        params: vec![ValType::F32, ValType::F32],
        results: vec![ValType::F32],
    });
    m.funcs.push(FuncBody {
        type_idx: 0,
        local_runs: vec![],
        ops: vec![MvpOp::LocalGet(0), MvpOp::LocalGet(1), MvpOp::F32Add],
    });
    m.exports.push(Export {
        name: "f".into(),
        kind: ExportKind::Func,
        index: 0,
    });
    let orig = encode_mvp(&m, false);

    // Across 20 seeds with strict_nan=true, F32Add(LocalGet(0), LocalGet(1)) must NEVER swap
    for seed in 0..20u64 {
        let cfg = Config {
            seed,
            level: Level::Balanced,
            strict_nan: true,
            keep_custom: false,
        };
        let (out, _) = diversify_bytes(&orig, &cfg, true).unwrap();
        let ir = ocorp::ir::parse_mvp(&out).unwrap();
        let fidx = ir.exports.iter().find(|e| e.name == "f").unwrap().index as usize;
        assert_eq!(
            ir.funcs[fidx].ops,
            vec![MvpOp::LocalGet(0), MvpOp::LocalGet(1), MvpOp::F32Add]
        );
    }
}

#[test]
fn wasm32_overflow_offset_is_never_split() {
    // Load at constant pointer 0xFFFFFFF0 with offset=32 MUST trap in Wasm32 (ea = 0x1_0000_0010).
    // Splitting offset by d=16 would wrap ptr to 0 and load offset=16 (UNSOUND!).
    let mut m = ModuleIR::default();
    m.types.push(FuncType {
        params: vec![],
        results: vec![ValType::I32],
    });
    m.memories.push(MemoryDef {
        min: 1,
        max: Some(1),
    });
    m.funcs.push(FuncBody {
        type_idx: 0,
        local_runs: vec![],
        ops: vec![
            MvpOp::I32Const(0xFFFF_FFF0u32 as i32),
            MvpOp::I32Load(MemArg {
                align: 2,
                offset: 32,
            }),
        ],
    });
    m.exports.push(Export {
        name: "trap_load".into(),
        kind: ExportKind::Func,
        index: 0,
    });
    let orig = encode_mvp(&m, false);

    for seed in 0..30u64 {
        let cfg = Config {
            seed,
            level: Level::Aggressive,
            strict_nan: false,
            keep_custom: false,
        };
        let (out, _) = diversify_bytes(&orig, &cfg, true).unwrap();
        let ir = ocorp::ir::parse_mvp(&out).unwrap();
        let fidx = ir
            .exports
            .iter()
            .find(|e| e.name == "trap_load")
            .unwrap()
            .index as usize;
        // Verify effective address (u64(c) + u64(offset)) is STILL >= 2^32!
        let MvpOp::I32Const(c) = ir.funcs[fidx].ops[0] else {
            panic!("expected const");
        };
        let MvpOp::I32Load(ma) = ir.funcs[fidx].ops[1] else {
            panic!("expected load");
        };
        let ea = (c as u32) as u64 + ma.offset as u64;
        assert_eq!(
            ea,
            0xFFFF_FFF0u64 + 32u64,
            "effective address must never wrap!"
        );
    }
}
