use oscorp::ir::{
    encode_mvp, validate_mvp, BlockType, ConstExpr, DataSegment, Export, ExportKind, FuncBody,
    FuncType, GlobalDef, MemArg, MemoryDef, ModuleIR, MvpOp, ValType,
};
use oscorp::{diversify_bytes, Config, Level};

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
        let ir = oscorp::ir::parse_mvp(&out).unwrap();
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

    let engine = wasmtime::Engine::default();
    for seed in 0..30u64 {
        let cfg = Config {
            seed,
            level: Level::Aggressive,
            strict_nan: false,
            keep_custom: false,
        };
        let (out, _) = diversify_bytes(&orig, &cfg, true).unwrap();
        let ir = oscorp::ir::parse_mvp(&out).unwrap();
        let fidx = ir
            .exports
            .iter()
            .find(|e| e.name == "trap_load")
            .unwrap()
            .index as usize;
        // Verify offset was never split past the non-wrapping limit (max_d = 15 => offset >= 17)
        let load_ma = ir.funcs[fidx]
            .ops
            .iter()
            .find_map(|op| match op {
                MvpOp::I32Load(ma) => Some(*ma),
                _ => None,
            })
            .expect("expected load");
        assert!(
            load_ma.offset >= 17,
            "offset {} would require 32-bit pointer wrap!",
            load_ma.offset
        );

        // And verify execution in Wasmtime still traps with MemoryOutOfBounds
        let module = wasmtime::Module::new(&engine, &out).unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let func = inst
            .get_typed_func::<(), i32>(&mut store, "trap_load")
            .unwrap();
        let err = func.call(&mut store, ()).unwrap_err();
        assert_eq!(
            err.downcast_ref::<wasmtime::Trap>(),
            Some(&wasmtime::Trap::MemoryOutOfBounds),
            "effective address must never wrap!"
        );
    }
}

/// Build a real Wasm 2.0 binary using SIMD (v128), sign-ext, saturating-fptoint,
/// bulk-memory (memory.fill), and multi-value returns.
fn build_wasm2_simd_bulk_module() -> Vec<u8> {
    use wasm_encoder as enc;
    let mut m = enc::Module::new();

    // Type 0: (i32, i32) -> (i32, i32)  [multi-value]
    // Type 1: (i32, i32) -> i32         [helper]
    let mut types = enc::TypeSection::new();
    types.ty().function(
        [enc::ValType::I32, enc::ValType::I32],
        [enc::ValType::I32, enc::ValType::I32],
    );
    types
        .ty()
        .function([enc::ValType::I32, enc::ValType::I32], [enc::ValType::I32]);
    m.section(&types);

    let mut funcs = enc::FunctionSection::new();
    funcs.function(0);
    funcs.function(1);
    m.section(&funcs);

    let mut mems = enc::MemorySection::new();
    mems.memory(enc::MemoryType {
        minimum: 1,
        maximum: Some(2),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    m.section(&mems);

    let mut exports = enc::ExportSection::new();
    exports.export("run_v2", enc::ExportKind::Func, 0);
    m.section(&exports);

    let mut code = enc::CodeSection::new();
    // Func 0: uses bulk-memory fill, sign-ext, v128 SIMD, calls helper, returns 2 values
    let mut f0 = enc::Function::new([(2, enc::ValType::V128), (2, enc::ValType::I32)]);
    f0.instruction(&enc::Instruction::I32Const(0));
    f0.instruction(&enc::Instruction::I32Const(0x5a));
    f0.instruction(&enc::Instruction::I32Const(64));
    f0.instruction(&enc::Instruction::MemoryFill(0));
    // v128 SIMD ops
    f0.instruction(&enc::Instruction::LocalGet(0));
    f0.instruction(&enc::Instruction::I32x4Splat);
    f0.instruction(&enc::Instruction::LocalSet(2));
    f0.instruction(&enc::Instruction::LocalGet(1));
    f0.instruction(&enc::Instruction::I32x4Splat);
    f0.instruction(&enc::Instruction::LocalSet(3));
    f0.instruction(&enc::Instruction::LocalGet(2));
    f0.instruction(&enc::Instruction::LocalGet(3));
    f0.instruction(&enc::Instruction::I32x4Add);
    f0.instruction(&enc::Instruction::I32x4ExtractLane(0));
    f0.instruction(&enc::Instruction::I32Extend8S);
    f0.instruction(&enc::Instruction::LocalTee(4));
    f0.instruction(&enc::Instruction::LocalGet(1));
    f0.instruction(&enc::Instruction::Call(1));
    f0.instruction(&enc::Instruction::LocalSet(5));
    f0.instruction(&enc::Instruction::LocalGet(4));
    f0.instruction(&enc::Instruction::LocalGet(5));
    f0.instruction(&enc::Instruction::End);
    code.function(&f0);

    // Func 1: helper using saturating f32->i32 trunc & SIMD xor
    let mut f1 = enc::Function::new([(2, enc::ValType::I32)]);
    f1.instruction(&enc::Instruction::LocalGet(0));
    f1.instruction(&enc::Instruction::F32ConvertI32S);
    f1.instruction(&enc::Instruction::I32TruncSatF32S);
    f1.instruction(&enc::Instruction::LocalGet(1));
    f1.instruction(&enc::Instruction::I32Xor);
    f1.instruction(&enc::Instruction::LocalTee(2));
    f1.instruction(&enc::Instruction::I32Const(17));
    f1.instruction(&enc::Instruction::I32Add);
    f1.instruction(&enc::Instruction::End);
    code.function(&f1);

    m.section(&code);
    m.finish()
}

/// Build a real Wasm 3.0 binary using tail-call (`return_call`), multi-memory (2 memories),
/// memory64, extended-const, and GC (`struct.new` / `struct.get`).
fn build_wasm3_tailcall_gc_mem64_module() -> Vec<u8> {
    use wasm_encoder as enc;
    let mut m = enc::Module::new();

    // Type 0: struct { field0: i32, field1: i32 } [GC]
    // Type 1: (i32, i32) -> i32                   [exported entry]
    // Type 2: (i32, i32) -> i32                   [tail-recursive helper]
    let mut types = enc::TypeSection::new();
    types.ty().struct_([
        enc::FieldType {
            element_type: enc::StorageType::Val(enc::ValType::I32),
            mutable: false,
        },
        enc::FieldType {
            element_type: enc::StorageType::Val(enc::ValType::I32),
            mutable: false,
        },
    ]);
    types
        .ty()
        .function([enc::ValType::I32, enc::ValType::I32], [enc::ValType::I32]);
    types
        .ty()
        .function([enc::ValType::I32, enc::ValType::I32], [enc::ValType::I32]);
    m.section(&types);

    let mut funcs = enc::FunctionSection::new();
    funcs.function(1);
    funcs.function(2);
    m.section(&funcs);

    // Multi-memory + memory64
    let mut mems = enc::MemorySection::new();
    mems.memory(enc::MemoryType {
        minimum: 1,
        maximum: Some(2),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    mems.memory(enc::MemoryType {
        minimum: 1,
        maximum: Some(2),
        memory64: true,
        shared: false,
        page_size_log2: None,
    });
    m.section(&mems);

    // Extended-const global: i32.const 10; i32.const 32; i32.add
    let mut globals = enc::GlobalSection::new();
    globals.global(
        enc::GlobalType {
            val_type: enc::ValType::I32,
            mutable: false,
            shared: false,
        },
        &enc::ConstExpr::extended([
            enc::Instruction::I32Const(10),
            enc::Instruction::I32Const(32),
            enc::Instruction::I32Add,
        ]),
    );
    m.section(&globals);

    let mut exports = enc::ExportSection::new();
    exports.export("run_v3", enc::ExportKind::Func, 0);
    m.section(&exports);

    let mut code = enc::CodeSection::new();
    // Func 0: allocates GC struct, reads fields, stores/loads memory64 (mem 1), tail-calls func 1
    let mut f0 = enc::Function::new([
        (
            1,
            enc::ValType::Ref(enc::RefType {
                nullable: true,
                heap_type: enc::HeapType::Concrete(0),
            }),
        ),
        (2, enc::ValType::I32),
    ]);
    f0.instruction(&enc::Instruction::LocalGet(0));
    f0.instruction(&enc::Instruction::LocalGet(1));
    f0.instruction(&enc::Instruction::StructNew(0));
    f0.instruction(&enc::Instruction::LocalTee(2));
    f0.instruction(&enc::Instruction::StructGet {
        struct_type_index: 0,
        field_index: 0,
    });
    f0.instruction(&enc::Instruction::LocalGet(2));
    f0.instruction(&enc::Instruction::StructGet {
        struct_type_index: 0,
        field_index: 1,
    });
    f0.instruction(&enc::Instruction::I32Add);
    f0.instruction(&enc::Instruction::GlobalGet(0));
    f0.instruction(&enc::Instruction::I32Add);
    f0.instruction(&enc::Instruction::LocalSet(3));
    // Store & load via memory64 (memory index 1)
    f0.instruction(&enc::Instruction::I64Const(8));
    f0.instruction(&enc::Instruction::LocalGet(3));
    f0.instruction(&enc::Instruction::I32Store(enc::MemArg {
        offset: 0,
        align: 2,
        target: enc::MemArgTarget::Memory(1),
        ordering: None,
    }));
    f0.instruction(&enc::Instruction::I64Const(8));
    f0.instruction(&enc::Instruction::I32Load(enc::MemArg {
        offset: 0,
        align: 2,
        target: enc::MemArgTarget::Memory(1),
        ordering: None,
    }));
    f0.instruction(&enc::Instruction::LocalSet(4));
    // Tail-call helper(n=10, acc=local4)
    f0.instruction(&enc::Instruction::I32Const(10));
    f0.instruction(&enc::Instruction::LocalGet(4));
    f0.instruction(&enc::Instruction::ReturnCall(1));
    f0.instruction(&enc::Instruction::End);
    code.function(&f0);

    // Func 1: tail-recursive sum(n, acc)
    let mut f1 = enc::Function::new([(1, enc::ValType::I32)]);
    f1.instruction(&enc::Instruction::LocalGet(0));
    f1.instruction(&enc::Instruction::I32Eqz);
    f1.instruction(&enc::Instruction::If(enc::BlockType::Empty));
    f1.instruction(&enc::Instruction::LocalGet(1));
    f1.instruction(&enc::Instruction::Return);
    f1.instruction(&enc::Instruction::End);
    f1.instruction(&enc::Instruction::LocalGet(0));
    f1.instruction(&enc::Instruction::I32Const(1));
    f1.instruction(&enc::Instruction::I32Sub);
    f1.instruction(&enc::Instruction::LocalGet(1));
    f1.instruction(&enc::Instruction::LocalGet(0));
    f1.instruction(&enc::Instruction::I32Add);
    f1.instruction(&enc::Instruction::ReturnCall(1));
    f1.instruction(&enc::Instruction::End);
    code.function(&f1);

    m.section(&code);
    m.finish()
}

#[test]
fn wasm2_and_wasm3_diversify_and_execute_identically_in_wasmtime() {
    let mut wt_cfg = wasmtime::Config::new();
    wt_cfg.wasm_simd(true);
    wt_cfg.wasm_bulk_memory(true);
    wt_cfg.wasm_multi_value(true);
    wt_cfg.wasm_tail_call(true);
    wt_cfg.wasm_multi_memory(true);
    wt_cfg.wasm_memory64(true);
    wt_cfg.wasm_extended_const(true);
    wt_cfg.wasm_gc(true);
    let engine = wasmtime::Engine::new(&wt_cfg).unwrap();

    // 1. Wasm 2.0 (SIMD + bulk-memory + sign-ext + sat-trunc + multi-value)
    let v2_orig = build_wasm2_simd_bulk_module();
    assert_eq!(
        oscorp::wasm3::detect_version(&v2_orig).unwrap(),
        oscorp::WasmVersion::V2
    );

    let run_v2 = |bytes: &[u8]| -> (i32, i32) {
        let m = wasmtime::Module::new(&engine, bytes).unwrap();
        let mut s = wasmtime::Store::new(&engine, ());
        let i = wasmtime::Instance::new(&mut s, &m, &[]).unwrap();
        let f = i
            .get_typed_func::<(i32, i32), (i32, i32)>(&mut s, "run_v2")
            .unwrap();
        f.call(&mut s, (19, 7)).unwrap()
    };
    let expected_v2 = run_v2(&v2_orig);

    for level in [Level::Safe, Level::Balanced, Level::Aggressive] {
        for seed in [1u64, 42, 999] {
            let cfg = Config {
                seed,
                level,
                strict_nan: false,
                keep_custom: false,
            };
            let (out, m) = diversify_bytes(&v2_orig, &cfg, true).unwrap();
            oscorp::wasm3::validate_version(&out, oscorp::WasmVersion::V2).unwrap();
            assert_ne!(m.output_blake3, m.input_blake3);
            assert_eq!(run_v2(&out), expected_v2);
        }
    }

    // 2. Wasm 3.0 (GC structs + tail-call + multi-memory + memory64 + extended-const)
    let v3_orig = build_wasm3_tailcall_gc_mem64_module();
    assert_eq!(
        oscorp::wasm3::detect_version(&v3_orig).unwrap(),
        oscorp::WasmVersion::V3
    );

    let run_v3 = |bytes: &[u8]| -> i32 {
        let m = wasmtime::Module::new(&engine, bytes).unwrap();
        let mut s = wasmtime::Store::new(&engine, ());
        let i = wasmtime::Instance::new(&mut s, &m, &[]).unwrap();
        let f = i
            .get_typed_func::<(i32, i32), i32>(&mut s, "run_v3")
            .unwrap();
        f.call(&mut s, (13, 29)).unwrap()
    };
    let expected_v3 = run_v3(&v3_orig);
    assert_eq!(expected_v3, 13 + 29 + 42 + 55); // 139

    for level in [Level::Safe, Level::Balanced, Level::Aggressive] {
        for seed in [1u64, 42, 999] {
            let cfg = Config {
                seed,
                level,
                strict_nan: false,
                keep_custom: false,
            };
            let (out, m) = diversify_bytes(&v3_orig, &cfg, true).unwrap();
            oscorp::wasm3::validate_version(&out, oscorp::WasmVersion::V3).unwrap();
            assert_ne!(m.output_blake3, m.input_blake3);
            assert_eq!(run_v3(&out), expected_v3);
        }
    }

    // 3. Enforce explicit --wasm-version ceiling
    let cfg = Config {
        seed: 1,
        level: Level::Balanced,
        strict_nan: false,
        keep_custom: false,
    };
    assert!(
        oscorp::diversify_bytes_with_version(&v3_orig, &cfg, oscorp::WasmVersion::V1, true)
            .is_err()
    );
    assert!(
        oscorp::diversify_bytes_with_version(&v3_orig, &cfg, oscorp::WasmVersion::V2, true)
            .is_err()
    );
    assert!(
        oscorp::diversify_bytes_with_version(&v2_orig, &cfg, oscorp::WasmVersion::V1, true)
            .is_err()
    );
    assert!(
        oscorp::diversify_bytes_with_version(&v2_orig, &cfg, oscorp::WasmVersion::V3, true).is_ok()
    );
}

#[test]
fn wasm3_exception_handling_try_table_diversifies_cleanly() {
    use wasm_encoder as enc;

    let mut m = enc::Module::new();
    let mut types = enc::TypeSection::new();
    // type 0: (i32) -> () for exception tag
    types.ty().function([enc::ValType::I32], []);
    // type 1: (i32) -> (i32) for exported entry
    types
        .ty()
        .function([enc::ValType::I32], [enc::ValType::I32]);
    // type 2: (i32) -> () for throwing helper
    types.ty().function([enc::ValType::I32], []);
    m.section(&types);

    let mut funcs = enc::FunctionSection::new();
    funcs.function(1);
    funcs.function(2);
    m.section(&funcs);

    let mut tags = enc::TagSection::new();
    tags.tag(enc::TagType {
        kind: enc::TagKind::Exception,
        func_type_idx: 0,
    });
    m.section(&tags);

    let mut exports = enc::ExportSection::new();
    exports.export("catch_val", enc::ExportKind::Func, 0);
    m.section(&exports);

    let mut code = enc::CodeSection::new();
    // Func 0: try_table (catch 0 0) { call 1(param0 + 10); return 0; } -> caught i32 + 1
    let mut f0 = enc::Function::new([(1, enc::ValType::I32)]);
    f0.instruction(&enc::Instruction::Block(enc::BlockType::Result(
        enc::ValType::I32,
    )));
    f0.instruction(&enc::Instruction::TryTable(
        enc::BlockType::Empty,
        std::borrow::Cow::Owned(vec![enc::Catch::One { tag: 0, label: 0 }]),
    ));
    f0.instruction(&enc::Instruction::LocalGet(0));
    f0.instruction(&enc::Instruction::I32Const(10));
    f0.instruction(&enc::Instruction::I32Add);
    f0.instruction(&enc::Instruction::Call(1));
    f0.instruction(&enc::Instruction::End);
    f0.instruction(&enc::Instruction::I32Const(0));
    f0.instruction(&enc::Instruction::End);
    f0.instruction(&enc::Instruction::LocalTee(1));
    f0.instruction(&enc::Instruction::I32Const(1));
    f0.instruction(&enc::Instruction::I32Add);
    f0.instruction(&enc::Instruction::End);
    code.function(&f0);

    // Func 1: throw tag 0 with param 0
    let mut f1 = enc::Function::new([]);
    f1.instruction(&enc::Instruction::LocalGet(0));
    f1.instruction(&enc::Instruction::Throw(0));
    f1.instruction(&enc::Instruction::End);
    code.function(&f1);
    m.section(&code);

    let orig = m.finish();
    assert_eq!(
        oscorp::wasm3::detect_version(&orig).unwrap(),
        oscorp::WasmVersion::V3
    );

    let mut wt_cfg = wasmtime::Config::new();
    wt_cfg.wasm_exceptions(true);
    let engine = wasmtime::Engine::new(&wt_cfg).unwrap();

    let run = |bytes: &[u8]| -> i32 {
        let module = wasmtime::Module::new(&engine, bytes).unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let func = inst
            .get_typed_func::<i32, i32>(&mut store, "catch_val")
            .unwrap();
        func.call(&mut store, 31).unwrap()
    };

    assert_eq!(run(&orig), 42);

    for level in [Level::Safe, Level::Balanced, Level::Aggressive] {
        for seed in [7u64, 123] {
            let cfg = Config {
                seed,
                level,
                strict_nan: false,
                keep_custom: false,
            };
            let (out, metrics) = diversify_bytes(&orig, &cfg, true).unwrap();
            oscorp::wasm3::validate_version(&out, oscorp::WasmVersion::V3).unwrap();
            assert_ne!(metrics.output_blake3, metrics.input_blake3);
            assert_eq!(run(&out), 42);
        }
    }
}

#[test]
fn cli_end_to_end_single_batch_and_error_handling() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_oscorp");
    let tmp = std::env::temp_dir().join(format!("oscorp-cli-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Single-file mode on Wasm 1.0 + Wasm 3.0 with --verify & --metrics-json
    let v1_in = tmp.join("v1.wasm");
    let v1_out = tmp.join("v1.out.wasm");
    let v1_metrics = tmp.join("v1.metrics.json");
    std::fs::write(&v1_in, build_rich_test_module()).unwrap();

    let status = Command::new(bin)
        .args([
            v1_in.to_str().unwrap(),
            "-o",
            v1_out.to_str().unwrap(),
            "--seed",
            "2026",
            "--level",
            "balanced",
            "--wasm-version",
            "auto",
            "--verify",
            "--metrics-json",
            v1_metrics.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let out_bytes = std::fs::read(&v1_out).unwrap();
    oscorp::wasm3::validate_version(&out_bytes, oscorp::WasmVersion::V1).unwrap();
    let m_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&v1_metrics).unwrap()).unwrap();
    assert!(m_json["output_blake3"].is_string());

    // 2. Wasm 3.0 rejected cleanly under --wasm-version 1, accepted under --wasm-version auto
    let v3_in = tmp.join("v3.wasm");
    let v3_out = tmp.join("v3.out.wasm");
    std::fs::write(&v3_in, build_wasm3_tailcall_gc_mem64_module()).unwrap();

    let fail_status = Command::new(bin)
        .args([
            v3_in.to_str().unwrap(),
            "-o",
            v3_out.to_str().unwrap(),
            "--wasm-version",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!fail_status.status.success());

    let ok_status = Command::new(bin)
        .args([
            v3_in.to_str().unwrap(),
            "-o",
            v3_out.to_str().unwrap(),
            "--seed",
            "99",
            "--level",
            "aggressive",
            "--wasm-version",
            "auto",
            "--verify",
        ])
        .status()
        .unwrap();
    assert!(ok_status.success());
    oscorp::wasm3::validate_version(&std::fs::read(&v3_out).unwrap(), oscorp::WasmVersion::V3)
        .unwrap();

    // 3. Invalid wasm bytes rejected cleanly with non-zero exit code
    let bad_in = tmp.join("bad.wasm");
    let bad_out = tmp.join("bad.out.wasm");
    std::fs::write(&bad_in, b"not a wasm module").unwrap();
    let bad_res = Command::new(bin)
        .args([bad_in.to_str().unwrap(), "-o", bad_out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_res.status.success());

    // 4. Batch manifest mode
    let batch_src = tmp.join("src_corpus");
    let batch_out = tmp.join("out_corpus");
    std::fs::create_dir_all(batch_src.join("classic")).unwrap();
    std::fs::write(batch_src.join("classic/alu.wasm"), build_rich_test_module()).unwrap();
    let manifest = serde_json::json!({
        "workloads": [{
            "id": "classic/alu",
            "wasm": "classic/alu.wasm",
            "export": "f",
            "args": [1, 2],
            "expected": [0]
        }]
    });
    let manifest_path = batch_src.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let batch_status = Command::new(bin)
        .args([
            "--batch-manifest",
            manifest_path.to_str().unwrap(),
            "--out-dir",
            batch_out.to_str().unwrap(),
            "--seed",
            "42",
            "--level",
            "balanced",
            "--verify",
        ])
        .status()
        .unwrap();
    assert!(batch_status.success());
    assert!(batch_out.join("manifest.json").exists());
    assert!(batch_out.join("classic/alu.wasm").exists());

    let _ = std::fs::remove_dir_all(&tmp);
}
