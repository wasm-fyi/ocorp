pub mod cfg_locals;
pub mod dag;
pub mod params;
pub mod structural;

use crate::ir::ModuleIR;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Safe,
    Balanced,
    Aggressive,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub seed: u64,
    pub level: Level,
    pub strict_nan: bool,
    pub keep_custom: bool,
}

/// Run the full deterministic `oscorp` diversification pipeline on `ModuleIR`.
pub fn diversify(m: &mut ModuleIR, cfg: &Config) {
    // 1. Interprocedural pass (balanced & aggressive)
    if cfg.level != Level::Safe {
        params::permute_internal_params(m, cfg.seed);
    }

    // 2. Intraprocedural CFG passes
    cfg_locals::invert_if_else(m, cfg.seed, cfg.level == Level::Safe);
    if cfg.level != Level::Safe {
        cfg_locals::pad_br_tables(m, cfg.seed);
        cfg_locals::split_local_live_ranges(m, cfg.seed);
        cfg_locals::wrap_cold_blocks(m, cfg.seed, cfg.level == Level::Aggressive);
    }

    // 3. Basic-block expression & dependency-DAG passes
    dag::diversify_basic_blocks(m, cfg.seed, cfg.level, cfg.strict_nan);

    // 4. Local-frame & opcode-shape passes
    cfg_locals::rewrite_local_tees(m, cfg.seed);
    if cfg.level != Level::Safe {
        cfg_locals::pad_local_prefix(m, cfg.seed);
    }
    cfg_locals::permute_locals(m, cfg.seed);

    // 5. Module-level structural shuffles
    if cfg.level != Level::Safe {
        structural::mask_data_segments(m, cfg.seed);
        structural::insert_decoy_funcs(m, cfg.seed);
    }
    structural::shuffle_types(m, cfg.seed, cfg.level == Level::Aggressive);
    structural::permute_functions(m, cfg.seed);
    structural::permute_globals(m, cfg.seed);
    structural::shuffle_exports(m, cfg.seed);
    structural::split_and_shuffle_elems(m, cfg.seed);
    structural::split_and_shuffle_data(m, cfg.seed);
}
