use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Domain-separated deterministic PRNG derived from (master_seed, pass_tag, item_idx).
/// Changing one pass never perturbs the random stream of unrelated passes or functions.
pub fn derive_rng(master_seed: u64, pass_tag: &str, item_idx: u32) -> ChaCha8Rng {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&master_seed.to_le_bytes());
    hasher.update(pass_tag.as_bytes());
    hasher.update(&[0xff]);
    hasher.update(&item_idx.to_le_bytes());
    let hash = hasher.finalize();
    ChaCha8Rng::from_seed(*hash.as_bytes())
}
