//! Deterministic n-gram addressing over offline-exported tokenizer metadata.
//! Hashing takes explicit committed history, so restored prefixes and rejected
//! speculative suffixes never depend on a mutable physical KV-page mirror.
use crate::artifact::Result;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HashLayer {
    pub layer: usize,
    pub rows: u64,
    pub multipliers: [i64; 4],
    pub primes: Vec<i64>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HashLayout {
    pub schema_version: u32,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub token_map: Vec<u32>,
    pub pad_token: u32,
    pub barriers: Vec<u32>,
    pub heads: usize,
    pub layers: Vec<HashLayer>,
}
#[derive(Clone, Copy, Debug)]
struct FastMod {
    divisor: u64,
    magic: u64,
    shift: u32,
}
impl FastMod {
    fn new(divisor: i64) -> Self {
        debug_assert!(divisor >= 2);
        let d = divisor as u64;
        let l = 64 - (d - 1).leading_zeros();
        let num = (1u128 << 64) * ((1u128 << l) - u128::from(d));
        let magic = (num / u128::from(d)) as u64 + 1;
        Self {
            divisor: d,
            magic,
            shift: l - 1,
        }
    }
    #[inline(always)]
    fn rem_u64(self, x: u64) -> u64 {
        let t = ((u128::from(self.magic) * u128::from(x)) >> 64) as u64;
        let q = (((x - t) >> 1) + t) >> self.shift;
        x - q * self.divisor
    }
    #[inline(always)]
    fn rem_euclid_i64(self, value: i64) -> i64 {
        if value >= 0 {
            self.rem_u64(value as u64) as i64
        } else {
            let r = self.rem_u64(value.unsigned_abs());
            if r == 0 { 0 } else { (self.divisor - r) as i64 }
        }
    }
}
pub struct Hasher {
    layout: HashLayout,
    offsets: Vec<Vec<i64>>,
    mods: Vec<Vec<FastMod>>,
}
impl Hasher {
    pub fn new(layout: HashLayout) -> Result<Self> {
        if layout.schema_version != 1
            || layout.token_map.is_empty()
            || layout.pad_token as usize >= layout.token_map.len()
            || layout.heads == 0
            || layout.heads > 64
            || layout.layers.is_empty()
            || layout.layers.len() > 64
            || [&layout.config_sha256, &layout.tokenizer_sha256]
                .into_iter()
                .any(|h| !crate::artifact::is_sha256_hex(h))
            || layout
                .barriers
                .iter()
                .any(|&id| id as usize >= layout.token_map.len())
        {
            return Err("Invalid conditional-memory hash layout or source identity".into());
        }
        let mut layer_ids = std::collections::BTreeSet::new();
        let mut offsets = Vec::new();
        let mut mods = Vec::new();
        for layer in &layout.layers {
            if !layer_ids.insert(layer.layer)
                || layer.rows == 0
                || layer.rows > i64::MAX as u64
                || layer.primes.len() != layout.heads * 3
                || layer.primes.iter().any(|&p| p < 2)
                || layer.multipliers.iter().any(|&m| m <= 0 || m % 2 == 0)
            {
                return Err("Invalid conditional-memory layer geometry".into());
            }
            let mut offset = 0i64;
            let starts = layer
                .primes
                .iter()
                .map(|&p| {
                    let start = offset;
                    offset = offset
                        .checked_add(p)
                        .ok_or("Conditional-memory bucket overflow")?;
                    Ok(start)
                })
                .collect::<Result<Vec<_>>>()?;
            if offset as u64 != layer.rows {
                return Err("Conditional-memory bucket rows differ from table".into());
            }
            offsets.push(starts);
            mods.push(layer.primes.iter().map(|&p| FastMod::new(p)).collect());
        }
        Ok(Self {
            layout,
            offsets,
            mods,
        })
    }
    pub fn layout(&self) -> &HashLayout {
        &self.layout
    }
    pub fn values_per_token(&self) -> usize {
        self.layout.layers.len() * self.layout.heads * 3
    }
    /// Flattened output is [token,layer,ngram-order,head]. Invalid media rows
    /// are zeroed and explicitly masked; the first media barrier pads older IDs.
    pub fn hash_into(
        &self,
        history: &[u32],
        tokens: &[u32],
        out: &mut Vec<i64>,
        valid: &mut Vec<bool>,
    ) -> Result<()> {
        for &token in tokens.iter().chain(history.iter().rev().take(3)) {
            if token as usize >= self.layout.token_map.len() {
                return Err("Conditional-memory token outside tokenizer".into());
            }
        }
        let width = self.values_per_token();
        let count = tokens
            .len()
            .checked_mul(width)
            .ok_or("Conditional-memory hash output overflow")?;
        out.clear();
        out.resize(count, 0);
        valid.clear();
        valid.resize(tokens.len(), false);
        let pad = i64::from(self.layout.token_map[self.layout.pad_token as usize]);
        for (row, &token) in tokens.iter().enumerate() {
            if self.layout.barriers.contains(&token) {
                continue;
            }
            valid[row] = true;
            let mut window = [pad; 4];
            for (shift, item) in window.iter_mut().enumerate() {
                let raw = if shift <= row {
                    Some(tokens[row - shift])
                } else {
                    history.len().checked_sub(shift - row).map(|i| history[i])
                };
                let Some(raw) = raw else {
                    break;
                };
                if self.layout.barriers.contains(&raw) {
                    break;
                }
                *item = i64::from(self.layout.token_map[raw as usize]);
            }
            let row_base = row * width;
            let heads = self.layout.heads;
            let layer_stride = heads * 3;
            for (l, layer) in self.layout.layers.iter().enumerate() {
                let mut rolling = window[0].wrapping_mul(layer.multipliers[0]);
                let layer_mods = &self.mods[l];
                let layer_offsets = &self.offsets[l];
                let out_layer =
                    &mut out[row_base + l * layer_stride..row_base + (l + 1) * layer_stride];
                for (shift, &token) in window.iter().enumerate().skip(1) {
                    rolling ^= token.wrapping_mul(layer.multipliers[shift]);
                    let first = (shift - 1) * heads;
                    for head in 0..heads {
                        let bucket = first + head;
                        out_layer[bucket] =
                            layer_mods[bucket].rem_euclid_i64(rolling) + layer_offsets[bucket];
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hasher() -> Hasher {
        Hasher::new(HashLayout {
            schema_version: 1,
            config_sha256: "0".repeat(64),
            tokenizer_sha256: "1".repeat(64),
            token_map: (0..16).collect(),
            pad_token: 0,
            barriers: vec![14, 15],
            heads: 1,
            layers: vec![HashLayer {
                layer: 1,
                rows: 21,
                multipliers: [1, 3, 5, 7],
                primes: vec![5, 7, 9],
            }],
        })
        .unwrap()
    }
    fn hash(h: &Hasher, history: &[u32], tokens: &[u32]) -> (Vec<i64>, Vec<bool>) {
        let (mut out, mut valid) = (vec![], vec![]);
        h.hash_into(history, tokens, &mut out, &mut valid).unwrap();
        (out, valid)
    }
    #[test]
    fn chunked_prefill_and_speculative_rollback_use_explicit_history() {
        let h = hasher();
        let input = [1, 2, 3, 4, 5, 6];
        let whole = hash(&h, &[], &input);
        let first = hash(&h, &[], &input[..2]);
        let second = hash(&h, &input[..2], &input[2..]);
        assert_eq!([first.0, second.0].concat(), whole.0);
        hash(&h, &[1, 2], &[9, 10, 11]); // unaccepted branch has no hidden mutation
        assert_eq!(hash(&h, &[1, 2], &[3, 4]).0, whole.0[6..12]);
        assert_eq!(
            hash(&h, &[99, 1, 2, 3], &[4]).0,
            hash(&h, &[1, 2, 3], &[4]).0
        );
    }
    #[test]
    fn media_barriers_and_bucket_offsets_are_exact() {
        let h = hasher();
        let (values, valid) = hash(&h, &[], &[1, 2, 14, 3]);
        assert_eq!(valid, [true, true, false, true]);
        assert_eq!(&values[0..3], &[1, 6, 13]);
        assert_eq!(&values[3..6], &[1, 6, 13]); // 2 XOR 3*1 == 1
        assert_eq!(&values[6..9], &[0, 0, 0]);
        assert_eq!(&values[9..12], &hash(&h, &[], &[3]).0);
    }
    #[test]
    fn malformed_metadata_and_token_ids_fail_before_output_changes() {
        let h = hasher();
        let mut bad = h.layout.clone();
        bad.layers[0].rows += 1;
        assert!(Hasher::new(bad).is_err());
        let mut out = vec![42];
        let mut mask = vec![true];
        assert!(h.hash_into(&[], &[99], &mut out, &mut mask).is_err());
        assert_eq!(out, [42]);
        assert_eq!(mask, [true]);
    }
    #[test]
    fn fast_mod_matches_rem_euclid_across_edge_cases() {
        let divisors = [
            2i64,
            3,
            4,
            5,
            7,
            8,
            9,
            15,
            16,
            17,
            1_000_003,
            1_299_709,
            15_485_863,
            (1i64 << 31) - 1,
            1i64 << 32,
            1i64 << 62,
            (1i64 << 62) + 1,
            i64::MAX,
        ];
        let edges = [
            0i64,
            1,
            -1,
            2,
            -2,
            i64::MIN,
            i64::MIN + 1,
            i64::MAX,
            i64::MAX - 1,
            1i64 << 62,
            -(1i64 << 62),
        ];
        for &d in &divisors {
            let fm = FastMod::new(d);
            for &x in &edges {
                assert_eq!(fm.rem_euclid_i64(x), x.rem_euclid(d), "d={d} x={x}");
            }
            for delta in -4..=4 {
                if let Some(x) = d.checked_add(delta) {
                    assert_eq!(fm.rem_euclid_i64(x), x.rem_euclid(d), "d={d} x={x}");
                }
                if let Some(x) = (-d).checked_add(delta) {
                    assert_eq!(fm.rem_euclid_i64(x), x.rem_euclid(d), "d={d} x={x}");
                }
            }
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (d as u64);
            for _ in 0..1024 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x = state as i64;
                assert_eq!(fm.rem_euclid_i64(x), x.rem_euclid(d), "d={d} x={x}");
            }
        }
    }
}
