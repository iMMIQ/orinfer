//! Declarative structural constraints for native Ascend execution plans.
use crate::artifact::Result;

/// Parameterizes model geometry and descriptor checks instead of scattering
/// architecture constants across plan validation, packet execution, and benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelConstraints {
    pub schema_version: u32,
    pub architecture: &'static str,
    pub compute_policy: &'static str,
    pub target: &'static str,
    pub layers: usize,
    pub ranks: usize,
    pub vocab: usize,
    pub hidden_size: usize,
    pub min_capacity: usize,
    pub max_capacity: usize,
    pub capacity_alignment: usize,
    pub min_packet_cache: usize,
    pub max_packet_cache: usize,
}

impl ModelConstraints {
    pub const fn shard_vocab(&self) -> usize {
        self.vocab / self.ranks
    }

    pub const fn embedding_row_bytes(&self) -> usize {
        self.hidden_size * 2
    }

    pub fn validate_plan_header(
        &self,
        schema_version: u32,
        layers: usize,
        ranks: usize,
        capacity: usize,
        packet_cache_capacity: usize,
    ) -> Result<()> {
        if schema_version != self.schema_version
            || layers != self.layers
            || ranks != self.ranks
            || !(self.min_capacity..=self.max_capacity).contains(&capacity)
            || !capacity.is_multiple_of(self.capacity_alignment)
            || !(self.min_packet_cache..=self.max_packet_cache).contains(&packet_cache_capacity)
        {
            return Err(format!(
                "Expected complete {}-layer TP{} A2 plan with capacity <={}",
                self.layers, self.ranks, self.max_capacity
            ));
        }
        Ok(())
    }

    pub fn validate_descriptor(
        &self,
        schema_version: u32,
        architecture: &str,
        compute_policy: &str,
        target: &str,
        vocab: usize,
        chat_format: Option<&str>,
    ) -> Result<()> {
        if schema_version != self.schema_version
            || architecture != self.architecture
            || compute_policy != self.compute_policy
            || target != self.target
            || vocab != self.vocab
            || chat_format.is_some_and(|f| f != self.architecture)
        {
            return Err("Unsupported native A2 model descriptor".into());
        }
        Ok(())
    }
}

pub const DSV41: ModelConstraints = ModelConstraints {
    schema_version: 1,
    architecture: "deepseek_v41",
    compute_policy: "w4a8",
    target: "ascend910b",
    layers: 40,
    ranks: 8,
    vocab: 129_280,
    hidden_size: 5120,
    min_capacity: 128,
    max_capacity: 524_288,
    capacity_alignment: 32,
    min_packet_cache: 4,
    max_packet_cache: 4096,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_constraints_derive_shard_vocab_and_validate_headers() {
        assert_eq!(DSV41.shard_vocab(), 16_160);
        assert_eq!(DSV41.embedding_row_bytes(), 10_240);
        assert!(DSV41.validate_plan_header(1, 40, 8, 262_144, 64).is_ok());
        assert!(DSV41.validate_plan_header(1, 39, 8, 262_144, 64).is_err());
        assert!(DSV41.validate_plan_header(1, 40, 4, 262_144, 64).is_err());
        assert!(DSV41.validate_plan_header(1, 40, 8, 262_145, 64).is_err());
        assert!(
            DSV41
                .validate_descriptor(1, "deepseek_v41", "w4a8", "ascend910b", 129_280, None)
                .is_ok()
        );
        assert!(
            DSV41
                .validate_descriptor(
                    1,
                    "deepseek_v41",
                    "w4a8",
                    "ascend910b",
                    129_280,
                    Some("qwen")
                )
                .is_err()
        );
    }
}
