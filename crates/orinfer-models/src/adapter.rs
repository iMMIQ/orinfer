//! Model semantics and execution composition, independent of precision selection.
use orinfer_model_sdk::{architecture::BatchSegment, artifact::Result, packet};

pub type PreparedUploads = Vec<(String, Vec<u8>)>;

pub trait Adapter {
    fn prepare(
        &self,
        _program: &str,
        _tokens: &[u32],
        _history: &[u32],
    ) -> Result<PreparedUploads> {
        Ok(vec![])
    }
    fn prepare_batch(&self, items: &[(&str, &[u32], &[u32])]) -> Result<Vec<PreparedUploads>> {
        items
            .iter()
            .map(|&(program, tokens, history)| self.prepare(program, tokens, history))
            .collect()
    }
    fn prefetch_inputs(&self, _tokens: &[u32], _history: &[u32]) {}
    fn warm_inputs(&self) {}
    fn batch(&self, segments: &[BatchSegment], include_plan: bool) -> Result<packet::BatchPlan>;
    fn batch_operation(
        &self,
        segments: &[BatchSegment],
        operation: packet::BatchOperation,
        include_plan: bool,
    ) -> Result<packet::BatchPlan> {
        if operation != packet::BatchOperation::Ordinary {
            return Err("Model adapter does not provide this batch operation".into());
        }
        self.batch(segments, include_plan)
    }
    fn visual(
        &self,
        _tokens: &[u32],
        _images: &[orinfer_model_sdk::architecture::ImageGrid],
        _capacity: usize,
    ) -> Result<(Vec<i32>, Vec<u32>)> {
        Err("Model package has no visual layout adapter".into())
    }
}
