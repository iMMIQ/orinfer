//! Independent complete-sequence multimodal decision readout through the native CUDA executor.
pub use crate::encoder_rows::Statistics;
use crate::{
    artifact::Result,
    backend::Executor,
    execution::{ExecutionPhase, LoadOptions},
};
pub use orinfer_model_sdk::decision::Spec;
use orinfer_model_sdk::{
    architecture::ImageGrid,
    vision::{ImageInput, VisionSpec},
};
use std::{collections::BTreeMap, path::Path, time::Instant};

pub struct Model {
    execution: Executor,
    spec: Spec,
    vision: Option<VisionSpec>,
    context: usize,
    vocab: usize,
    input: String,
    frontend_assets: BTreeMap<String, String>,
    statistics: Statistics,
}

impl Model {
    pub fn load(path: &Path, options: LoadOptions) -> Result<Self> {
        let started = Instant::now();
        let prepared = crate::loader::load_with_experts(path, options.verify_weights, false)?;
        let m = &prepared.plan;
        let spec = m
            .decision
            .clone()
            .ok_or("Model package does not provide decision readout")?;
        let vision = m.vision.clone();
        let preload = m.kernels.iter().map(|k| k.name.clone()).collect();
        let (execution, stats) = Executor::load(&prepared, options, &preload)?;
        let padding = stats.load_stages.weight_arena_padding_bytes;
        let resident_weight_bytes = m
            .weight_bytes
            .checked_add(padding)
            .ok_or("Decision weight accounting overflow")?;
        let statistics = Statistics {
            load_to_ready_s: started.elapsed().as_secs_f64(),
            weight_bytes: m.weight_bytes,
            weight_arena_padding_bytes: padding,
            resident_weight_bytes,
            effective_weight_bits: resident_weight_bytes as f64 * 8.0 / m.weight_parameters as f64,
            allocated_bytes: stats.buffer_bytes,
        };
        Ok(Self {
            execution,
            spec,
            vision,
            context: m.max_context,
            vocab: m.vocab,
            input: m.input.clone(),
            frontend_assets: prepared.frontend_assets,
            statistics,
        })
    }

    pub fn max_context(&self) -> usize {
        self.context
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn vision(&self) -> Option<&VisionSpec> {
        self.vision.as_ref()
    }

    pub fn frontend_assets(&self) -> &BTreeMap<String, String> {
        &self.frontend_assets
    }

    pub fn statistics(&self) -> &Statistics {
        &self.statistics
    }

    fn tokens_valid(&self, tokens: &[u32]) -> bool {
        !tokens.is_empty()
            && tokens.len() <= self.context
            && tokens.iter().all(|&t| (t as usize) < self.vocab)
    }

    /// Encode all shared request images once into the GPU `Features` buffer.
    pub fn encode_images(&mut self, images: &[ImageInput]) -> Result<Vec<ImageGrid>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let v = self
            .vision
            .as_ref()
            .ok_or("Decision model has no vision adapter")?;
        let mut total_features = 0usize;
        let mut grids = Vec::with_capacity(images.len());
        for image in images {
            let count = v.feature_count(image)?;
            total_features = total_features
                .checked_add(count)
                .filter(|&n| n <= v.max_features)
                .ok_or("Decision image features exceed vision capacity")?;
            grids.push(ImageGrid {
                grid_height: image.grid_height,
                grid_width: image.grid_width,
            });
        }
        let mut offset = 0usize;
        for image in images {
            let features = v.feature_count(image)?;
            let patches = image.grid_height * image.grid_width;
            let plan = v
                .plans
                .iter()
                .filter(|p| p.patches >= patches && p.min_patches <= patches)
                .min_by_key(|p| p.patches)
                .ok_or("No matching vision plan for image patches")?;
            let raw = crate::vision::encode_pixels(image, v)?;
            self.execution.upload_bytes(&v.pixels, &raw)?;
            self.execution.upload_ids(
                &v.grid,
                &[image.grid_height as u32, image.grid_width as u32],
            )?;
            self.execution.upload_ids(&v.length, &[patches as u32])?;
            self.execution
                .submit_program_rows(&plan.program, patches, ExecutionPhase::Vision)?;
            self.execution.copy_range_async(
                &v.output,
                0,
                &v.features,
                offset * v.hidden * 2,
                features * v.hidden * 2,
            )?;
            offset += features;
        }
        Ok(grids)
    }

    /// Score one tokenized prompt reusing already-encoded GPU image features.
    pub fn score_prepared(&mut self, tokens: &[u32], grids: &[ImageGrid]) -> Result<Vec<f32>> {
        if !self.tokens_valid(tokens) {
            return Err("Invalid decision tokens or context length".into());
        }
        let m = tokens.len();
        if let Some(v) = &self.vision {
            let (index, positions) =
                orinfer_models::vision::layout(v, tokens, grids, self.context)?;
            let index_bytes: Vec<u8> = index[..m].iter().flat_map(|i| i.to_le_bytes()).collect();
            self.execution
                .upload_bytes(&v.feature_index, &index_bytes)?;
            self.execution
                .upload_ids(&v.mrope_positions, &positions[..m * 3])?;
        } else if !grids.is_empty() {
            return Err("Decision model has no vision adapter".into());
        }
        self.execution.upload_ids(&self.input, tokens)?;
        self.execution.upload_ids(&self.spec.length, &[m as u32])?;
        self.execution
            .submit_program_rows(&self.spec.program, m, ExecutionPhase::Prefill)?;
        let bytes = self
            .execution
            .download_bytes(&self.spec.output, self.spec.classes * 4)?;
        logits_from_bytes(&bytes, self.spec.classes)
    }

    /// Encode shared images once, then score every question prompt in request order.
    pub fn score_request(
        &mut self,
        images: &[ImageInput],
        questions: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        let grids = self.encode_images(images)?;
        let mut results = Vec::with_capacity(questions.len());
        for tokens in questions {
            results.push(self.score_prepared(tokens, &grids)?);
        }
        Ok(results)
    }
}

fn logits_from_bytes(bytes: &[u8], classes: usize) -> Result<Vec<f32>> {
    if bytes.len() != classes * 4 {
        return Err("Unexpected decision readout byte length".into());
    }
    let logits: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("Decision readout produced nonfinite logits".into());
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    #[test]
    fn logits_decoder_checks_length_and_finiteness() {
        let mut bytes = Vec::new();
        for v in [1.25f32, -0.5, 3.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            super::logits_from_bytes(&bytes, 3).unwrap(),
            vec![1.25, -0.5, 3.0]
        );
        assert!(super::logits_from_bytes(&bytes, 2).is_err());
        let nan = f32::NAN.to_le_bytes();
        assert!(super::logits_from_bytes(&nan, 1).is_err());
    }
}
