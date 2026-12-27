//! Complete bidirectional embedding requests through the shared CUDA executor.
pub use crate::encoder_rows::Statistics;
use crate::{
    artifact::Result,
    encoder_rows::LoadedEncoder,
    execution::{ExecutionPhase, LoadOptions},
};
use orinfer_model_sdk::{
    architecture::ImageGrid,
    vision::{VisionBatchSpec, VisionSpec},
};
use rayon::prelude::*;
use std::{collections::BTreeMap, path::Path};

pub use orinfer_model_sdk::embedding::Spec;

pub struct Model(LoadedEncoder<Spec>);

impl Model {
    pub fn load(path: &Path, options: LoadOptions) -> Result<Self> {
        LoadedEncoder::load(
            path,
            options,
            |m| m.embedding.clone(),
            "Model package does not provide embeddings",
            "Embedding weight accounting overflow",
        )
        .map(Self)
    }
    pub fn spec(&self) -> &Spec {
        &self.0.spec
    }
    pub fn vision(&self) -> Option<&VisionSpec> {
        self.0.vision.as_ref()
    }
    pub fn max_context(&self) -> usize {
        self.0.context
    }
    pub fn frontend_assets(&self) -> &BTreeMap<String, String> {
        &self.0.frontend_assets
    }
    pub fn statistics(&self) -> &Statistics {
        &self.0.statistics
    }

    pub fn embed(
        &mut self,
        tokens: &[u32],
        images: &[crate::vision::ImageInput],
        feature_index: &[i32],
        dimensions: Option<usize>,
    ) -> Result<Vec<f32>> {
        if self.0.spec.rows.is_some() {
            return Ok(self
                .embed_many(&[(tokens, images, feature_index)], dimensions)?
                .remove(0));
        }
        self.validate_input(tokens, images, feature_index, dimensions)?;
        let dimension = dimensions.unwrap_or(self.0.spec.dimension);
        let mut offset = 0;
        self.upload_images(images, &mut offset)?;
        let e = &self.0.execution;
        e.upload_ids(&self.0.input, tokens)?;
        e.upload_ids(&self.0.spec.length, &[tokens.len() as u32])?;
        if self.0.spec.max_patches > 0 {
            let index: Vec<u8> = feature_index.iter().flat_map(|i| i.to_le_bytes()).collect();
            e.upload_bytes(&self.0.spec.feature_index, &index)?;
        }
        e.submit_program_rows(&self.0.spec.program, tokens.len(), ExecutionPhase::Prefill)?;
        let bytes = e.download_bytes(&self.0.spec.output, self.0.spec.dimension * 4)?;
        vector(&bytes, dimension)
    }
    fn validate_input(
        &self,
        tokens: &[u32],
        images: &[crate::vision::ImageInput],
        feature_index: &[i32],
        dimensions: Option<usize>,
    ) -> Result<usize> {
        let dimension = dimensions.unwrap_or(self.0.spec.dimension);
        if dimension == 0
            || dimension > self.0.spec.dimension
            || !self.0.tokens_valid(tokens)
            || feature_index.len() != tokens.len()
        {
            return Err("Invalid embedding length, tokens, dimensions or feature index".into());
        }
        if self.0.spec.max_patches == 0 {
            if !images.is_empty() {
                return Err("Text-only embedding model does not accept images".into());
            }
            return Ok(0);
        }
        let mut features = 0usize;
        for image in images {
            let patches = image
                .grid_height
                .checked_mul(image.grid_width)
                .ok_or("Image grid overflow")?;
            if !image.rgb.is_empty()
                || image.grid_height == 0
                || image.grid_width == 0
                || image.grid_height % self.0.spec.merge_size != 0
                || image.grid_width % self.0.spec.merge_size != 0
                || patches > self.0.spec.max_patches
                || image.pixels.len() != patches * self.0.spec.patch_size.pow(2) * 3
                || image
                    .pixels
                    .iter()
                    .any(|x| !x.is_finite() || x.abs() > 65504.0)
            {
                return Err("Invalid embedding image patches".into());
            }
            features += patches / self.0.spec.merge_size.pow(2);
        }
        if features > self.0.context {
            return Err("Image features exceed embedding context".into());
        }
        let mut next = 0usize;
        for (&token, &index) in tokens.iter().zip(feature_index) {
            if index >= 0 {
                if token != self.0.spec.image_token_id || index as usize != next || next >= features
                {
                    return Err("Invalid embedding image token ownership".into());
                }
                next += 1;
            } else if index != -1 || token == self.0.spec.image_token_id {
                return Err("Unbound embedding image token".into());
            }
        }
        if next != features {
            return Err("Unused embedding image features".into());
        }
        Ok(features)
    }
    fn upload_images(
        &self,
        images: &[crate::vision::ImageInput],
        offset: &mut usize,
    ) -> Result<()> {
        let e = &self.0.execution;
        for image in images {
            let patches = image.grid_height * image.grid_width;
            let pixels: Vec<u8> = image
                .pixels
                .iter()
                .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                .collect();
            e.upload_bytes(&self.0.spec.pixels, &pixels)?;
            e.upload_ids(
                &self.0.spec.grid,
                &[image.grid_height as u32, image.grid_width as u32],
            )?;
            e.upload_ids(&self.0.spec.vision_length, &[patches as u32])?;
            e.submit_program_rows(&self.0.spec.vision_program, patches, ExecutionPhase::Vision)?;
            let count = patches / self.0.spec.merge_size.pow(2);
            e.copy_range_async(
                &self.0.spec.vision_output,
                0,
                &self.0.spec.features,
                *offset * self.0.spec.dimension * 2,
                count * self.0.spec.dimension * 2,
            )?;
            *offset += count;
        }
        Ok(())
    }
    fn upload_qwen_images(
        &self,
        v: &VisionSpec,
        images: &[crate::vision::ImageInput],
        offset: &mut usize,
    ) -> Result<Vec<ImageGrid>> {
        let e = &self.0.execution;
        let mut grids = Vec::with_capacity(images.len());
        for image in images {
            let count = v.feature_count(image)?;
            let next_offset = offset
                .checked_add(count)
                .filter(|&n| n <= v.max_features)
                .ok_or("Embedding image features exceed vision capacity")?;
            let patches = image.grid_height * image.grid_width;
            let plan = v
                .plans
                .iter()
                .filter(|p| p.patches >= patches && p.min_patches <= patches)
                .min_by_key(|p| p.patches)
                .ok_or("No matching vision plan for embedding image patches")?;
            let raw = crate::vision::encode_pixels(image, v)?;
            e.upload_bytes(&v.pixels, &raw)?;
            e.upload_ids(
                &v.grid,
                &[image.grid_height as u32, image.grid_width as u32],
            )?;
            e.upload_ids(&v.length, &[patches as u32])?;
            e.submit_program_rows(&plan.program, patches, ExecutionPhase::Vision)?;
            e.copy_range_async(
                &v.output,
                0,
                &v.features,
                *offset * v.hidden * 2,
                count * v.hidden * 2,
            )?;
            grids.push(ImageGrid {
                grid_height: image.grid_height,
                grid_width: image.grid_width,
            });
            *offset = next_offset;
        }
        Ok(grids)
    }

    fn upload_qwen_images_batched(
        &self,
        v: &VisionSpec,
        batch: &VisionBatchSpec,
        images: &[(&crate::vision::ImageInput, usize, usize)],
    ) -> Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        let e = &self.0.execution;
        let stride = v.encoder_patch_values()? * 2;
        let align = batch.alignment;
        let mut cursor = 0usize;
        while cursor < images.len() {
            // Greedily pack consecutive images into one Vision packet up to `v.max_patches`.
            let mut entries: Vec<(&crate::vision::ImageInput, usize, usize, usize, usize)> =
                Vec::new();
            let mut total_rows = 0usize;
            while cursor < images.len() {
                let (image, feat_offset, feat_count) = images[cursor];
                let patches = image.grid_height * image.grid_width;
                let start = if entries.is_empty() {
                    0
                } else {
                    total_rows.div_ceil(align) * align
                };
                let end = start + patches;
                if !entries.is_empty() && end > v.max_patches {
                    break;
                }
                entries.push((image, feat_offset, feat_count, start, end));
                total_rows = end;
                cursor += 1;
            }
            let plan = v
                .plans
                .iter()
                .filter(|p| p.patches >= total_rows && p.min_patches <= total_rows)
                .min_by_key(|p| p.patches)
                .ok_or("No matching vision plan for batched embedding image patches")?;

            // Encode each image in parallel across CPU cores when multiple images share a packet.
            let encoded: Vec<Vec<u8>> = if entries.len() > 1 {
                entries
                    .par_iter()
                    .map(|(img, ..)| crate::vision::encode_pixels(img, v))
                    .collect::<Result<Vec<_>>>()?
            } else {
                vec![crate::vision::encode_pixels(entries[0].0, v)?]
            };

            if entries.len() == 1 {
                e.upload_bytes(&v.pixels, &encoded[0])?;
            } else {
                let mut packed_pixels = vec![0u8; total_rows * stride];
                for ((_, _, _, start, end), raw) in entries.iter().zip(encoded.iter()) {
                    packed_pixels[start * stride..end * stride].copy_from_slice(raw);
                }
                e.upload_bytes(&v.pixels, &packed_pixels)?;
            }

            let mut ranges = vec![0u32; total_rows * 2];
            let mut grids = vec![0u32; total_rows * 2];
            let (first_h, first_w) = (
                entries[0].0.grid_height as u32,
                entries[0].0.grid_width as u32,
            );
            for r in 0..total_rows {
                ranges[r * 2] = r as u32;
                ranges[r * 2 + 1] = r as u32;
                grids[r * 2] = first_h;
                grids[r * 2 + 1] = first_w;
            }
            for &(image, _, _, start, end) in &entries {
                let gh = image.grid_height as u32;
                let gw = image.grid_width as u32;
                let st = start as u32;
                let en = end as u32;
                for r in start..end {
                    ranges[r * 2] = st;
                    ranges[r * 2 + 1] = en;
                    grids[r * 2] = gh;
                    grids[r * 2 + 1] = gw;
                }
            }
            e.upload_ids(&batch.ranges, &ranges)?;
            e.upload_ids(&batch.grids, &grids)?;
            e.upload_ids(&v.grid, &[first_h, first_w])?;
            e.upload_ids(&v.length, &[total_rows as u32])?;
            e.submit_program_rows(&plan.program, total_rows, ExecutionPhase::Vision)?;
            for &(_, feat_offset, feat_count, start, _) in &entries {
                e.copy_range_async(
                    &v.output,
                    (start / 4) * v.hidden * 2,
                    &v.features,
                    feat_offset * v.hidden * 2,
                    feat_count * v.hidden * 2,
                )?;
            }
        }
        Ok(())
    }

    fn embed_many_qwen_vision(
        &mut self,
        v: &VisionSpec,
        inputs: &[(&[u32], &[crate::vision::ImageInput], &[i32])],
        dimensions: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let rows = self
            .0
            .spec
            .rows
            .clone()
            .ok_or("Qwen-vision embedding requires packed row execution")?;
        let dimension = dimensions.unwrap_or(self.0.spec.dimension);
        if dimension == 0 || dimension > self.0.spec.dimension {
            return Err("Invalid embedding dimensions".into());
        }
        for &(tokens, images, _) in inputs {
            if !self.0.tokens_valid(tokens) {
                return Err("Invalid embedding length or token IDs".into());
            }
            for image in images {
                v.feature_count(image)?;
            }
        }
        let packets = rows.packets(
            &inputs.iter().map(|t| t.0.len()).collect::<Vec<_>>(),
            self.0.context,
        )?;
        let mut output = Vec::with_capacity(inputs.len());
        for packet in packets {
            let mut tokens = vec![0u32; packet.rows];
            let mut indices = vec![u32::MAX; packet.rows];
            let mut mrope = vec![0u32; packet.rows * 3];
            let mut offset = 0usize;
            let mut batched_images: Vec<(&crate::vision::ImageInput, usize, usize)> = Vec::new();
            for (owner, &[start, end]) in packet.segments.iter().enumerate() {
                let (ids, images, _) = inputs[packet.first + owner];
                let (st, en) = (start as usize, end as usize);
                tokens[st..en].copy_from_slice(ids);
                if images.is_empty() {
                    if ids.contains(&v.image_token_id) {
                        return Err("Unbound image tokens".into());
                    }
                    for k in 0..ids.len() {
                        let p = k as u32;
                        let dst = (st + k) * 3;
                        mrope[dst] = p;
                        mrope[dst + 1] = p;
                        mrope[dst + 2] = p;
                    }
                    continue;
                }
                let feat_base = offset as i32;
                let grids = if v.batch.is_some() {
                    let mut grids = Vec::with_capacity(images.len());
                    for image in images {
                        let count = v.feature_count(image)?;
                        let next_offset = offset
                            .checked_add(count)
                            .filter(|&n| n <= v.max_features)
                            .ok_or("Embedding image features exceed vision capacity")?;
                        batched_images.push((image, offset, count));
                        grids.push(ImageGrid {
                            grid_height: image.grid_height,
                            grid_width: image.grid_width,
                        });
                        offset = next_offset;
                    }
                    grids
                } else {
                    self.upload_qwen_images(v, images, &mut offset)?
                };
                let (idx, pos) = orinfer_models::vision::layout(v, ids, &grids, self.0.context)?;
                for (k, &fi) in idx[..ids.len()].iter().enumerate() {
                    indices[st + k] = if fi >= 0 {
                        (fi + feat_base) as u32
                    } else {
                        u32::MAX
                    };
                }
                mrope[st * 3..en * 3].copy_from_slice(&pos[..ids.len() * 3]);
            }
            if let Some(batch) = &v.batch {
                self.upload_qwen_images_batched(v, batch, &batched_images)?;
            }
            let e = &self.0.execution;
            e.upload_ids(&self.0.input, &tokens)?;
            e.upload_ids(&v.feature_index, &indices)?;
            e.upload_ids(&v.mrope_positions, &mrope)?;
            crate::encoder_rows::upload(e, &rows, &packet)?;
            e.submit_program_rows(&self.0.spec.program, packet.rows, ExecutionPhase::Prefill)?;
            let bytes = e.download_bytes(
                &self.0.spec.output,
                packet.segments.len() * self.0.spec.dimension * 4,
            )?;
            for item in bytes.chunks_exact(self.0.spec.dimension * 4) {
                output.push(vector(item, dimension)?);
            }
        }
        Ok(output)
    }

    pub fn embed_many(
        &mut self,
        inputs: &[(&[u32], &[crate::vision::ImageInput], &[i32])],
        dimensions: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(v) = self.0.vision.clone() {
            return self.embed_many_qwen_vision(&v, inputs, dimensions);
        }
        let Some(rows) = self.0.spec.rows.clone() else {
            return inputs
                .iter()
                .map(|&(tokens, images, index)| self.embed(tokens, images, index, dimensions))
                .collect();
        };
        for &(tokens, images, index) in inputs {
            self.validate_input(tokens, images, index, dimensions)?;
        }
        let packets = rows.packets(
            &inputs.iter().map(|t| t.0.len()).collect::<Vec<_>>(),
            self.0.context,
        )?;
        let mut output = Vec::with_capacity(inputs.len());
        for packet in packets {
            let mut tokens = vec![0; packet.rows];
            let mut indices = vec![-1i32; packet.rows];
            let mut offset = 0;
            for (owner, &[start, end]) in packet.segments.iter().enumerate() {
                let (ids, images, index) = inputs[packet.first + owner];
                tokens[start as usize..end as usize].copy_from_slice(ids);
                for (target, &source) in indices[start as usize..end as usize].iter_mut().zip(index)
                {
                    if source >= 0 {
                        *target = source + offset as i32;
                    }
                }
                self.upload_images(images, &mut offset)?;
            }
            let e = &self.0.execution;
            e.upload_ids(&self.0.input, &tokens)?;
            if self.0.spec.max_patches > 0 {
                e.upload_bytes(
                    &self.0.spec.feature_index,
                    &indices
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
            }
            crate::encoder_rows::upload(e, &rows, &packet)?;
            e.submit_program_rows(&self.0.spec.program, packet.rows, ExecutionPhase::Prefill)?;
            let bytes = e.download_bytes(
                &self.0.spec.output,
                packet.segments.len() * self.0.spec.dimension * 4,
            )?;
            for item in bytes.chunks_exact(self.0.spec.dimension * 4) {
                output.push(vector(item, dimensions.unwrap_or(self.0.spec.dimension))?);
            }
        }
        Ok(output)
    }
}
fn vector(bytes: &[u8], dimension: usize) -> Result<Vec<f32>> {
    let mut output: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(dimension)
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let norm = output
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err("Embedding execution produced a nonfinite or zero vector".into());
    }
    for x in &mut output {
        *x = (*x as f64 / norm) as f32;
    }
    Ok(output)
}
