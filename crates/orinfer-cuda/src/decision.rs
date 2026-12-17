//! Independent complete-sequence multimodal decision readout through the native CUDA executor.
pub use crate::encoder_rows::Statistics;
use crate::{
    artifact::Result,
    backend::Executor,
    execution::{ExecutionPhase, LoadOptions},
};
pub use orinfer_model_sdk::decision::{PrefixSplitSpec, Spec};
use orinfer_model_sdk::{
    architecture::ImageGrid,
    encoder_rows::Spec as RowsSpec,
    vision::{ImageInput, VisionSpec},
};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
    time::Instant,
};

const MERGE_PAD_SENTINEL: i32 = -1_000_000_000;
const MIN_PREFIX_SPLIT_TOKENS: usize = 128;
const MIN_PREFIX_SPLIT_SAVED_TOKENS: usize = 512;

/// Preprocessed image payload ready for GPU execution or feature cache hit upload.
#[derive(Clone)]
pub struct PreparedImage {
    pub grid: ImageGrid,
    pub feature_count: usize,
    pub cache_key: Option<[u8; 32]>,
    pub encoded_pixels: Option<Vec<u8>>,
    pub cached_features: Option<Arc<Vec<u8>>>,
}

/// One decision request in a cross-request GPU micro-batch.
pub struct BatchItem<'a> {
    pub images: &'a [PreparedImage],
    pub questions: &'a [&'a [u32]],
}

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

    fn run_vision_encoded(
        &mut self,
        grid: ImageGrid,
        feature_count: usize,
        raw_pixels: &[u8],
        dest_feature_offset: usize,
        download_features: bool,
    ) -> Result<Option<Vec<u8>>> {
        let v = self
            .vision
            .as_ref()
            .ok_or("Decision model has no vision adapter")?;
        let patches = grid.grid_height * grid.grid_width;
        let plan = v
            .plans
            .iter()
            .filter(|p| p.patches >= patches && p.min_patches <= patches)
            .min_by_key(|p| p.patches)
            .ok_or("No matching vision plan for image patches")?;
        let feature_bytes = feature_count * v.hidden * 2;
        self.execution.upload_bytes(&v.pixels, raw_pixels)?;
        self.execution
            .upload_ids(&v.grid, &[grid.grid_height as u32, grid.grid_width as u32])?;
        self.execution.upload_ids(&v.length, &[patches as u32])?;
        self.execution
            .submit_program_rows(&plan.program, patches, ExecutionPhase::Vision)?;
        self.execution.copy_range_async(
            &v.output,
            0,
            &v.features,
            dest_feature_offset * v.hidden * 2,
            feature_bytes,
        )?;
        if download_features {
            Ok(Some(
                self.execution.download_bytes(&v.output, feature_bytes)?,
            ))
        } else {
            Ok(None)
        }
    }

    fn load_prepared_images<F>(
        &mut self,
        images: &[PreparedImage],
        dest_offset: usize,
        on_encoded_image: &mut F,
    ) -> Result<(Vec<ImageGrid>, usize)>
    where
        F: FnMut([u8; 32], ImageGrid, usize, Vec<u8>),
    {
        if images.is_empty() {
            return Ok((Vec::new(), dest_offset));
        }
        let v = self
            .vision
            .as_ref()
            .ok_or("Decision model has no vision adapter")?
            .clone();
        let mut offset = dest_offset;
        let mut grids = Vec::with_capacity(images.len());
        for image in images {
            let next_offset = offset
                .checked_add(image.feature_count)
                .filter(|&n| n <= v.max_features)
                .ok_or("Decision image features exceed vision capacity")?;
            let feature_bytes = image.feature_count * v.hidden * 2;
            if let Some(cached) = &image.cached_features {
                if cached.len() != feature_bytes {
                    return Err("Cached decision image feature length mismatch".into());
                }
                self.execution
                    .upload_bytes_at(&v.features, offset * v.hidden * 2, cached)?;
            } else {
                let raw = image
                    .encoded_pixels
                    .as_deref()
                    .ok_or("Prepared image missing encoded pixels")?;
                let downloaded = self.run_vision_encoded(
                    image.grid,
                    image.feature_count,
                    raw,
                    offset,
                    image.cache_key.is_some(),
                )?;
                if let (Some(key), Some(bytes)) = (image.cache_key, downloaded) {
                    on_encoded_image(key, image.grid, image.feature_count, bytes);
                }
            }
            grids.push(image.grid);
            offset = next_offset;
        }
        Ok((grids, offset))
    }

    /// Encode all shared request images once into the GPU `Features` buffer.
    pub fn encode_images(&mut self, images: &[ImageInput]) -> Result<Vec<ImageGrid>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let v = self
            .vision
            .as_ref()
            .ok_or("Decision model has no vision adapter")?
            .clone();
        let mut total_features = 0usize;
        let mut grids = Vec::with_capacity(images.len());
        let mut counts = Vec::with_capacity(images.len());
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
            counts.push(count);
        }
        let mut offset = 0usize;
        for ((image, &grid), &features) in images.iter().zip(&grids).zip(&counts) {
            let raw = crate::vision::encode_pixels(image, &v)?;
            self.run_vision_encoded(grid, features, &raw, offset, false)?;
            offset += features;
        }
        Ok(grids)
    }

    /// Score one tokenized prompt reusing already-encoded GPU image features.
    pub fn score_prepared(&mut self, tokens: &[u32], grids: &[ImageGrid]) -> Result<Vec<f32>> {
        if let Some(rows_spec) = self.spec.rows.clone() {
            let mut results = self.score_packed_sequences(&rows_spec, &[(tokens, grids, 0)])?;
            return Ok(results.remove(0));
        }
        self.score_prepared_legacy(tokens, grids)
    }

    fn score_prepared_legacy(&mut self, tokens: &[u32], grids: &[ImageGrid]) -> Result<Vec<f32>> {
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

    fn score_packed_sequences(
        &mut self,
        rows_spec: &RowsSpec,
        sequences: &[(&[u32], &[ImageGrid], usize)],
    ) -> Result<Vec<Vec<f32>>> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        for &(tokens, grids, _) in sequences {
            if !self.tokens_valid(tokens) {
                return Err("Invalid decision tokens or context length".into());
            }
            if self.vision.is_none() && !grids.is_empty() {
                return Err("Decision model has no vision adapter".into());
            }
        }
        let lengths: Vec<usize> = sequences.iter().map(|(t, _, _)| t.len()).collect();
        let packets = rows_spec.packets(&lengths, self.context)?;
        let classes = self.spec.classes;
        let mut output = Vec::with_capacity(sequences.len());
        let vision = self.vision.clone();

        for packet in packets {
            let mut tokens = vec![0u32; packet.rows];
            let mut feature_index = vision.as_ref().map(|_| vec![-1i32; packet.rows]);
            let mut mrope_positions = vision.as_ref().map(|_| vec![0u32; packet.rows * 3]);

            for (owner, &[start, end]) in packet.segments.iter().enumerate() {
                let (seq_tokens, grids, feat_base) = sequences[packet.first + owner];
                let (st, en) = (start as usize, end as usize);
                tokens[st..en].copy_from_slice(seq_tokens);
                if let Some(v) = &vision {
                    let (idx, pos) =
                        orinfer_models::vision::layout(v, seq_tokens, grids, self.context)?;
                    let dst_idx = feature_index.as_mut().unwrap();
                    let dst_pos = mrope_positions.as_mut().unwrap();
                    let base = feat_base as i32;
                    for (k, &fi) in idx[..seq_tokens.len()].iter().enumerate() {
                        dst_idx[st + k] = if fi >= 0 { fi + base } else { -1 };
                    }
                    dst_pos[st * 3..en * 3].copy_from_slice(&pos[..seq_tokens.len() * 3]);
                }
            }

            if let Some(v) = &vision {
                let idx_bytes: Vec<u8> = feature_index
                    .unwrap()
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect();
                self.execution.upload_bytes(&v.feature_index, &idx_bytes)?;
                self.execution
                    .upload_ids(&v.mrope_positions, &mrope_positions.unwrap())?;
            }
            self.execution.upload_ids(&self.input, &tokens)?;
            crate::encoder_rows::upload(&self.execution, rows_spec, &packet)?;
            self.execution.submit_program_rows(
                &self.spec.program,
                packet.rows,
                ExecutionPhase::Prefill,
            )?;
            let bytes = self
                .execution
                .download_bytes(&self.spec.output, packet.segments.len() * classes * 4)?;
            for row_bytes in bytes.chunks_exact(classes * 4) {
                output.push(logits_from_bytes(row_bytes, classes)?);
            }
        }
        Ok(output)
    }

    fn prefix_split_length(
        &self,
        rows_spec: &RowsSpec,
        questions: &[&[u32]],
    ) -> Option<(usize, Vec<usize>)> {
        if questions.len() < 2 || questions.len() > rows_spec.max_sequences {
            return None;
        }
        let first = questions[0];
        let mut p_len = first.len();
        for &q in &questions[1..] {
            let shared = first
                .iter()
                .zip(q.iter())
                .take_while(|(a, b)| a == b)
                .count();
            p_len = p_len.min(shared);
        }
        // Leave at least 1 token in every suffix so every suffix segment is non-empty.
        let min_len = questions.iter().map(|q| q.len()).min()?;
        p_len = p_len.min(min_len.saturating_sub(1));
        if p_len < MIN_PREFIX_SPLIT_TOKENS
            || p_len * (questions.len() - 1) < MIN_PREFIX_SPLIT_SAVED_TOKENS
            || std::env::var_os("ORINFER_DECISION_PREFIX_SPLIT").is_some_and(|v| v == "0")
        {
            return None;
        }
        // Suffixes must not contain image tokens (vision overlay runs only on the shared prefix).
        if let Some(v) = &self.vision {
            let img_id = v.image_token_id;
            if questions.iter().any(|q| q[p_len..].contains(&img_id)) {
                return None;
            }
        }
        let suffix_lens: Vec<usize> = questions.iter().map(|q| q.len() - p_len).collect();
        let total_suffix_rows: usize = suffix_lens
            .iter()
            .map(|&l| l.div_ceil(rows_spec.alignment) * rows_spec.alignment)
            .sum();
        if total_suffix_rows > self.context {
            return None;
        }
        Some((p_len, suffix_lens))
    }

    fn score_single_prefix_split(
        &mut self,
        rows_spec: &RowsSpec,
        split: &PrefixSplitSpec,
        grids: &[ImageGrid],
        questions: &[&[u32]],
        p_len: usize,
        suffix_lens: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let vision = self.vision.clone();
        // 1. Run shared Layer 0..split_layers prefix once.
        let pref_packets = rows_spec.packets(&[p_len], self.context)?;
        if pref_packets.len() != 1 {
            return Err("Prefix length exceeds single decision packet".into());
        }
        let pref_pkt = &pref_packets[0];
        let mut pref_tokens = vec![0u32; pref_pkt.rows];
        pref_tokens[..p_len].copy_from_slice(&questions[0][..p_len]);
        if let Some(v) = &vision {
            let (idx, _) = orinfer_models::vision::layout(v, questions[0], grids, self.context)?;
            let mut pref_idx = vec![-1i32; pref_pkt.rows];
            pref_idx[..p_len].copy_from_slice(&idx[..p_len]);
            let idx_bytes: Vec<u8> = pref_idx.iter().flat_map(|i| i.to_le_bytes()).collect();
            self.execution.upload_bytes(&v.feature_index, &idx_bytes)?;
        }
        self.execution.upload_ids(&self.input, &pref_tokens)?;
        crate::encoder_rows::upload(&self.execution, rows_spec, pref_pkt)?;
        self.execution.submit_program_rows(
            &split.prefix_program,
            pref_pkt.rows,
            ExecutionPhase::Prefill,
        )?;

        // 2. Run packed Layer 0..split_layers suffixes reading the saved prefix conv/GDN states.
        let suff_packets = rows_spec.packets(suffix_lens, self.context)?;
        if suff_packets.len() != 1 {
            return Err("Packed decision suffixes exceed single packet".into());
        }
        let suff_pkt = &suff_packets[0];
        let mut suff_tokens = vec![0u32; suff_pkt.rows];
        let mut suff_starts = vec![0usize; questions.len()];
        for (q_idx, &[start, end]) in suff_pkt.segments.iter().enumerate() {
            let (st, en) = (start as usize, end as usize);
            suff_starts[q_idx] = st;
            suff_tokens[st..en].copy_from_slice(&questions[q_idx][p_len..]);
        }
        self.execution.upload_ids(&self.input, &suff_tokens)?;
        crate::encoder_rows::upload(&self.execution, rows_spec, suff_pkt)?;
        self.execution.submit_program_rows(
            &split.suffix_program,
            suff_pkt.rows,
            ExecutionPhase::Prefill,
        )?;

        // 3. Merge prefix + suffix hidden/residual streams and run Layers split_layers..end.
        let full_lens: Vec<usize> = questions.iter().map(|q| q.len()).collect();
        let tail_packets = rows_spec.packets(&full_lens, self.context)?;
        let classes = self.spec.classes;
        let mut output = Vec::with_capacity(questions.len());
        for tail_pkt in tail_packets {
            let mut merge_src = vec![MERGE_PAD_SENTINEL; tail_pkt.rows];
            let mut mrope_positions = vision.as_ref().map(|_| vec![0u32; tail_pkt.rows * 3]);
            for (owner, &[start, end]) in tail_pkt.segments.iter().enumerate() {
                let q_idx = tail_pkt.first + owner;
                let (st, en) = (start as usize, end as usize);
                for t in 0..p_len {
                    merge_src[st + t] = t as i32;
                }
                let s_base = suff_starts[q_idx];
                let s_len = en - st - p_len;
                for t in 0..s_len {
                    merge_src[st + p_len + t] = -1 - (s_base + t) as i32;
                }
                if let Some(v) = &vision {
                    let (_, pos) =
                        orinfer_models::vision::layout(v, questions[q_idx], grids, self.context)?;
                    let dst_pos = mrope_positions.as_mut().unwrap();
                    dst_pos[st * 3..en * 3].copy_from_slice(&pos[..questions[q_idx].len() * 3]);
                }
            }
            let merge_bytes: Vec<u8> = merge_src.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.execution
                .upload_bytes(&split.merge_source, &merge_bytes)?;
            if let Some(v) = &vision {
                self.execution
                    .upload_ids(&v.mrope_positions, &mrope_positions.unwrap())?;
            }
            crate::encoder_rows::upload(&self.execution, rows_spec, &tail_pkt)?;
            self.execution.submit_program_rows(
                &split.tail_program,
                tail_pkt.rows,
                ExecutionPhase::Prefill,
            )?;
            let bytes = self
                .execution
                .download_bytes(&self.spec.output, tail_pkt.segments.len() * classes * 4)?;
            for row_bytes in bytes.chunks_exact(classes * 4) {
                output.push(logits_from_bytes(row_bytes, classes)?);
            }
        }
        Ok(output)
    }

    /// Execute a cross-request micro-batch with packed multi-sequence GPU batching,
    /// optional Layer 0..2 causal prefix deduplication, and pre-encoded/cached images.
    pub fn score_batch<F>(
        &mut self,
        items: &[BatchItem<'_>],
        mut on_encoded_image: F,
    ) -> Result<Vec<Vec<Vec<f32>>>>
    where
        F: FnMut([u8; 32], ImageGrid, usize, Vec<u8>),
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        for item in items {
            if self.vision.is_none() && !item.images.is_empty() {
                return Err("Decision model has no vision adapter".into());
            }
            for &q in item.questions {
                if !self.tokens_valid(q) {
                    return Err("Invalid decision tokens or context length".into());
                }
            }
        }

        let Some(rows_spec) = self.spec.rows.clone() else {
            // Legacy v0.5.4 package fallback: serial per-question execution.
            let mut all_out = Vec::with_capacity(items.len());
            for item in items {
                let (grids, _) =
                    self.load_prepared_images(item.images, 0, &mut on_encoded_image)?;
                let mut q_out = Vec::with_capacity(item.questions.len());
                for &q in item.questions {
                    q_out.push(self.score_prepared_legacy(q, &grids)?);
                }
                all_out.push(q_out);
            }
            return Ok(all_out);
        };

        let split_spec = self.spec.prefix_split.clone();
        let mut results: Vec<Option<Vec<Vec<f32>>>> = vec![None; items.len()];
        let mut packed_indices: Vec<usize> = Vec::with_capacity(items.len());

        // Partition: items eligible for Layer 0..2 prefix split run via prefix/suffix/tail;
        // remaining items coalesce across requests into packed multi-sequence GPU packets.
        for (idx, item) in items.iter().enumerate() {
            if let Some(split) = &split_spec
                && let Some((p_len, suffix_lens)) =
                    self.prefix_split_length(&rows_spec, item.questions)
            {
                let (grids, _) =
                    self.load_prepared_images(item.images, 0, &mut on_encoded_image)?;
                let out = self.score_single_prefix_split(
                    &rows_spec,
                    split,
                    &grids,
                    item.questions,
                    p_len,
                    &suffix_lens,
                )?;
                results[idx] = Some(out);
            } else {
                packed_indices.push(idx);
            }
        }

        if !packed_indices.is_empty() {
            let max_features = self.vision.as_ref().map_or(0, |v| v.max_features);
            let mut cursor = 0usize;
            while cursor < packed_indices.len() {
                // Build a feature-capacity group of requests that can share the Features buffer.
                let mut group = Vec::new();
                let mut feat_used = 0usize;
                let mut group_grids: Vec<Vec<ImageGrid>> = Vec::new();
                let mut group_offsets: Vec<usize> = Vec::new();
                let mut dedup_cache: HashMap<[u8; 32], (ImageGrid, usize, usize)> = HashMap::new();

                while cursor < packed_indices.len() {
                    let item_idx = packed_indices[cursor];
                    let item = &items[item_idx];
                    // Requests with multiple images load contiguously; single-image requests can deduplicate by key.
                    let can_dedup_single = item.images.len() == 1
                        && item.images[0]
                            .cache_key
                            .is_some_and(|k| dedup_cache.contains_key(&k));
                    let needed: usize = if can_dedup_single {
                        0
                    } else {
                        item.images.iter().map(|im| im.feature_count).sum()
                    };
                    if !group.is_empty() && feat_used + needed > max_features {
                        break;
                    }
                    if needed > max_features {
                        return Err("Decision image features exceed vision capacity".into());
                    }
                    let (grids, base_offset) = if can_dedup_single {
                        let key = item.images[0].cache_key.unwrap();
                        let &(grid, _, off) = &dedup_cache[&key];
                        (vec![grid], off)
                    } else {
                        let base = feat_used;
                        let (grids, next_off) =
                            self.load_prepared_images(item.images, base, &mut on_encoded_image)?;
                        if item.images.len() == 1
                            && let Some(key) = item.images[0].cache_key
                        {
                            dedup_cache.insert(key, (grids[0], item.images[0].feature_count, base));
                        }
                        feat_used = next_off;
                        (grids, base)
                    };
                    group.push(item_idx);
                    group_grids.push(grids);
                    group_offsets.push(base_offset);
                    cursor += 1;
                }

                // Flatten all questions across the group and run packed multi-sequence GPU packets.
                let mut flat_seqs: Vec<(&[u32], &[ImageGrid], usize)> = Vec::new();
                for ((&item_idx, grids), &base_off) in
                    group.iter().zip(&group_grids).zip(&group_offsets)
                {
                    for &q in items[item_idx].questions {
                        flat_seqs.push((q, grids.as_slice(), base_off));
                    }
                }
                let flat_out = self.score_packed_sequences(&rows_spec, &flat_seqs)?;
                let mut iter = flat_out.into_iter();
                for &item_idx in &group {
                    let count = items[item_idx].questions.len();
                    results[item_idx] = Some(iter.by_ref().take(count).collect());
                }
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("every batch item scored"))
            .collect())
    }

    /// Encode shared images once, then score every question prompt in request order.
    pub fn score_request(
        &mut self,
        images: &[ImageInput],
        questions: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        let grids = self.encode_images(images)?;
        if let Some(rows_spec) = self.spec.rows.clone() {
            for &q in questions {
                if !self.tokens_valid(q) {
                    return Err("Invalid decision tokens or context length".into());
                }
            }
            if let Some(split) = self.spec.prefix_split.clone()
                && let Some((p_len, suffix_lens)) = self.prefix_split_length(&rows_spec, questions)
            {
                return self.score_single_prefix_split(
                    &rows_spec,
                    &split,
                    &grids,
                    questions,
                    p_len,
                    &suffix_lens,
                );
            }
            let seqs: Vec<(&[u32], &[ImageGrid], usize)> = questions
                .iter()
                .map(|&q| (q, grids.as_slice(), 0usize))
                .collect();
            return self.score_packed_sequences(&rows_spec, &seqs);
        }
        let mut results = Vec::with_capacity(questions.len());
        for tokens in questions {
            results.push(self.score_prepared_legacy(tokens, &grids)?);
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
