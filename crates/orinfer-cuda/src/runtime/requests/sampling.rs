//! Independent-owner GPU sampling after the shared target packet.
use super::super::sampling::{inputs, padded_mask, validate_output};
use super::*;

pub(super) const SHORTLIST_TOP_K: usize = 64;
const SHORTLIST: usize = 256;
const SHORTLIST_MAGIC: u32 = 0x5348_4c54;

pub(super) struct SamplingRow<'a> {
    pub(super) source: (&'a str, usize, usize),
    pub(super) history: &'a [u32],
    pub(super) options: &'a crate::sampling::Options,
    pub(super) step: usize,
    pub(super) mask: Option<&'a [u32]>,
}

const SAMPLING_ROWS_NOOP_PREFIX: &[&str] = &["sampling_rows/initialize", "sampling_rows/history"];

fn sampling_rows_skip_prefix(rows: &[SamplingRow<'_>]) -> &'static [&'static str] {
    let no_history_or_bias = rows.iter().all(|r| {
        r.options.repetition_penalty == 1.0
            && r.options.presence_penalty == 0.0
            && r.options.frequency_penalty == 0.0
            && r.options.logit_bias.is_empty()
    });
    if no_history_or_bias {
        SAMPLING_ROWS_NOOP_PREFIX
    } else {
        &[]
    }
}

pub(super) type SamplingBatchOutput = (
    Vec<u32>,
    Vec<Option<crate::sampling::Distribution>>,
    Vec<u8>,
);

impl ModelRuntime {
    pub(super) fn gpu_sample_batch(
        &self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
    ) -> Result<BTreeMap<usize, u32>> {
        let Some(batch) = self
            .manifest
            .sampling
            .as_ref()
            .and_then(|s| s.batch.as_ref())
        else {
            return Ok(BTreeMap::new());
        };
        // One sampled owner already has a captured scalar program. Avoid
        // pointer-table/row-plan setup until there is actual work to batch.
        let sampled = selected
            .iter()
            .filter(|(index, _)| {
                let req = &requests[*index];
                !req.prefilling
                    && req.sampling.temperature > 0.
                    && req.sampling.top_logprobs.is_none()
            })
            .take(2)
            .count();
        if sampled < 2 {
            return Ok(BTreeMap::new());
        }
        let mut candidates = Vec::new();
        for &(index, _) in selected {
            let req = &mut requests[index];
            if req.prefilling
                || req.sampling.temperature == 0.
                || req.sampling.top_logprobs.is_some()
            {
                continue;
            }
            if req.owner != self.owner_id || req.released {
                return Err("Request does not own a live sampling arena".into());
            }
            let mask = if req.decoder.constrained() {
                match req.decoder.gpu_mask() {
                    Ok(mask) => mask,
                    Err(_) if req.failure().is_some() => continue,
                    Err(error) => return Err(error),
                }
            } else {
                None
            };
            if mask.as_ref().is_some_and(|mask| {
                padded_mask(mask, self.manifest.vocab)
                    .iter()
                    .all(|&v| v == 0)
            }) {
                req.decoder.fail("Grammar permits no tokens".into());
                continue;
            }
            candidates.push((index, mask));
        }
        if candidates.is_empty() {
            return Ok(BTreeMap::new());
        }
        let slots: Vec<_> = candidates.iter().map(|(i, _)| requests[*i].slot).collect();
        let rows: Vec<_> = candidates
            .iter()
            .map(|(index, mask)| {
                let req = &requests[*index];
                SamplingRow {
                    source: (&self.manifest.logits, req.slot, 0),
                    history: &req.history,
                    options: &req.sampling,
                    step: req.generated,
                    mask: mask.as_deref(),
                }
            })
            .collect();
        profile_mark("sampling_controls_begin");
        let (output, controls) = self.gpu_sampling_rows_with_controls(batch, &rows, &slots)?;
        for ((index, _), [position, status]) in candidates.iter().zip(controls) {
            let req = &requests[*index];
            if position < 0 || position as usize != req.input.len() + req.generated || status != 0 {
                return Err("Batched sampling position/status failure".into());
            }
        }
        let mut result = BTreeMap::new();
        for ((index, _), values) in candidates.into_iter().zip(output.as_chunks::<2>().0) {
            let token = match validate_output(values, self.manifest.vocab) {
                Ok(token) => token,
                Err(error) => {
                    requests[index].decoder.fail(error);
                    continue;
                }
            };
            if requests[index].decoder.constrained()
                && let Err(error) = requests[index].decoder.consume(token)
            {
                if requests[index].failure().is_some() {
                    continue;
                }
                return Err(error);
            }
            result.insert(index, token);
        }
        Ok(result)
    }
    pub(super) fn gpu_sampling_rows_with_controls(
        &self,
        batch: &orinfer_model_sdk::model::BatchedSampling,
        rows: &[SamplingRow<'_>],
        slots: &[usize],
    ) -> Result<(Vec<u32>, Vec<[i32; 2]>)> {
        if rows.is_empty() || rows.len() > batch.capacity {
            return Err("Sampling rows exceed capacity".into());
        }
        const MAX_SCRATCH_CHUNK: usize = 20;
        let chunk_size = MAX_SCRATCH_CHUNK.min(batch.capacity);
        let total_chunks = rows.len().div_ceil(chunk_size);
        let mut output = Vec::with_capacity(rows.len() * 2);
        let mut controls = Vec::new();
        for (chunk_idx, chunk_rows) in rows.chunks(chunk_size).enumerate() {
            self.execution.upload_scratch_rows(
                &batch.pointers,
                &batch.scratch,
                batch.stride,
                self.manifest.vocab * 4,
                &chunk_rows.iter().map(|r| r.source).collect::<Vec<_>>(),
            )?;
            profile_mark("sampling_table");
            for (row, input) in chunk_rows.iter().enumerate() {
                for (name, bytes) in inputs(
                    input.history,
                    input.options,
                    input.step,
                    input.mask,
                    self.manifest.vocab,
                    self.manifest.max_context,
                )? {
                    self.execution.upload_bytes_at(
                        &batch.scratch,
                        row * batch.stride + batch.offsets[name],
                        &bytes,
                    )?;
                }
            }
            profile_mark("sampling_inputs");
            self.execution.submit_program_rows_skipping(
                &batch.program,
                chunk_rows.len(),
                sampling_rows_skip_prefix(chunk_rows),
                ExecutionPhase::Decode,
            )?;
            profile_mark("sampling_submit");
            if chunk_idx + 1 == total_chunks {
                let (chunk_out, ctrls) = self.read_sampling_output_and_controls(
                    &batch.output,
                    chunk_rows.len(),
                    slots,
                    [&self.manifest.position, &self.manifest.status],
                )?;
                output.extend(chunk_out);
                controls = ctrls;
            } else {
                output.extend(self.read_sampling_output(&batch.output, Some(chunk_rows.len()))?);
            }
            profile_mark("sampling_readback");
            let mut stats = self.execution.batch_statistics();
            stats.sampling_packets += 1;
            stats.sampling_rows += chunk_rows.len();
            self.execution.set_batch_statistics(stats);
        }
        Ok((output, controls))
    }

    /// Run GPU batched top-K/top-P shortlist extraction and return exact normalized
    /// sparse distributions for rows that completed on the shortlist fast path.
    /// Rows that need radix fallback or encountered invalid logits return `None`
    /// so the caller cleanly falls back to host full-vocabulary validation.
    pub(super) fn gpu_sampling_shortlists(
        &self,
        batch: &orinfer_model_sdk::model::BatchedSampling,
        rows: &[SamplingRow<'_>],
    ) -> Result<Vec<Option<crate::sampling::Distribution>>> {
        let want = vec![true; rows.len()];
        let (_, shortlists, _) = self.gpu_sampling_rows_and_shortlists(batch, rows, &want, &[])?;
        Ok(shortlists)
    }

    /// Run one unified GPU batched sampling pass over mixed ordinary/lookup rows
    /// (`want_shortlist[i] == false`) and MTP shortlist rows (`want_shortlist[i] == true`),
    /// packing arbitrary per-sequence control slices into the final pinned readback
    /// synchronization.
    pub(super) fn gpu_sampling_rows_and_shortlists(
        &self,
        batch: &orinfer_model_sdk::model::BatchedSampling,
        rows: &[SamplingRow<'_>],
        want_shortlist: &[bool],
        sequence_slices: &[(usize, &str, usize)],
    ) -> Result<SamplingBatchOutput> {
        if rows.is_empty() || rows.len() > batch.capacity || want_shortlist.len() != rows.len() {
            return Err("Sampling rows exceed capacity".into());
        }
        let vocab = self.manifest.vocab;
        let shortlist_offsets = match (batch.offsets.get("Counts"), batch.offsets.get("Keys")) {
            (Some(&counts_off), Some(&keys_off)) if vocab > SHORTLIST + 1 => {
                Some((counts_off, keys_off))
            }
            _ => None,
        };
        const MAX_SCRATCH_CHUNK: usize = 20;
        let chunk_size = MAX_SCRATCH_CHUNK.min(batch.capacity);
        let total_chunks = rows.len().div_ceil(chunk_size);
        let mut samples = Vec::with_capacity(rows.len() * 2);
        let mut distributions = Vec::with_capacity(rows.len());
        let mut seq_raw = Vec::new();
        for (chunk_idx, (chunk_rows, chunk_want)) in rows
            .chunks(chunk_size)
            .zip(want_shortlist.chunks(chunk_size))
            .enumerate()
        {
            self.execution.upload_scratch_rows(
                &batch.pointers,
                &batch.scratch,
                batch.stride,
                vocab * 4,
                &chunk_rows.iter().map(|r| r.source).collect::<Vec<_>>(),
            )?;
            for (row, input) in chunk_rows.iter().enumerate() {
                for (name, bytes) in inputs(
                    input.history,
                    input.options,
                    input.step,
                    input.mask,
                    vocab,
                    self.manifest.max_context,
                )? {
                    self.execution.upload_bytes_at(
                        &batch.scratch,
                        row * batch.stride + batch.offsets[name],
                        &bytes,
                    )?;
                }
            }
            self.execution.submit_program_rows_skipping(
                &batch.program,
                chunk_rows.len(),
                sampling_rows_skip_prefix(chunk_rows),
                ExecutionPhase::Decode,
            )?;
            let max_k = chunk_rows
                .iter()
                .zip(chunk_want)
                .filter(|&(_, &want)| want)
                .map(|(r, _)| r.options.top_k)
                .max()
                .unwrap_or(SHORTLIST_TOP_K)
                .clamp(1, SHORTLIST_TOP_K);
            let out_bytes = chunk_rows.len() * 8;
            let ids_bytes = max_k * 4;
            let pref_bytes = max_k * 8;
            let shortlist_rows = if shortlist_offsets.is_some() {
                chunk_want.iter().filter(|&&w| w).count()
            } else {
                0
            };
            let mut slices = Vec::with_capacity(1 + shortlist_rows * 3);
            slices.push((batch.output.as_str(), 0usize, out_bytes));
            if let Some((counts_off, keys_off)) = shortlist_offsets {
                for (row, &want) in chunk_want.iter().enumerate() {
                    if want {
                        let base = row * batch.stride;
                        slices.push((batch.scratch.as_str(), base + counts_off + SHORTLIST * 4, 8));
                        slices.push((batch.scratch.as_str(), base + counts_off, ids_bytes));
                        slices.push((batch.scratch.as_str(), base + keys_off, pref_bytes));
                    }
                }
            }
            let seq_req = if chunk_idx + 1 == total_chunks {
                sequence_slices
            } else {
                &[]
            };
            let (packed, seq_bytes) = self
                .execution
                .read_buffer_and_sequence_regions(&slices, seq_req)?;
            if chunk_idx + 1 == total_chunks {
                seq_raw = seq_bytes;
            }
            let mut stats = self.execution.batch_statistics();
            stats.sampling_packets += 1;
            stats.sampling_rows += chunk_rows.len();
            self.execution.set_batch_statistics(stats);

            let out_raw = &packed[..out_bytes];
            let mut chunk_samples: Vec<u32> = out_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let needs_radix = chunk_samples
                .as_chunks::<2>()
                .0
                .iter()
                .zip(chunk_want)
                .any(|(pair, &want)| !want && pair[1] == 2);
            if needs_radix {
                self.execution.submit_program_rows(
                    "sampling_rows_fallback",
                    chunk_rows.len(),
                    ExecutionPhase::Decode,
                )?;
                chunk_samples = self.read_controls(&batch.output, chunk_rows.len() * 2)?;
            }
            samples.extend_from_slice(&chunk_samples);

            let mut cursor = out_bytes;
            for (row, &want) in chunk_want.iter().enumerate() {
                if !want || shortlist_offsets.is_none() {
                    distributions.push(None);
                    continue;
                }
                let status =
                    u32::from_le_bytes(out_raw[row * 8 + 4..row * 8 + 8].try_into().unwrap());
                let header = &packed[cursor..cursor + 8];
                cursor += 8;
                let raw_ids_all = &packed[cursor..cursor + ids_bytes];
                cursor += ids_bytes;
                let raw_prefix_all = &packed[cursor..cursor + pref_bytes];
                cursor += pref_bytes;
                if status != 0 {
                    distributions.push(None);
                    continue;
                }
                let count = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
                let magic = u32::from_le_bytes(header[4..8].try_into().unwrap());
                if magic != SHORTLIST_MAGIC || count == 0 || count > max_k {
                    distributions.push(None);
                    continue;
                }
                let raw_ids = &raw_ids_all[..count * 4];
                let raw_prefix = &raw_prefix_all[..count * 8];
                let mut ids = Vec::with_capacity(count);
                let mut valid = true;
                for chunk in raw_ids.as_chunks::<4>().0 {
                    let id = u32::from_le_bytes(*chunk);
                    if id as usize >= vocab {
                        valid = false;
                        break;
                    }
                    ids.push(id);
                }
                let mut prefixes = Vec::with_capacity(count);
                for chunk in raw_prefix.as_chunks::<8>().0 {
                    prefixes.push(u64::from_le_bytes(*chunk));
                }
                let total = *prefixes.last().unwrap_or(&0);
                if !valid || total == 0 {
                    distributions.push(None);
                    continue;
                }
                let total_f = total as f64;
                let mut ordered = Vec::with_capacity(count);
                let mut prev = 0u64;
                for (&id, &pref) in ids.iter().zip(&prefixes) {
                    if pref < prev {
                        valid = false;
                        break;
                    }
                    ordered.push((id, (pref - prev) as f64 / total_f));
                    prev = pref;
                }
                if !valid {
                    distributions.push(None);
                    continue;
                }
                distributions.push(Some(crate::sampling::Distribution::from_shortlist(
                    vocab, ordered,
                )));
            }
        }
        Ok((samples, distributions, seq_raw))
    }
}
