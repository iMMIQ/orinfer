//! Speculation advances one bounded verification round. Catch-up is lazy while
//! batched target decode is profitable; stale ring entries are never consumed.
use super::sampling::SamplingRow;
use super::*;
use orinfer_model_sdk::packet::BatchOperation;
pub(in crate::runtime) mod control;

pub(in crate::runtime) use crate::scheduler::Timing as Profile;

pub(super) enum Preparation {
    Finished(Vec<u32>),
    Round(PreparedRound),
}
pub(super) struct PreparedRound {
    pub(super) plan: crate::mtp::VerificationPlan,
    position: usize,
    remaining: usize,
    vocab: usize,
    host_sampling: bool,
    is_lookup: bool,
    drafts: Vec<u32>,
    proposals: Vec<crate::mtp::Proposal>,
    pub(super) verification: Vec<u32>,
}

struct CommittedRound {
    tokens: Vec<u32>,
    plan: crate::mtp::VerificationPlan,
    position: usize,
    is_lookup: bool,
}

enum DraftPreparation {
    Finished(Vec<u32>),
    Draft(Box<DraftRound>),
}
struct DraftRound {
    round: PreparedRound,
    decoder: crate::sampling::Decoder,
    history: Option<Vec<u32>>,
    done: bool,
    failed: bool,
    started: Instant,
}
pub(super) struct BatchChoice {
    pub(super) selected: Vec<(usize, usize)>,
}

pub(super) struct LookupChoice {
    pub(super) ordinary: Vec<(usize, usize)>,
    pub(super) proposals: Vec<(usize, Vec<u32>)>,
    pub(super) bumped: BTreeSet<usize>,
}

impl LookupChoice {
    pub(super) fn operation(&self) -> BatchOperation {
        verification_operation(self.ordinary.len())
    }
}

fn lookup_cost_key(
    requests: &[&mut RequestState],
    owners: impl Iterator<Item = usize>,
    total_rows: usize,
) -> (usize, usize) {
    let (count, context) = owners.fold((0, 0), |(count, context), i| {
        (count + 1, context + requests[i].history.len())
    });
    (count * 128 + total_rows, context.max(1).next_power_of_two())
}

fn supports_gpu_shortlist(req: &RequestState) -> bool {
    req.sampling.temperature > 0.0
        && req.sampling.top_k > 0
        && req.sampling.top_k <= super::sampling::SHORTLIST_TOP_K
        && req.sampling.top_logprobs.is_none()
        && !req.decoder.has_constraint()
}

fn verification_operation(ordinary: usize) -> BatchOperation {
    if ordinary == 0 {
        BatchOperation::Verification
    } else {
        BatchOperation::MixedRows {
            prefills: ordinary as u8,
        }
    }
}

pub(super) struct Feedback {
    pub(super) key: control::Key,
    pub(super) width: usize,
    pub(super) lookups: usize,
    pub(super) generated: usize,
    pub(super) warm_ready: bool,
    pub(super) indices: Vec<usize>,
}

impl ModelRuntime {
    pub(super) fn maintain_lazy_drafts(
        &mut self,
        requests: &mut [&mut RequestState],
    ) -> Result<()> {
        let Some(spec) = self.manifest.mtp.clone() else {
            return Ok(());
        };
        let Some(ring) = spec
            .hidden_ring
            .as_ref()
            .and_then(|name| self.manifest.buffers.iter().find(|b| b.name == *name))
            .map(|b| b.shape[0])
        else {
            return Ok(());
        };
        let width = spec.verification_widths().into_iter().max().unwrap_or(1);
        let margin = requests.len().saturating_mul(width).max(ring / 4).min(ring);
        let threshold = ring.saturating_sub(margin);
        let skip_sampled = requests.len() >= 2 && self.prefer_lookup_over_concurrent_mtp();
        let mut due: Vec<_> = requests
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                if r.prefilling
                    || r.is_finished()
                    || r.mtp_blocked
                    || (skip_sampled
                        && !r.decoder.has_constraint()
                        && self.lookup_warm_capacity(&spec, &r.sampling).is_some())
                {
                    return None;
                }
                let lag = r
                    .history
                    .len()
                    .saturating_sub(1)
                    .saturating_sub(r.warm.tokens);
                (lag >= threshold && lag > 0).then_some((i, lag))
            })
            .collect();
        due.sort_unstable_by_key(|&(i, lag)| (std::cmp::Reverse(lag), requests[i].slot));
        let mut ordinary_maintenance = false;
        for (i, lag) in due {
            let urgent = lag.saturating_add(width) > ring;
            if !urgent && ordinary_maintenance {
                continue;
            }
            if lag > ring {
                requests[i].mtp_blocked = true;
                continue;
            }
            let tokens = spec.warm_plan(lag)?.1;
            let began = Instant::now();
            self.with_request(requests[i], |model, req| {
                let end = req.warm.tokens + tokens;
                model.mtp_warm_state(
                    &spec,
                    &req.history[req.warm.tokens + 1..end + 1],
                    &|| false,
                    ExecutionPhase::Decode,
                    true,
                )?;
                req.warm.tokens = end;
                req.mtp.refresh_s += began.elapsed().as_secs_f64();
                Ok(())
            })?;
            self.scheduler_statistics.mtp_catchup_tokens += tokens;
            self.scheduler_statistics.mtp_catchup_s += began.elapsed().as_secs_f64();
            ordinary_maintenance = true;
        }
        Ok(())
    }
    fn speculation_key(
        requests: &[&mut RequestState],
        selected: &[(usize, usize)],
    ) -> control::Key {
        let decode: Vec<_> = selected
            .iter()
            .filter(|(i, _)| !requests[*i].prefilling)
            .collect();
        control::Key {
            batch: decode.len(),
            context: decode
                .iter()
                .map(|(i, _)| requests[*i].history.len())
                .max()
                .unwrap_or(1)
                .max(1)
                .ilog2(),
            sampling: decode.iter().any(|(i, _)| {
                !requests[*i].sampling.is_greedy() || requests[*i].sampling.top_logprobs.is_some()
            }),
            prefill: selected
                .iter()
                .filter(|(i, _)| requests[*i].prefilling)
                .map(|(_, n)| n)
                .sum(),
            shared_work: selected.iter().any(|(i, _)| requests[*i].shared_work),
        }
    }
    pub(super) fn speculation_feedback(
        &self,
        requests: &[&mut RequestState],
        work: &Work,
    ) -> Option<Feedback> {
        let selected = match work {
            Work::Batch(rows) | Work::MixedSpeculative(rows) => rows.clone(),
            Work::SpeculativeBatch(choice) => choice.selected.clone(),
            Work::Speculative(i, width) => vec![(*i, *width)],
            _ => return None,
        };
        let key = Self::speculation_key(requests, &selected);
        if key.batch == 0 {
            return None;
        }
        // Automatic packets share a depth, so the timing key identifies both
        // verification rows and serial draft waves.
        let rows: usize = selected
            .iter()
            .filter(|(i, _)| !requests[*i].prefilling)
            .map(|(_, n)| *n)
            .sum();
        if !rows.is_multiple_of(key.batch) {
            return None;
        }
        let width = rows / key.batch;
        Some(Feedback {
            key,
            width,
            // Ordinary target execution leaves lazy draft work behind. The
            // next speculative round pays that preparation once; its elapsed
            // time is not a steady observation of the selected width.
            warm_ready: width == 1
                || selected
                    .iter()
                    .filter(|(i, _)| !requests[*i].prefilling)
                    .all(|(i, _)| requests[*i].warm.tokens == requests[*i].history.len() - 1),
            lookups: requests.iter().map(|r| r.mtp.lookup_rounds).sum(),
            indices: selected
                .iter()
                .filter(|(i, _)| !requests[*i].prefilling)
                .map(|(i, _)| *i)
                .collect(),
            generated: selected
                .iter()
                .filter(|(i, _)| !requests[*i].prefilling)
                .map(|(i, _)| requests[*i].generated)
                .sum(),
        })
    }
    pub(super) fn select_auto_speculation(
        &mut self,
        requests: &[&mut RequestState],
        joint: &[(usize, usize)],
        options: &scheduler::Options,
        slack: f64,
    ) -> Option<BatchChoice> {
        let spec = self.manifest.mtp.as_ref()?;
        let key = Self::speculation_key(requests, joint);
        if key.batch == 0 {
            return None;
        }
        if self.prompt_lookup
            && key.batch >= 2
            && key.sampling
            && key.prefill == 0
            && self.prefer_lookup_over_concurrent_mtp()
        {
            return None;
        }
        let mixed = key.prefill > 0;
        let plans = if mixed {
            spec.mixed_verification_tokens.clone()
        } else if key.batch > 1 {
            spec.batch_verification_tokens.clone()
        } else {
            spec.verification_widths()
        };
        let mut plans = plans;
        plans.sort_unstable();
        plans.dedup();
        let owners: Vec<_> = joint
            .iter()
            .filter(|(i, _)| !requests[*i].prefilling)
            .map(|(i, _)| *i)
            .collect();
        let max_lag = owners
            .iter()
            .map(|&i| {
                requests[i]
                    .history
                    .len()
                    .saturating_sub(1)
                    .saturating_sub(requests[i].warm.tokens)
            })
            .max()
            .unwrap_or(0);
        let warm_ready = max_lag == 0;
        // Brief lag from a recent lookup hit or prefill tail does not invalidate
        // learned draft acceptance; only long unmeasured runs require review.
        let review_acceptance = max_lag > 16;
        let remaining_tokens = owners
            .iter()
            .map(|&i| {
                let req = &requests[i];
                (req.limit - req.generated).min(
                    self.manifest
                        .max_context
                        .saturating_sub(req.history.len().saturating_sub(1)),
                )
            })
            .min()?
            .saturating_mul(key.batch);
        if joint
            .iter()
            .any(|(i, _)| !requests[*i].prefilling && requests[*i].mtp_blocked)
        {
            return None;
        }
        let baseline = self.predict_iteration(requests, joint);
        let row_budget = if options.max_speculative_tokens == 0 {
            4096
        } else {
            options.max_speculative_tokens
        };
        let mut candidates = vec![];
        for width in plans.into_iter().filter(|&n| {
            n >= 2
                && n <= spec.default_verification_tokens
                && (!key.sampling || key.batch < 2 || n <= 3)
                && n <= remaining_tokens / key.batch
                && n * key.batch <= row_budget
        }) {
            // One depth is one physical draft/verify geometry. Redistributing
            // rows could turn width 3 into [4,4,2,2], changing both serial draft
            // waves and request progress while retaining the same timing key.
            let selected: Vec<_> = joint
                .iter()
                .map(|&(i, n)| (i, if requests[i].prefilling { n } else { width }))
                .collect();
            let mut segments: Vec<_> = selected
                .iter()
                .map(|&(i, tokens)| BatchSegment {
                    slot: requests[i].slot,
                    tokens,
                })
                .collect();
            if mixed {
                segments.sort_by_key(|s| {
                    !requests[joint
                        .iter()
                        .find(|(i, _)| requests[*i].slot == s.slot)
                        .unwrap()
                        .0]
                        .prefilling
                });
            }
            let packet = mixed || key.batch > 1 || spec.batch_verification_tokens.contains(&width);
            let operation = if mixed {
                orinfer_model_sdk::packet::BatchOperation::MixedRows {
                    prefills: (joint.len() - key.batch) as u8,
                }
            } else {
                orinfer_model_sdk::packet::BatchOperation::Verification
            };
            if packet && !self.batch_plans.supports_batch(&segments, operation) {
                continue;
            }
            let expected_tokens = control::progress(
                owners
                    .iter()
                    .map(|&i| requests[i].draft_acceptance.expected(width - 1)),
                key.batch,
                options.policy == scheduler::Policy::Latency,
            );
            if self.dynamic_speculation.tracing() {
                let yields: Vec<_> = owners
                    .iter()
                    .map(|&i| {
                        (
                            requests[i].slot,
                            requests[i].generated,
                            requests[i].draft_acceptance.expected(width - 1),
                        )
                    })
                    .collect();
                eprintln!(
                    "MTP_PROGRESS {key:?} width={width} policy={:?} expected={expected_tokens:.6} owners={yields:?}",
                    options.policy
                );
            }
            // A verification round rides the same joined weight pass as one
            // plain iteration; only the extra draft tokens add real cost. A
            // rows*context prior priced each owner as its own prefill chunk
            // and froze batched speculation out of every probe.
            let startup_s =
                if self.prompt_lookup && key.batch >= 2 && key.sampling && key.prefill == 0 {
                    if self.mtp_output_limit_ema > 0. && self.mtp_initial_warm_ema_s > 0. {
                        (self.mtp_initial_warm_ema_s / self.mtp_output_limit_ema) * expected_tokens
                    } else {
                        let per_owner_expected = expected_tokens / key.batch as f64;
                        owners
                            .iter()
                            .map(|&i| {
                                let req = &requests[i];
                                let warm_s = if req.mtp.initial_warm_s > 0. {
                                    req.mtp.initial_warm_s
                                } else {
                                    self.mtp_initial_warm_ema_s
                                };
                                let mtp_budget = req.limit.saturating_sub(1).max(1) as f64;
                                warm_s * (per_owner_expected / mtp_budget)
                            })
                            .sum()
                    }
                } else {
                    0.0
                };
            candidates.push(control::Candidate {
                width,
                expected_tokens,
                prior_seconds: baseline + self.mtp_seconds_per_draft * (width - 1) as f64,
                startup_s,
                remaining_tokens,
                warm_ready,
                review_acceptance,
            });
        }
        candidates.sort_by_key(|c| c.width);
        self.dynamic_speculation
            .set_calibration_limit(options.target_tpot_ms / 1000.);
        let decision = self.dynamic_speculation.choose(key, &candidates, slack);
        *self
            .scheduler_statistics
            .mtp_depth_histogram
            .entry(decision.map_or(0, |(w, _)| w - 1))
            .or_default() += 1;
        let (width, exploring) = decision?;
        self.scheduler_statistics.mtp_probe_iterations += usize::from(exploring);
        let selected: Vec<_> = joint
            .iter()
            .map(|&(i, n)| (i, if requests[i].prefilling { n } else { width }))
            .collect();
        for &(i, n) in &selected {
            if !requests[i].prefilling {
                *self
                    .scheduler_statistics
                    .mtp_request_depth_histogram
                    .entry(n - 1)
                    .or_default() += 1;
            }
        }
        Some(BatchChoice { selected })
    }
    pub(super) fn select_mixed_speculation(
        &mut self,
        requests: &[&mut RequestState],
        joint: &[(usize, usize)],
        options: &scheduler::Options,
        slack: f64,
    ) -> Option<Vec<(usize, usize)>> {
        // Calibrate one decision at a time. Otherwise both selectors could
        // independently pledge the same credit before the combined settlement.
        if self.prefill_alternative.is_some_and(|a| a.probing) {
            return None;
        }
        self.select_auto_speculation(requests, joint, options, slack)
            .map(|choice| choice.selected)
    }
    #[cfg(test)]
    pub(super) fn speculative_mixed_step(
        &mut self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
        output: &mut Vec<StepOutput>,
    ) -> Result<()> {
        self.speculative_mixed_step_with(requests, selected, output, &mut || {})
    }
    pub(super) fn speculative_mixed_step_with(
        &mut self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
        output: &mut Vec<StepOutput>,
        overlap: &mut dyn FnMut(),
    ) -> Result<()> {
        let (prefills, decoders): (Vec<_>, Vec<_>) = selected
            .iter()
            .copied()
            .partition(|&(i, _)| requests[i].prefilling);
        if prefills.is_empty()
            || decoders.is_empty()
            || prefills
                .iter()
                .any(|&(i, _)| requests[i].prefill_frame.is_some())
        {
            return Err("Invalid mixed speculative work".into());
        }
        self.speculative_packet_step(requests, &decoders, &prefills, output, overlap)
    }

    #[cfg(test)]
    pub(super) fn speculative_batch_step(
        &mut self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
        output: &mut Vec<StepOutput>,
    ) -> Result<()> {
        self.speculative_packet_step(requests, selected, &[], output, &mut || {})
    }

    pub(super) fn speculative_packet_step(
        &mut self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
        prefills: &[(usize, usize)],
        output: &mut Vec<StepOutput>,
        overlap: &mut dyn FnMut(),
    ) -> Result<()> {
        let mut rounds = vec![];
        let mut drafts = vec![];
        let grouped_draft = self
            .manifest
            .mtp
            .as_ref()
            .is_some_and(|s| !s.batch_draft_profiles.is_empty());
        let grouped_warm =
            grouped_draft && self.manifest.mtp.as_ref().is_some_and(|s| s.batch_warm);
        let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
        let host_cursors = grouped_draft
            && selected.iter().all(|&(i, _)| {
                let r = &requests[i];
                r.failure().is_none()
                    && !r.mtp_blocked
                    && !r.history.is_empty()
                    && r.warm.tokens < r.history.len()
            });
        let mut cursors: Vec<[i32; 2]> = if host_cursors {
            selected
                .iter()
                .map(|&(i, _)| {
                    let r = &requests[i];
                    [(r.history.len() - 1) as i32, r.warm.tokens as i32]
                })
                .collect()
        } else {
            let slots: Vec<_> = selected.iter().map(|(i, _)| requests[*i].slot).collect();
            self.execution.read_sequence_controls(
                &slots,
                [self.manifest.position.as_str(), spec.position.as_str()],
            )?
        };
        if grouped_warm {
            self.warm_lagging_batch(requests, selected, &mut cursors)?;
        }
        for (&(i, width), cursor) in selected.iter().zip(cursors) {
            if grouped_draft {
                match self.start_speculative_round(requests[i], width, Some(cursor)) {
                    Ok(DraftPreparation::Finished(tokens)) => {
                        self.scheduler_statistics.decode_tokens += tokens.len();
                        output.push(StepOutput { request: i, tokens });
                    }
                    Ok(DraftPreparation::Draft(build)) => drafts.push((i, *build)),
                    Err(_) if requests[i].failure().is_some() => output.push(StepOutput {
                        request: i,
                        tokens: vec![],
                    }),
                    Err(error) => return Err(error),
                }
                continue;
            }
            match self.with_request(requests[i], |model, req| {
                model.prepare_speculative_round(req, width)
            }) {
                Ok(Preparation::Finished(tokens)) => {
                    self.scheduler_statistics.decode_tokens += tokens.len();
                    output.push(StepOutput { request: i, tokens });
                }
                Ok(Preparation::Round(round)) => rounds.push((i, round)),
                Err(_) if requests[i].failure().is_some() => output.push(StepOutput {
                    request: i,
                    tokens: vec![],
                }),
                Err(error) => return Err(error),
            }
        }
        if grouped_draft {
            self.generate_batch_drafts(requests, &mut drafts)?;
            for (i, build) in drafts {
                if build.failed {
                    output.push(StepOutput {
                        request: i,
                        tokens: vec![],
                    });
                    continue;
                }
                rounds.push((i, Self::finish_drafts(requests[i], build)?));
            }
        }
        if rounds.len() == 1 && prefills.is_empty() && !self.deferred_verification() {
            let (i, round) = rounds.pop().unwrap();
            let result = self.with_request(requests[i], |model, req| {
                model.verify_single_round(req, &round)?;
                model.commit_verified_round(req, round)
            });
            let tokens = match result {
                Ok(tokens) => tokens,
                Err(_) if requests[i].failure().is_some() => vec![],
                Err(error) => return Err(error),
            };
            self.scheduler_statistics.decode_tokens += tokens.len();
            output.push(StepOutput { request: i, tokens });
            return Ok(());
        }
        if rounds.is_empty() {
            if !prefills.is_empty() {
                self.execute_selected(requests, prefills, output)?;
            }
            return Ok(());
        }
        let at = Instant::now();
        let shortlist_batch = self
            .manifest
            .sampling
            .as_ref()
            .and_then(|s| s.batch.as_ref())
            .cloned();
        let eligible_shortlist_rows: usize = rounds
            .iter()
            .filter(|(i, r)| r.host_sampling && supports_gpu_shortlist(requests[*i]))
            .map(|(_, r)| r.plan.tokens)
            .sum();
        let pipeline_shortlist = prefills.is_empty()
            && shortlist_batch.as_ref().is_some_and(|b| {
                eligible_shortlist_rows > 0 && eligible_shortlist_rows <= b.capacity
            });
        let segments = self.execute_target_verification_sync(
            requests,
            &rounds,
            prefills,
            !pipeline_shortlist,
            overlap,
        )?;
        let mut seconds = at.elapsed().as_secs_f64();
        if !prefills.is_empty() {
            self.scheduler_statistics.mixed_iterations += 1;
            self.scheduler_statistics.mixed_speculative_iterations += 1;
            *self
                .scheduler_statistics
                .prefill_batch_histogram
                .entry(prefills.len())
                .or_default() += 1;
            self.commit_batch(requests, prefills, output)?;
        }
        let total_rows: usize = segments.iter().map(|s| s.tokens).sum();
        let grouped_commit = self.manifest.mtp.as_ref().is_some_and(|s| s.batch_commit);
        let mut committed = vec![];
        let control_width = rounds.iter().map(|(_, r)| r.plan.tokens).max().unwrap();
        let slots: Vec<_> = rounds.iter().map(|(i, _)| requests[*i].slot).collect();
        let spec = self.manifest.mtp.as_ref().unwrap();
        let mut round_shortlists: Vec<Option<Vec<crate::sampling::Distribution>>> =
            vec![None; rounds.len()];
        let mut control_values: Option<Vec<u32>> = None;
        if let Some(batch) = shortlist_batch
            && eligible_shortlist_rows > 0
            && eligible_shortlist_rows <= batch.capacity
        {
            let verify_logits = spec.verification_logits.clone();
            let ver_tok_name = spec.verification_tokens.clone();
            let ver_stat_name = spec.verification_status.clone();
            let mut histories: Vec<Option<Vec<u32>>> = Vec::with_capacity(rounds.len());
            let mut owners: Vec<(usize, usize)> = Vec::new();
            for (idx, (i, round)) in rounds.iter().enumerate() {
                if round.host_sampling && supports_gpu_shortlist(requests[*i]) {
                    let opt = &requests[*i].sampling;
                    let hist = if opt.repetition_penalty != 1.0
                        || opt.presence_penalty != 0.0
                        || opt.frequency_penalty != 0.0
                    {
                        let mut h = requests[*i].history.clone();
                        h.extend_from_slice(&round.drafts);
                        Some(h)
                    } else {
                        None
                    };
                    owners.push((idx, histories.len()));
                    histories.push(hist);
                }
            }
            let mut rows_spec = Vec::with_capacity(eligible_shortlist_rows);
            for &(idx, h_idx) in &owners {
                let (i, round) = &rounds[idx];
                let req = &requests[*i];
                let base_len = req.history.len();
                for offset in 0..round.plan.tokens {
                    rows_spec.push(SamplingRow {
                        source: (&verify_logits, req.slot, offset),
                        history: histories[h_idx]
                            .as_deref()
                            .map_or(&[][..], |h| &h[..base_len + offset]),
                        options: &req.sampling,
                        step: req.generated + offset,
                        mask: None,
                    });
                }
            }
            let want = vec![true; rows_spec.len()];
            let mut seq_slices = Vec::with_capacity(slots.len() * 2);
            let ctrl_bytes = control_width * 4;
            for &slot in &slots {
                seq_slices.push((slot, ver_tok_name.as_str(), ctrl_bytes));
                seq_slices.push((slot, ver_stat_name.as_str(), ctrl_bytes));
            }
            if let Ok((_, mut dists, seq_raw)) =
                self.gpu_sampling_rows_and_shortlists(&batch, &rows_spec, &want, &seq_slices)
            {
                let mut drain = dists.drain(..);
                for &(idx, _) in &owners {
                    let width = rounds[idx].1.plan.tokens;
                    let chunk: Vec<_> = drain.by_ref().take(width).collect();
                    if chunk.len() == width && chunk.iter().all(Option::is_some) {
                        round_shortlists[idx] =
                            Some(chunk.into_iter().map(Option::unwrap).collect());
                    }
                }
                control_values = Some(
                    seq_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u32::from_le_bytes(*b))
                        .collect(),
                );
            }
        }
        let spec = self.manifest.mtp.as_ref().unwrap();
        let control_values = match control_values {
            Some(values) => values,
            None => self.execution.read_sequence_vectors(
                &slots,
                &[&spec.verification_tokens, &spec.verification_status],
                control_width,
            )?,
        };
        if pipeline_shortlist {
            seconds = at.elapsed().as_secs_f64();
        }
        for (((i, round), values), shortlists) in rounds
            .into_iter()
            .zip(control_values.chunks_exact(2 * control_width))
            .zip(round_shortlists)
        {
            let width = round.plan.tokens;
            requests[i].mtp.verification_s +=
                seconds * round.plan.tokens as f64 / total_rows as f64;
            if grouped_commit {
                let result = self.sample_verified_round(
                    requests[i],
                    round,
                    Some((
                        &values[..width],
                        &values[control_width..control_width + width],
                    )),
                    shortlists,
                );
                match result {
                    Ok(round) => committed.push((i, round)),
                    Err(_) if requests[i].failure().is_some() => output.push(StepOutput {
                        request: i,
                        tokens: vec![],
                    }),
                    Err(error) => return Err(error),
                }
                continue;
            }
            let result = self.with_request(requests[i], |model, req| {
                model.commit_verified_round(req, round)
            });
            let tokens = match result {
                Ok(tokens) => tokens,
                Err(_) if requests[i].failure().is_some() => vec![],
                Err(error) => return Err(error),
            };
            self.scheduler_statistics.decode_tokens += tokens.len();
            output.push(StepOutput { request: i, tokens });
        }
        if !committed.is_empty() {
            let at = Instant::now();
            let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
            let mut segments = vec![];
            for (i, round) in &committed {
                self.execution.upload_sequence_ids(
                    requests[*i].slot,
                    &spec.accepted_inputs,
                    &[round.tokens.len() as u32],
                )?;
                segments.push(BatchSegment {
                    slot: requests[*i].slot,
                    tokens: round.plan.tokens,
                });
            }
            let grouped_warm = self.manifest.mtp.as_ref().is_some_and(|s| s.batch_warm);
            if segments.len() >= 2
                || self.deferred_verification()
                || self.manifest.packet_table().is_some()
            {
                if grouped_warm {
                    self.commit_spec_packet_async(&segments)?;
                } else {
                    self.commit_spec_packet(&segments)?;
                }
            } else {
                let round = &committed[0].1;
                self.execution.activate_sequence(segments[0].slot)?;
                self.launch_rows(
                    &round.plan.restore_program,
                    round.plan.tokens,
                    ExecutionPhase::Decode,
                )?;
            }
            let restore_s = at.elapsed().as_secs_f64() / committed.len() as f64;
            if grouped_warm {
                for (i, round) in &committed {
                    requests[*i].mtp.restore_s += restore_s;
                    self.restore_verified_cursor(requests[*i], round, true)?;
                }
                self.warm_committed_batch(requests, &committed)?;
            }
            let positions: Vec<Option<usize>> = if grouped_warm {
                committed
                    .iter()
                    .map(|(_, round)| Some(round.position + round.tokens.len()))
                    .collect()
            } else {
                vec![None; committed.len()]
            };
            for ((i, round), position) in committed.into_iter().zip(positions) {
                let tokens = if grouped_warm {
                    self.finish_warmed_commit(requests[i], round, position)?
                } else {
                    requests[i].mtp.restore_s += restore_s;
                    self.with_request(requests[i], |model, req| {
                        model.finish_verified_round(req, round, true)
                    })?
                };
                self.scheduler_statistics.decode_tokens += tokens.len();
                output.push(StepOutput { request: i, tokens });
            }
        }
        Ok(())
    }
    fn execute_target_verification_sync(
        &mut self,
        requests: &mut [&mut RequestState],
        rounds: &[(usize, PreparedRound)],
        prefills: &[(usize, usize)],
        sync_after: bool,
        overlap: &mut dyn FnMut(),
    ) -> Result<Vec<BatchSegment>> {
        let mut segments = if prefills.is_empty() {
            vec![]
        } else {
            self.prepare_batch_inputs(requests, prefills)?
        };
        let mut round_slots = Vec::with_capacity(rounds.len());
        let mut round_items: Vec<(&str, &[u32], &[u32])> = Vec::with_capacity(rounds.len());
        for (i, round) in rounds {
            let req = &mut requests[*i];
            self.execution.ensure_sequence_program_at(
                req.slot,
                &round.plan.program,
                round.position,
                round.plan.tokens,
            )?;
            self.execution.upload_sequence_ids(
                req.slot,
                &self.manifest.input,
                &round.verification,
            )?;
            self.upload_sequence_segment_controls(req.slot, round.plan.tokens)?;
            segments.push(BatchSegment {
                slot: req.slot,
                tokens: round.plan.tokens,
            });
        }
        for (i, round) in rounds {
            let req = &requests[*i];
            let last = req.history.len() - 1;
            round_slots.push(req.slot);
            round_items.push((
                &round.plan.program,
                &round.verification,
                &req.history[last.saturating_sub(2)..last],
            ));
        }
        if !round_items.is_empty() {
            self.prepare_sequence_program_inputs_batch(&round_slots, &round_items)?;
        }
        let operation = verification_operation(prefills.len());
        let (plan, bindings) = self.batch_plans.cached_batch(&segments, operation)?;
        self.upload_spec_bindings(&segments, operation, bindings)?;
        let decode = prefills.iter().all(|&(i, _)| !requests[i].prefilling);
        let allow_capture = rounds.iter().all(|(i, r)| {
            requests[*i].limit - requests[*i].generated >= 2
                && (!r.is_lookup || matches!(r.plan.tokens, 3 | 4 | 8 | 13 | 24))
        });
        let seg_keys: Vec<_> = segments.iter().map(|s| (s.slot, s.tokens)).collect();
        if sync_after {
            self.execution.execute_cached_batch_operation_with(
                operation,
                seg_keys,
                &plan,
                decode,
                allow_capture,
                overlap,
            )?;
        } else {
            self.execution.execute_cached_batch_operation_async_with(
                operation,
                seg_keys,
                &plan,
                decode,
                allow_capture,
                overlap,
            )?;
        }
        Ok(segments)
    }

    pub(super) fn select_sampled_lookup(
        &self,
        requests: &mut [&mut RequestState],
        target: &[(usize, usize)],
        max_rows: usize,
        slack: f64,
    ) -> Option<LookupChoice> {
        let spec = self.manifest.mtp.as_ref()?;
        let batch = self.manifest.sampling.as_ref()?.batch.as_ref()?;
        // The commit must preserve the target hidden history for lazy draft
        // catch-up. Lookup never mutates the draft state.
        // Verify all confident copied continuations simultaneously alongside
        // any remaining ordinary decode rows (and optional leading prefill
        // segments in MixedRows) within packet and GPU-sampling capacity.
        const OWNERS: usize = 4;
        const LADDER: [usize; 4] = [24, 13, 8, 4];
        let has_prefill = target.iter().any(|&(i, _)| requests[i].prefilling);
        let base_cap = if max_rows != 0 {
            batch.capacity.min(max_rows)
        } else {
            batch.capacity
        };
        // Keep pure-decode multi-owner lookup packets within the single-pass
        // block_m<=32 decode/verify kernel domain (avoids prefill swiz fallback).
        let sampling_row_cap = if has_prefill {
            base_cap
        } else {
            base_cap.min(32)
        };
        let packet_row_cap = if has_prefill {
            self.manifest
                .prefill_batch_profiles
                .iter()
                .map(|p| p.tokens)
                .max()
                .unwrap_or(0)
        } else {
            sampling_row_cap
        };
        let verify_widths = if has_prefill {
            &spec.mixed_verification_tokens
        } else {
            &spec.batch_verification_tokens
        };
        let supported_widths: Vec<usize> = LADDER
            .into_iter()
            .filter(|w| verify_widths.contains(w))
            .collect();
        let decoder_count = target
            .iter()
            .filter(|&&(i, _)| !requests[i].prefilling)
            .count();
        let prefill_rows: usize = target
            .iter()
            .filter(|&&(i, _)| requests[i].prefilling)
            .map(|&(_, n)| n)
            .sum();
        if !self.prompt_lookup
            || !spec.batch_commit
            || !spec.commit_always
            || spec.hidden_ring.is_none()
            || self.manifest.packet_table().is_none()
            || supported_widths.is_empty()
            || decoder_count == 0
            || target.len() > OWNERS
            || decoder_count + 1 > sampling_row_cap
            || prefill_rows + decoder_count + 1 > packet_row_cap
            || target.iter().any(|&(i, _)| {
                let req = &requests[i];
                if req.prefilling {
                    req.prefill_frame.is_some()
                } else {
                    req.sampling.temperature <= 0.
                        || req.sampling.top_logprobs.is_some()
                        || req.decoder.has_constraint()
                }
            })
        {
            return None;
        }
        let max_supported_width = supported_widths[0];
        let min_supported_width = *supported_widths.last().unwrap();
        let mut ordinary = Vec::with_capacity(target.len());
        let mut proposals = Vec::with_capacity(decoder_count);
        let mut candidates = Vec::with_capacity(decoder_count);
        for &(i, rows) in target {
            if requests[i].prefilling {
                ordinary.push((i, rows));
                continue;
            }
            let req = &mut requests[i];
            let remaining = (req.limit - req.generated).min(
                self.manifest
                    .max_context
                    .saturating_sub(req.history.len() - 1),
            );
            let is_hot = req.prompt_lookup.is_hot() || req.prompt_lookup.streak() > 0;
            let ranked = (remaining >= min_supported_width)
                .then(|| {
                    req.prompt_lookup
                        .propose_confident_ranked(&req.core.history, max_supported_width - 1)
                })
                .flatten();
            if let Some((mut proposal, matched, desired_width)) = ranked {
                let want = desired_width.min(remaining);
                // Prefer widths >= 8 when remaining allows, falling back to smaller
                // supported widths only near the end of generation.
                let preferred_floor = if supported_widths.contains(&8) && want >= 8 {
                    8
                } else {
                    min_supported_width
                };
                let Some(&width) = supported_widths
                    .iter()
                    .find(|&&w| w <= want && w >= preferred_floor)
                else {
                    ordinary.push((i, rows));
                    continue;
                };
                if proposal.len() < width - 1 {
                    ordinary.push((i, rows));
                    continue;
                }
                proposal.truncate(width - 1);
                candidates.push((i, rows, proposal, matched, is_hot));
            } else {
                ordinary.push((i, rows));
            }
        }
        // Admit highest-confidence matches first; allow all matched owners up to
        // packet/sampling capacity to amortize the shared weight pass.
        candidates.sort_by_key(|a| std::cmp::Reverse((a.4, a.3)));
        let mut sampling_rows = decoder_count;
        let mut packet_rows = prefill_rows + decoder_count;
        let mut bumped = BTreeSet::new();
        for (i, rows, mut proposal, _matched, is_hot) in candidates {
            let max_extra = sampling_row_cap
                .saturating_sub(sampling_rows)
                .min(packet_row_cap.saturating_sub(packet_rows));
            let min_extra = min_supported_width - 1;
            if max_extra >= min_extra {
                if proposal.len() > max_extra
                    && let Some(&fit_w) = supported_widths.iter().find(|&&w| w - 1 <= max_extra)
                {
                    proposal.truncate(fit_w - 1);
                }
                if max_extra >= proposal.len() {
                    sampling_rows += proposal.len();
                    packet_rows += proposal.len();
                    proposals.push((i, proposal));
                    continue;
                }
            }
            if is_hot {
                bumped.insert(i);
            }
            ordinary.push((i, rows));
        }
        if proposals.is_empty() {
            return None;
        }
        if slack.is_finite() {
            let context = target
                .iter()
                .map(|&(i, _)| requests[i].history.len())
                .max()
                .unwrap();
            let base_iter = self.predict_iteration(requests, target);
            while !proposals.is_empty() {
                let upper = if has_prefill {
                    let extra = sampling_rows.saturating_sub(decoder_count);
                    // Lookup drafts ride on the same mixed-packet weight pass; each
                    // extra row adds ~2.5ms of verify/commit work, not a model draft pass.
                    base_iter + 0.0025 * extra as f64
                } else {
                    let key =
                        lookup_cost_key(requests, target.iter().map(|&(i, _)| i), sampling_rows);
                    self.sampled_lookup_costs.get(&key).map_or_else(
                        || {
                            let extra = sampling_rows.saturating_sub(decoder_count).max(1);
                            base_iter
                                + self
                                    .prefill_costs
                                    .chunk_upper(extra + 1, context + max_supported_width)
                        },
                        Profile::upper,
                    )
                };
                if upper <= slack {
                    break;
                }
                let (i, proposal) = proposals.pop().unwrap();
                sampling_rows -= proposal.len();
                bumped.insert(i);
                ordinary.push((i, 1));
            }
            if proposals.is_empty() {
                return None;
            }
        }
        // Canonicalize proposal order by descending draft width so mixed-width
        // verification/commit plans and CUDA Graphs share one shape per multiset.
        proposals.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        let choice = LookupChoice {
            ordinary,
            proposals,
            bumped,
        };
        let segments: Vec<_> = choice
            .ordinary
            .iter()
            .copied()
            .chain(
                choice
                    .proposals
                    .iter()
                    .map(|(i, tokens)| (*i, tokens.len() + 1)),
            )
            .map(|(i, tokens)| BatchSegment {
                slot: requests[i].slot,
                tokens,
            })
            .collect();
        self.batch_plans
            .supports_batch(&segments, choice.operation())
            .then_some(choice)
    }

    pub(super) fn execute_sampled_lookup(
        &mut self,
        requests: &mut [&mut RequestState],
        choice: LookupChoice,
        output: &mut Vec<StepOutput>,
        overlap: &mut dyn FnMut(),
    ) -> Result<()> {
        let started = Instant::now();
        let (prefills, all_decoders): (Vec<_>, Vec<_>) = choice
            .ordinary
            .iter()
            .copied()
            .partition(|&(i, _)| requests[i].prefilling);
        let orig_total_rows = choice.ordinary.iter().map(|&(_, n)| n).sum::<usize>()
            + choice
                .proposals
                .iter()
                .map(|(_, tokens)| tokens.len() + 1)
                .sum::<usize>();
        let cost_key = lookup_cost_key(
            requests,
            choice
                .ordinary
                .iter()
                .map(|&(i, _)| i)
                .chain(choice.proposals.iter().map(|(i, _)| *i)),
            orig_total_rows,
        );
        let spec = self
            .manifest
            .mtp
            .clone()
            .ok_or("Missing lookup verification")?;
        let batch_opt = self
            .manifest
            .sampling
            .as_ref()
            .and_then(|s| s.batch.as_ref())
            .cloned();
        let mut rounds = Vec::with_capacity(choice.proposals.len() + all_decoders.len());
        for (i, drafts) in choice.proposals {
            let req = &requests[i];
            let position = req.history.len() - 1;
            let plan = spec
                .verification_plan(drafts.len() + 1)
                .ok_or("Missing lookup verification width")?;
            let verification = std::iter::once(req.history[position])
                .chain(drafts.iter().copied())
                .collect();
            rounds.push((
                i,
                PreparedRound {
                    plan,
                    position,
                    verification,
                    drafts,
                    remaining: req.limit - req.generated,
                    vocab: self.manifest.vocab,
                    host_sampling: false,
                    is_lookup: true,
                    proposals: vec![],
                },
            ));
        }
        // Let already-warm non-lookup owners ride along on the shared lookup
        // weight pass with their zero-launch MTP draft #1 (width=2) whenever
        // sampling and packet capacity allow.
        let mut decoders = Vec::with_capacity(all_decoders.len());
        let mut mtp_drafts: Vec<(usize, DraftRound)> = Vec::new();
        let mtp_ride_plan = (prefills.is_empty()
            && spec.batch_warm
            && !spec.batch_draft_profiles.is_empty()
            && spec.default_verification_tokens >= 2
            && !self
                .dynamic_speculation
                .concurrent_sampling_prefers_ordinary()
            && batch_opt.is_some())
        .then(|| spec.verification_plan(2))
        .flatten();
        let sampling_cap = batch_opt.as_ref().map_or(0, |b| b.capacity).min(32);
        let mut current_rows = orig_total_rows;
        for (i, rows_n) in all_decoders {
            let req = &requests[i];
            if let Some(plan) = mtp_ride_plan.as_ref().filter(|_| {
                current_rows < sampling_cap
                    && !req.mtp_blocked
                    && req.failure().is_none()
                    && req.warm.tokens + 1 == req.history.len()
                    && req.limit - req.generated >= 2
                    && req.history.len() < self.manifest.max_context
                    && !req.sampling.is_greedy()
                    && req.sampling.top_logprobs.is_none()
                    && supports_gpu_shortlist(req)
            }) {
                let position = req.history.len() - 1;
                let pending = req.history[position];
                let need_history = req.sampling.repetition_penalty != 1.0
                    || req.sampling.presence_penalty != 0.0
                    || req.sampling.frequency_penalty != 0.0;
                current_rows += 1;
                mtp_drafts.push((
                    i,
                    DraftRound {
                        round: PreparedRound {
                            plan: plan.clone(),
                            position,
                            remaining: req.limit - req.generated,
                            vocab: self.manifest.vocab,
                            host_sampling: true,
                            is_lookup: false,
                            drafts: vec![],
                            proposals: vec![],
                            verification: vec![pending],
                        },
                        decoder: req.decoder.fork(),
                        history: need_history.then(|| req.history.clone()),
                        done: false,
                        failed: false,
                        started: Instant::now(),
                    },
                ));
            } else {
                decoders.push((i, rows_n));
            }
        }
        if !mtp_drafts.is_empty() {
            let mut test_segments: Vec<BatchSegment> = prefills
                .iter()
                .chain(decoders.iter())
                .map(|&(i, tokens)| BatchSegment {
                    slot: requests[i].slot,
                    tokens,
                })
                .chain(rounds.iter().map(|(i, r)| BatchSegment {
                    slot: requests[*i].slot,
                    tokens: r.plan.tokens,
                }))
                .chain(mtp_drafts.iter().map(|(i, d)| BatchSegment {
                    slot: requests[*i].slot,
                    tokens: d.round.plan.tokens,
                }))
                .collect();
            let op = verification_operation(prefills.len() + decoders.len());
            // Keep canonical descending verification segment order for support check.
            let ord_len = prefills.len() + decoders.len();
            test_segments[ord_len..].sort_by_key(|s| std::cmp::Reverse(s.tokens));
            if self.batch_plans.supports_batch(&test_segments, op) {
                self.generate_batch_drafts(requests, &mut mtp_drafts)?;
                for (i, build) in mtp_drafts {
                    if build.failed {
                        output.push(StepOutput {
                            request: i,
                            tokens: vec![],
                        });
                        continue;
                    }
                    rounds.push((i, Self::finish_drafts(requests[i], build)?));
                }
            } else {
                for (i, _) in mtp_drafts {
                    decoders.push((i, 1));
                }
            }
        }
        // Canonicalize combined verification rounds by descending width so
        // indirect CUDA Graphs share one capture per multiset.
        rounds.sort_by_key(|(_, r)| std::cmp::Reverse(r.plan.tokens));
        let effective_ordinary: Vec<_> = prefills
            .iter()
            .copied()
            .chain(decoders.iter().copied())
            .collect();
        let at = Instant::now();
        let pipeline = prefills.is_empty();
        self.execute_target_verification_sync(
            requests,
            &rounds,
            &effective_ordinary,
            !pipeline,
            overlap,
        )?;
        let packet_s = at.elapsed().as_secs_f64();
        if !prefills.is_empty() {
            self.scheduler_statistics.mixed_iterations += 1;
            self.scheduler_statistics.mixed_speculative_iterations += 1;
            *self
                .scheduler_statistics
                .prefill_batch_histogram
                .entry(prefills.len())
                .or_default() += 1;
            self.commit_batch(requests, &prefills, output)?;
        }
        let samp_at = Instant::now();
        let spec = self.manifest.mtp.as_ref().unwrap();
        let batch = batch_opt.ok_or("Missing lookup sampling packet")?;
        let mut lookup_indices = Vec::new();
        let mut mtp_indices = Vec::new();
        for (idx, (_, round)) in rounds.iter().enumerate() {
            if round.is_lookup {
                lookup_indices.push(idx);
            } else {
                mtp_indices.push(idx);
            }
        }
        let histories: Vec<_> = lookup_indices
            .iter()
            .chain(mtp_indices.iter())
            .map(|&idx| {
                let (i, round) = &rounds[idx];
                let opt = &requests[*i].sampling;
                if opt.repetition_penalty != 1.
                    || opt.presence_penalty != 0.
                    || opt.frequency_penalty != 0.
                {
                    let mut history = requests[*i].history.clone();
                    history.extend_from_slice(&round.drafts);
                    Some(history)
                } else {
                    None
                }
            })
            .collect();
        let (lookup_histories, mtp_histories) = histories.split_at(lookup_indices.len());
        let mut rows = Vec::new();
        let mut want_shortlist = Vec::new();
        for &(i, _) in &decoders {
            let req = &requests[i];
            let opt = &req.sampling;
            let use_hist = opt.repetition_penalty != 1.0
                || opt.presence_penalty != 0.0
                || opt.frequency_penalty != 0.0;
            rows.push(SamplingRow {
                source: (&self.manifest.logits, req.slot, 0),
                history: if use_hist { &req.history } else { &[] },
                options: opt,
                step: req.generated,
                mask: None,
            });
            want_shortlist.push(false);
        }
        for (&idx, history) in lookup_indices.iter().zip(lookup_histories) {
            let (i, round) = &rounds[idx];
            let req = &requests[*i];
            for offset in 0..round.plan.tokens {
                rows.push(SamplingRow {
                    source: (&spec.verification_logits, req.slot, offset),
                    history: history
                        .as_deref()
                        .map_or(&[][..], |h| &h[..req.history.len() + offset]),
                    options: &req.sampling,
                    step: req.generated + offset,
                    mask: None,
                });
                want_shortlist.push(false);
            }
        }
        let ordinary_and_lookup_rows = rows.len();
        for (&idx, history) in mtp_indices.iter().zip(mtp_histories) {
            let (i, round) = &rounds[idx];
            let req = &requests[*i];
            for offset in 0..round.plan.tokens {
                rows.push(SamplingRow {
                    source: (&spec.verification_logits, req.slot, offset),
                    history: history
                        .as_deref()
                        .map_or(&[][..], |h| &h[..req.history.len() + offset]),
                    options: &req.sampling,
                    step: req.generated + offset,
                    mask: None,
                });
                want_shortlist.push(true);
            }
        }
        let slots: Vec<_> = decoders
            .iter()
            .map(|&(i, _)| requests[i].slot)
            .chain(
                lookup_indices
                    .iter()
                    .map(|&idx| requests[rounds[idx].0].slot),
            )
            .collect();
        let mtp_control_width = mtp_indices
            .iter()
            .map(|&idx| rounds[idx].1.plan.tokens)
            .max()
            .unwrap_or(0);
        let mut seq_slices = Vec::with_capacity(slots.len() * 2 + mtp_indices.len() * 2);
        for &slot in &slots {
            seq_slices.push((slot, self.manifest.position.as_str(), 4));
            seq_slices.push((slot, self.manifest.status.as_str(), 4));
        }
        for &idx in &mtp_indices {
            let slot = requests[rounds[idx].0].slot;
            seq_slices.push((
                slot,
                spec.verification_tokens.as_str(),
                mtp_control_width * 4,
            ));
            seq_slices.push((
                slot,
                spec.verification_status.as_str(),
                mtp_control_width * 4,
            ));
        }
        let (all_samples, mut all_shortlists, seq_raw) =
            self.gpu_sampling_rows_and_shortlists(&batch, &rows, &want_shortlist, &seq_slices)?;
        let total_exec_s = at.elapsed().as_secs_f64();
        let (packet_s, sampling_s) = if pipeline {
            (total_exec_s, 0.0)
        } else {
            (packet_s, samp_at.elapsed().as_secs_f64())
        };
        let samples = &all_samples[..ordinary_and_lookup_rows * 2];
        let pos_bytes = slots.len() * 8;
        let positions: Vec<[i32; 2]> = seq_raw[..pos_bytes]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                [
                    i32::from_le_bytes(b[0..4].try_into().unwrap()),
                    i32::from_le_bytes(b[4..8].try_into().unwrap()),
                ]
            })
            .collect();
        let mtp_control_values: Vec<u32> = seq_raw[pos_bytes..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let mut mtp_shortlists: Vec<Option<Vec<crate::sampling::Distribution>>> =
            Vec::with_capacity(mtp_indices.len());
        let mut shortlist_drain = all_shortlists.drain(ordinary_and_lookup_rows..);
        for &idx in &mtp_indices {
            let width = rounds[idx].1.plan.tokens;
            let chunk: Vec<_> = shortlist_drain.by_ref().take(width).collect();
            if chunk.len() == width && chunk.iter().all(Option::is_some) {
                mtp_shortlists.push(Some(chunk.into_iter().map(Option::unwrap).collect()));
            } else {
                mtp_shortlists.push(None);
            }
        }
        let rows_total = rows.len() as f64;
        let at = Instant::now();
        let mut samples = samples.as_chunks::<2>().0.iter();
        let mut positions = positions.into_iter();
        for (i, _) in decoders {
            let req = &mut requests[i];
            if !choice.bumped.contains(&i) {
                req.prompt_lookup.reset_streak();
            }
            let [position, status] = positions.next().unwrap();
            if position as usize != req.history.len() || status != 0 {
                return Err("Sampled packet position/status failure".into());
            }
            let token = match super::super::sampling::validate_output(
                samples.next().unwrap(),
                self.manifest.vocab,
            ) {
                Ok(token) => token,
                Err(error) => {
                    req.decoder.fail(error);
                    continue;
                }
            };
            self.commit_sampled_tokens(req, i, vec![token], output)?;
        }
        let mut commits = Vec::with_capacity(lookup_indices.len());
        let mut mtp_committed: Vec<(usize, CommittedRound)> = Vec::with_capacity(mtp_indices.len());
        let mut mtp_shortlists_iter = mtp_shortlists.into_iter();
        let mut mtp_ctrl_iter = if mtp_control_width > 0 {
            mtp_control_values.chunks_exact(2 * mtp_control_width)
        } else {
            [].chunks_exact(1)
        };
        let accepted_inputs = self.manifest.mtp.as_ref().unwrap().accepted_inputs.clone();
        for (i, round) in rounds {
            if !round.is_lookup {
                let width = round.plan.tokens;
                let values = mtp_ctrl_iter.next().unwrap();
                let shortlists = mtp_shortlists_iter.next().unwrap();
                if !choice.bumped.contains(&i) {
                    requests[i].prompt_lookup.reset_streak();
                }
                requests[i].mtp.verification_s += packet_s * width as f64 / rows_total;
                let result = self.sample_verified_round(
                    requests[i],
                    round,
                    Some((
                        &values[..width],
                        &values[mtp_control_width..mtp_control_width + width],
                    )),
                    shortlists,
                );
                match result {
                    Ok(committed_round) => {
                        self.execution.upload_sequence_ids(
                            requests[i].slot,
                            &accepted_inputs,
                            &[committed_round.tokens.len() as u32],
                        )?;
                        mtp_committed.push((i, committed_round));
                    }
                    Err(_) if requests[i].failure().is_some() => output.push(StepOutput {
                        request: i,
                        tokens: vec![],
                    }),
                    Err(error) => return Err(error),
                }
                continue;
            }
            let req = &mut requests[i];
            let width = round.plan.tokens;
            let [position, _] = positions.next().unwrap();
            if position as usize != round.position + width {
                return Err("Lookup verification position mismatch".into());
            }
            let mut tokens = Vec::with_capacity(width);
            let owner_samples = samples
                .as_slice()
                .get(..width)
                .ok_or("Incomplete lookup samples")?;
            for (row, sample) in owner_samples.iter().enumerate() {
                match super::super::sampling::validate_output(sample, round.vocab) {
                    Ok(token) => {
                        tokens.push(token);
                        if round.drafts.get(row) != Some(&token) {
                            break;
                        }
                    }
                    Err(error) => {
                        req.decoder.fail(error);
                        break;
                    }
                }
            }
            samples = samples.as_slice()[width..].iter();
            let share = width as f64 / rows_total;
            req.mtp.verification_s += packet_s * share;
            req.mtp.sampling_s += sampling_s * share;
            req.mtp.rounds += 1;
            req.mtp.lookup_rounds += 1;
            req.mtp.proposed_tokens += round.drafts.len();
            req.mtp.lookup_proposed_tokens += round.drafts.len();
            let accepted = tokens
                .iter()
                .zip(&round.drafts)
                .take_while(|(a, b)| a == b)
                .count();
            req.mtp.accepted_draft_tokens += accepted;
            req.mtp.lookup_accepted_draft_tokens += accepted;
            req.prompt_lookup.observe_sampled(
                accepted,
                round.drafts.len(),
                req.history.len() + tokens.len(),
            );
            // A failed request will discard its arena, including uncommitted writes.
            if req.failure().is_some() {
                continue;
            }
            self.execution.upload_sequence_ids(
                req.slot,
                &accepted_inputs,
                &[tokens.len() as u32],
            )?;
            commits.push((
                i,
                BatchSegment {
                    slot: req.slot,
                    tokens: width,
                },
                round.position,
                tokens,
            ));
        }
        let all_commit_segments: Vec<_> = commits
            .iter()
            .map(|(_, s, _, _)| *s)
            .chain(mtp_committed.iter().map(|(i, r)| BatchSegment {
                slot: requests[*i].slot,
                tokens: r.plan.tokens,
            }))
            .collect();
        if !all_commit_segments.is_empty() {
            self.commit_spec_packet_async(&all_commit_segments)?;
        }
        let total_owners = (slots.len() + mtp_committed.len()).max(1) as f64;
        for (i, _, position, tokens) in commits {
            let req = &mut requests[i];
            self.set_target_cursor(req.slot, position + tokens.len())?;
            req.mtp.restore_s += at.elapsed().as_secs_f64() / total_owners;
            self.commit_sampled_tokens(req, i, tokens, output)?;
        }
        if !mtp_committed.is_empty() {
            let restore_s = at.elapsed().as_secs_f64() / total_owners;
            for (i, round) in &mtp_committed {
                requests[*i].mtp.restore_s += restore_s;
                self.restore_verified_cursor(requests[*i], round, true)?;
            }
            self.warm_committed_batch(requests, &mtp_committed)?;
            for (i, round) in mtp_committed {
                let pos = Some(round.position + round.tokens.len());
                let tokens = self.finish_warmed_commit(requests[i], round, pos)?;
                self.scheduler_statistics.decode_tokens += tokens.len();
                output.push(StepOutput { request: i, tokens });
            }
        }
        if prefills.is_empty() {
            self.sampled_lookup_costs
                .entry(cost_key)
                .or_default()
                .observe(started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    fn set_target_cursor(&mut self, slot: usize, position: usize) -> Result<()> {
        let position = u32::try_from(position).map_err(|_| "Target position exceeds ABI")?;
        let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
        self.execution
            .upload_sequence_ids(slot, &self.manifest.position, &[position])?;
        self.execution
            .upload_sequence_ids(slot, &spec.target_length, &[position])
    }

    fn deferred_verification(&self) -> bool {
        self.manifest
            .mtp
            .as_ref()
            .and_then(|s| s.verification_table.as_ref())
            .is_some_and(|t| t.deferred)
    }
    fn commit_spec_packet(&mut self, segments: &[BatchSegment]) -> Result<()> {
        self.commit_spec_packet_sync(segments, true)
    }
    fn commit_spec_packet_async(&mut self, segments: &[BatchSegment]) -> Result<()> {
        self.commit_spec_packet_sync(segments, false)
    }
    fn commit_spec_packet_sync(
        &mut self,
        segments: &[BatchSegment],
        sync_after: bool,
    ) -> Result<()> {
        use orinfer_model_sdk::packet::BatchOperation;
        let (plan, bindings) = self
            .batch_plans
            .cached_batch(segments, BatchOperation::Commit)?;
        self.upload_spec_bindings(segments, BatchOperation::Commit, bindings)?;
        if sync_after {
            self.execution.execute_cached_batch_operation(
                BatchOperation::Commit,
                segments.iter().map(|s| (s.slot, s.tokens)).collect(),
                &plan,
                true,
                true,
            )
        } else {
            self.execution.execute_cached_batch_operation_async_with(
                BatchOperation::Commit,
                segments.iter().map(|s| (s.slot, s.tokens)).collect(),
                &plan,
                true,
                true,
                &mut || {},
            )
        }
    }
    fn upload_spec_bindings(
        &mut self,
        segments: &[BatchSegment],
        phase: orinfer_model_sdk::packet::BatchOperation,
        bindings: std::rc::Rc<orinfer_model_sdk::packet::StateBindings>,
    ) -> Result<()> {
        use orinfer_model_sdk::packet::BatchOperation;
        let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP contract")?;
        let suffix = self
            .manifest
            .packet_table()
            .map(|t| {
                segments
                    .len()
                    .checked_mul(t.columns.len())
                    .ok_or("MTP table size overflow")
            })
            .transpose()?
            .unwrap_or(0);
        let prefix = bindings
            .len()
            .checked_sub(suffix)
            .ok_or("Truncated MTP packet bindings")?;
        let mut tables = vec![];
        if let Some(table) = self.manifest.packet_table() {
            tables.push((table.buffer.as_str(), prefix..bindings.len()));
        }
        if prefix != 0 {
            match phase {
                BatchOperation::Commit => {
                    let table = spec
                        .commit_state_table
                        .as_ref()
                        .ok_or("Missing commit pointer table")?;
                    tables.push((table.as_str(), 0..prefix));
                }
                BatchOperation::Verification => {
                    let table = spec
                        .verification_table
                        .as_ref()
                        .ok_or("Missing verification pointer table")?;
                    let mut offset = 0;
                    for segment in segments {
                        self.execution.upload_sequence_ids(
                            segment.slot,
                            &table.row_offset,
                            &[offset as u32],
                        )?;
                        offset += segment.tokens;
                    }
                    tables.push((table.buffer.as_str(), 0..prefix));
                }
                BatchOperation::MixedRows { prefills } => {
                    let table = spec
                        .verification_table
                        .as_ref()
                        .ok_or("Missing verification pointer table")?;
                    let mut offset = 0;
                    for segment in segments {
                        self.execution.upload_sequence_ids(
                            segment.slot,
                            &table.row_offset,
                            &[offset as u32],
                        )?;
                        offset += segment.tokens;
                    }
                    let layers = self
                        .manifest
                        .batch_layout
                        .as_ref()
                        .map_or(0, |l| l.layers.len());
                    let verified_count = segments.len().saturating_sub(usize::from(prefills));
                    let causal_len = verified_count * layers * table.columns.len();
                    if causal_len > prefix {
                        return Err("Truncated mixed verification pointer table".into());
                    }
                    if causal_len != 0 {
                        tables.push((table.buffer.as_str(), 0..causal_len));
                    }
                    if causal_len < prefix {
                        let state = self
                            .manifest
                            .state_pointer_table
                            .as_ref()
                            .ok_or("Missing ordinary state table for mixed decode packet")?;
                        tables.push((state.buffer.as_str(), causal_len..prefix));
                    }
                }
                _ => return Err("Unexpected MTP table bindings".into()),
            }
        }
        if tables.is_empty() {
            Ok(())
        } else {
            self.execution
                .upload_sequence_address_ranges(bindings, &tables)
        }
    }
    fn execute_spec_packet(
        &mut self,
        segments: &[BatchSegment],
        phase: orinfer_model_sdk::packet::BatchOperation,
    ) -> Result<()> {
        self.execute_spec_packet_phase(segments, phase, ExecutionPhase::Decode)
    }
    pub(in crate::runtime) fn execute_spec_packet_phase(
        &mut self,
        segments: &[BatchSegment],
        phase: orinfer_model_sdk::packet::BatchOperation,
        execution_phase: ExecutionPhase,
    ) -> Result<()> {
        let (plan, bindings) = self.batch_plans.cached_batch(segments, phase)?;
        self.upload_spec_bindings(segments, phase, bindings)?;
        self.execution.execute_cached_batch_operation(
            phase,
            segments.iter().map(|s| (s.slot, s.tokens)).collect(),
            &plan,
            execution_phase == ExecutionPhase::Decode,
            true,
        )
    }
    fn execute_spec_packet_async(
        &mut self,
        segments: &[BatchSegment],
        phase: orinfer_model_sdk::packet::BatchOperation,
    ) -> Result<()> {
        let (plan, bindings) = self.batch_plans.cached_batch(segments, phase)?;
        self.upload_spec_bindings(segments, phase, bindings)?;
        self.execution.execute_cached_batch_operation_async_with(
            phase,
            segments.iter().map(|s| (s.slot, s.tokens)).collect(),
            &plan,
            true,
            true,
            &mut || {},
        )
    }
    fn warm_committed_batch(
        &mut self,
        requests: &mut [&mut RequestState],
        committed: &[(usize, CommittedRound)],
    ) -> Result<()> {
        use orinfer_model_sdk::packet::BatchOperation;
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        let capacity = spec.batch_warm_capacity.max(
            *spec
                .batch_draft_profiles
                .last()
                .ok_or("Missing warm batch capacity")?,
        );
        let at = Instant::now();
        let mut cursor = 0;
        while cursor < committed.len() {
            let mut rows = 0;
            let mut segments = vec![];
            let mut endpoints = vec![];
            while cursor < committed.len() {
                let (i, round) = &committed[cursor];
                let tokens = round.tokens.len();
                if rows + tokens > capacity {
                    break;
                }
                let (warm, live) = spec.warm_plan(tokens)?;
                if live != tokens {
                    return Err("Accepted warm chain exceeds native capacity".into());
                }
                let slot = requests[*i].slot;
                self.execution
                    .upload_sequence_ids(slot, &spec.input, &round.tokens)?;
                self.prepare_sequence_program_inputs(slot, &warm.program, &round.tokens, &[])?;
                self.execution.ensure_sequence_program_at(
                    slot,
                    &warm.program,
                    round.position,
                    tokens,
                )?;
                segments.push(BatchSegment {
                    slot: requests[*i].slot,
                    tokens,
                });
                endpoints.push(BatchSegment {
                    slot: requests[*i].slot,
                    tokens: 1,
                });
                rows += tokens;
                cursor += 1;
            }
            if segments.is_empty() {
                return Err("Accepted warm chain exceeds native packet capacity".into());
            }
            // Canonicalize segment order by token count so indirect CUDA graphs
            // share one capture across all permutations of the same multiset.
            segments.sort_unstable_by_key(|s| (s.tokens, s.slot));
            // Each owner processes its complete causal chain once. Only dense
            // projection/MoE rows are joined; heads consume request endpoints.
            let is_last = cursor == committed.len();
            if self
                .batch_plans
                .supports_batch(&segments, BatchOperation::WarmHead)
            {
                if is_last {
                    self.execute_spec_packet_async(&segments, BatchOperation::WarmHead)?;
                } else {
                    self.execute_spec_packet(&segments, BatchOperation::WarmHead)?;
                }
            } else {
                self.execute_spec_packet(&segments, BatchOperation::Warm)?;
                if is_last {
                    self.execute_spec_packet_async(&endpoints, BatchOperation::DraftHead)?;
                } else {
                    self.execute_spec_packet(&endpoints, BatchOperation::DraftHead)?;
                }
            }
        }
        let total: usize = committed.iter().map(|(_, c)| c.tokens.len()).sum();
        let seconds = at.elapsed().as_secs_f64();
        for (i, round) in committed {
            requests[*i].mtp.refresh_s += seconds * round.tokens.len() as f64 / total as f64;
        }
        Ok(())
    }
    fn warm_lagging_batch(
        &mut self,
        requests: &mut [&mut RequestState],
        selected: &[(usize, usize)],
        cursors: &mut [[i32; 2]],
    ) -> Result<()> {
        use orinfer_model_sdk::packet::BatchOperation;
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        let ring = spec
            .hidden_ring
            .as_ref()
            .and_then(|n| self.manifest.buffers.iter().find(|b| b.name == *n))
            .map(|b| b.shape[0])
            .unwrap_or(1);
        let capacity = spec.batch_warm_capacity.max(
            *spec
                .batch_draft_profiles
                .last()
                .ok_or("Missing warm batch capacity")?,
        );
        let mut pending = vec![];
        for (idx, (&(i, _), cursor)) in selected.iter().zip(cursors.iter()).enumerate() {
            let req = &requests[i];
            if req.failure().is_some() || req.mtp_blocked || cursor[0] < 0 || cursor[1] < 0 {
                continue;
            }
            let (position, draft_position) = (cursor[0] as usize, cursor[1] as usize);
            if req.warm.tokens > position || draft_position != req.warm.tokens {
                continue;
            }
            let lag = position - req.warm.tokens;
            if lag == 0 || lag > ring || position >= req.history.len() {
                continue;
            }
            if let Ok((_, live)) = spec.warm_plan(lag)
                && live == lag
            {
                pending.push((idx, i, position, lag));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        let at = Instant::now();
        let mut cursor = 0;
        let mut total_lag = 0usize;
        while cursor < pending.len() {
            let mut rows = 0;
            let mut segments = vec![];
            let mut endpoints = vec![];
            let start = cursor;
            while cursor < pending.len() {
                let (_, i, position, lag) = pending[cursor];
                if rows + lag > capacity {
                    break;
                }
                let (warm, _) = spec.warm_plan(lag)?;
                let slot = requests[i].slot;
                let warm_pos = requests[i].warm.tokens;
                let tokens = requests[i].history[warm_pos + 1..position + 1].to_vec();
                self.execution
                    .upload_sequence_ids(slot, &spec.input, &tokens)?;
                self.prepare_sequence_program_inputs(slot, &warm.program, &tokens, &[])?;
                self.execution
                    .ensure_sequence_program_at(slot, &warm.program, warm_pos, lag)?;
                segments.push(BatchSegment { slot, tokens: lag });
                endpoints.push(BatchSegment { slot, tokens: 1 });
                rows += lag;
                total_lag += lag;
                cursor += 1;
            }
            if segments.is_empty() {
                break;
            }
            segments.sort_unstable_by_key(|s| (s.tokens, s.slot));
            let is_last = cursor == pending.len();
            if self
                .batch_plans
                .supports_batch(&segments, BatchOperation::WarmHead)
            {
                if is_last {
                    self.execute_spec_packet_async(&segments, BatchOperation::WarmHead)?;
                } else {
                    self.execute_spec_packet(&segments, BatchOperation::WarmHead)?;
                }
            } else {
                self.execute_spec_packet(&segments, BatchOperation::Warm)?;
                if is_last {
                    self.execute_spec_packet_async(&endpoints, BatchOperation::DraftHead)?;
                } else {
                    self.execute_spec_packet(&endpoints, BatchOperation::DraftHead)?;
                }
            }
            for &(idx, i, position, _) in &pending[start..cursor] {
                requests[i].warm.tokens = position;
                cursors[idx][1] = position as i32;
            }
        }
        let seconds = at.elapsed().as_secs_f64();
        if total_lag > 0 {
            for &(_, i, _, lag) in &pending[..cursor] {
                requests[i].mtp.refresh_s += seconds * lag as f64 / total_lag as f64;
            }
        }
        Ok(())
    }
    fn generate_batch_drafts(
        &mut self,
        requests: &mut [&mut RequestState],
        drafts: &mut [(usize, DraftRound)],
    ) -> Result<()> {
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        while drafts.iter().any(|(_, d)| !d.done) {
            let active: Vec<_> = drafts
                .iter()
                .enumerate()
                .filter(|(_, (_, d))| !d.done)
                .map(|(i, _)| i)
                .collect();
            let advancing: Vec<_> = active
                .iter()
                .copied()
                .filter(|&i| !drafts[i].1.round.drafts.is_empty())
                .collect();
            let mut segments = vec![];
            for &j in &advancing {
                let (i, draft) = &drafts[j];
                let slot = requests[*i].slot;
                self.prepare_sequence_program_inputs(
                    slot,
                    &spec.draft_program,
                    &[*draft.round.drafts.last().unwrap()],
                    &[],
                )?;
                self.execution.ensure_sequence_program_at(
                    slot,
                    &spec.draft_program,
                    draft.round.position + draft.round.drafts.len() - 1,
                    1,
                )?;
                segments.push(BatchSegment {
                    slot: requests[*i].slot,
                    tokens: 1,
                });
            }
            let batch_opt = self
                .manifest
                .sampling
                .as_ref()
                .and_then(|s| s.batch.as_ref())
                .cloned();
            let all_shortlist = batch_opt.as_ref().is_some_and(|b| {
                !active.is_empty()
                    && active.len() <= b.capacity
                    && active.iter().all(|&j| {
                        drafts[j].1.round.host_sampling
                            && supports_gpu_shortlist(requests[drafts[j].0])
                    })
            });
            if !segments.is_empty()
                && (segments.len() >= 2 || self.manifest.packet_table().is_some())
            {
                // A package binds at most its declared draft lanes per packet;
                // wider cohorts split into sequential draft packets.
                let lanes = spec
                    .batch_draft_profiles
                    .last()
                    .copied()
                    .unwrap_or(segments.len());
                let chunks: Vec<_> = segments.chunks(lanes.max(1)).collect();
                for (c_idx, chunk) in chunks.iter().enumerate() {
                    let (plan, bindings) = self
                        .batch_plans
                        .cached_batch(chunk, orinfer_model_sdk::packet::BatchOperation::Draft)?;
                    self.upload_spec_bindings(
                        chunk,
                        orinfer_model_sdk::packet::BatchOperation::Draft,
                        bindings,
                    )?;
                    let seg_keys: Vec<_> = chunk.iter().map(|s| (s.slot, s.tokens)).collect();
                    let async_last = all_shortlist && c_idx + 1 == chunks.len();
                    if async_last {
                        self.execution.execute_cached_batch_operation_async_with(
                            orinfer_model_sdk::packet::BatchOperation::Draft,
                            seg_keys,
                            &plan,
                            true,
                            true,
                            &mut || {},
                        )?;
                    } else {
                        self.execution.execute_cached_batch_operation(
                            orinfer_model_sdk::packet::BatchOperation::Draft,
                            seg_keys,
                            &plan,
                            true,
                            true,
                        )?;
                    }
                }
            } else if let Some(segment) = segments.first() {
                self.execution.activate_sequence(segment.slot)?;
                self.launch_rows(&spec.draft_program, 1, ExecutionPhase::Decode)?;
            }
            let slots: Vec<_> = active.iter().map(|&j| requests[drafts[j].0].slot).collect();
            let mut draft_shortlists: Vec<Option<crate::sampling::Distribution>> =
                vec![None; active.len()];
            let controls: Vec<[i32; 2]> = if all_shortlist && let Some(ref batch) = batch_opt {
                let draft_logits = spec.draft_logits.clone();
                let rows_spec: Vec<_> = active
                    .iter()
                    .map(|&j| {
                        let (i, draft) = &drafts[j];
                        let req = &requests[*i];
                        SamplingRow {
                            source: (&draft_logits, req.slot, 0),
                            history: draft.history.as_deref().unwrap_or(&[]),
                            options: &req.sampling,
                            step: req.generated + draft.round.drafts.len(),
                            mask: None,
                        }
                    })
                    .collect();
                let want = vec![true; rows_spec.len()];
                let mut seq_slices = Vec::with_capacity(slots.len() * 2);
                for &slot in &slots {
                    seq_slices.push((slot, spec.token.as_str(), 4));
                    seq_slices.push((slot, spec.status.as_str(), 4));
                }
                match self.gpu_sampling_rows_and_shortlists(batch, &rows_spec, &want, &seq_slices) {
                    Ok((_, dists, seq_raw)) => {
                        draft_shortlists = dists;
                        seq_raw
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|b| {
                                [
                                    i32::from_le_bytes(b[0..4].try_into().unwrap()),
                                    i32::from_le_bytes(b[4..8].try_into().unwrap()),
                                ]
                            })
                            .collect()
                    }
                    Err(_) => self.execution.read_sequence_controls(
                        &slots,
                        [spec.token.as_str(), spec.status.as_str()],
                    )?,
                }
            } else {
                let controls = self
                    .execution
                    .read_sequence_controls(&slots, [spec.token.as_str(), spec.status.as_str()])?;
                if let Some(ref batch) = batch_opt {
                    let mut indices = Vec::new();
                    for (pos, &j) in active.iter().enumerate() {
                        let (i, draft) = &drafts[j];
                        if draft.round.host_sampling && supports_gpu_shortlist(requests[*i]) {
                            indices.push(pos);
                        }
                    }
                    if !indices.is_empty() && indices.len() <= batch.capacity {
                        let draft_logits = spec.draft_logits.clone();
                        let rows_spec: Vec<_> = indices
                            .iter()
                            .map(|&pos| {
                                let (i, draft) = &drafts[active[pos]];
                                let req = &requests[*i];
                                SamplingRow {
                                    source: (&draft_logits, req.slot, 0),
                                    history: draft.history.as_deref().unwrap_or(&[]),
                                    options: &req.sampling,
                                    step: req.generated + draft.round.drafts.len(),
                                    mask: None,
                                }
                            })
                            .collect();
                        if let Ok(dists) = self.gpu_sampling_shortlists(batch, &rows_spec) {
                            for (pos, dist) in indices.into_iter().zip(dists) {
                                draft_shortlists[pos] = dist;
                            }
                        }
                    }
                }
                controls
            };
            for ((j, control), shortlist) in active.into_iter().zip(controls).zip(draft_shortlists)
            {
                let (i, draft) = &mut drafts[j];
                match self.consume_draft(requests[*i], draft, Some(control), shortlist) {
                    Ok(()) => {}
                    Err(_) if requests[*i].failure().is_some() => {
                        draft.done = true;
                        draft.failed = true;
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }
    pub(super) fn refresh_request_mtp(
        &mut self,
        req: &mut RequestState,
        head: bool,
    ) -> Result<bool> {
        self.refresh_request_mtp_at(req, head, None)
    }
    fn refresh_request_mtp_at(
        &mut self,
        req: &mut RequestState,
        head: bool,
        cursors: Option<[i32; 2]>,
    ) -> Result<bool> {
        let Some(spec) = self.manifest.mtp.clone() else {
            return Ok(true);
        };
        let [position, draft_position] = match cursors {
            Some(values) => values,
            None => self
                .execution
                .read_control_group([&self.manifest.position, &spec.position])?,
        };
        if position < 0 || draft_position < 0 {
            return Err("Invalid private MTP cursor".into());
        }
        let (position, draft_position) = (position as usize, draft_position as usize);
        if req.warm.tokens > position || draft_position != req.warm.tokens {
            return Err(format!(
                "Private MTP cursor mismatch: slot {}, target {position}, draft {draft_position}, warm {}",
                req.slot, req.warm.tokens
            ));
        }
        let lag = position - req.warm.tokens;
        let ring = spec
            .hidden_ring
            .as_ref()
            .and_then(|n| self.manifest.buffers.iter().find(|b| b.name == *n))
            .map(|b| b.shape[0])
            .unwrap_or(1);
        if req.mtp_blocked || lag > ring {
            req.mtp_blocked = true;
            return Ok(false);
        }
        if lag != 0 {
            let at = Instant::now();
            self.mtp_warm_state(
                &spec,
                &req.history[req.warm.tokens + 1..position + 1],
                &|| false,
                ExecutionPhase::Decode,
                head,
            )?;
            req.warm.tokens = position;
            req.mtp.refresh_s += at.elapsed().as_secs_f64();
        }
        Ok(true)
    }
    pub(super) fn speculative_request_step(
        &mut self,
        req: &mut RequestState,
        max_rows: usize,
    ) -> Result<Vec<u32>> {
        let round = match self.prepare_speculative_round(req, max_rows)? {
            Preparation::Finished(tokens) => return Ok(tokens),
            Preparation::Round(round) => round,
        };
        self.verify_single_round(req, &round)?;
        self.commit_verified_round(req, round)
    }
    fn start_speculative_round(
        &mut self,
        req: &mut RequestState,
        max_rows: usize,
        cursors: Option<[i32; 2]>,
    ) -> Result<DraftPreparation> {
        if req.failure().is_some() {
            return Ok(DraftPreparation::Finished(vec![]));
        }
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        if cursors.is_none() || cursors.is_some_and(|v| v[0] != v[1]) {
            self.execution.activate_sequence(req.slot)?;
        }
        let valid = self.refresh_request_mtp_at(req, true, cursors)?;
        let position = match cursors {
            Some(values) => values[0],
            None => self.read_control(&self.manifest.position)?,
        } as usize;
        let remaining = req.limit - req.generated;
        let plan = valid
            .then(|| {
                spec.best_verification_plan(
                    remaining
                        .min(max_rows)
                        .min(spec.default_verification_tokens)
                        .min(self.manifest.max_context - position),
                )
            })
            .flatten();
        let pending = *req.history.last().ok_or("Missing pending token")?;
        let Some(plan) = plan else {
            self.execution.activate_sequence(req.slot)?;
            self.execute_target_tail(req)?;
            let out = self.commit_ordinary_token(req)?;
            if valid {
                self.refresh_request_mtp(req, true)?;
            }
            return Ok(DraftPreparation::Finished(out));
        };
        let host_sampling = !req.sampling.is_greedy() || req.sampling.top_logprobs.is_some();
        let lookup = (self.prompt_lookup && !host_sampling)
            .then(|| {
                req.prompt_lookup
                    .propose(&req.core.history, plan.tokens - 1)
            })
            .flatten();
        let is_lookup = lookup.is_some();
        if !is_lookup
            && plan.tokens >= 3
            && let Some(save) = &spec.draft_snapshot_program
        {
            let submitted = match self.manifest.programs.get(save) {
                Some(ops) => self
                    .execution
                    .try_submit_sequence_copy_program(req.slot, ops)?,
                None => false,
            };
            if !submitted {
                self.execution.activate_sequence(req.slot)?;
                self.execution
                    .submit_program(save, ExecutionPhase::Decode)?;
            }
        }
        let drafts = lookup.unwrap_or_default();
        if is_lookup {
            req.mtp.lookup_rounds += 1;
            req.mtp.lookup_proposed_tokens += drafts.len();
        }
        let need_history = req.sampling.repetition_penalty != 1.0
            || req.sampling.presence_penalty != 0.0
            || req.sampling.frequency_penalty != 0.0;
        Ok(DraftPreparation::Draft(Box::new(DraftRound {
            round: PreparedRound {
                plan: plan.clone(),
                position,
                remaining,
                vocab: self.manifest.vocab,
                host_sampling,
                is_lookup,
                drafts,
                proposals: vec![],
                verification: vec![pending],
            },
            decoder: req.decoder.fork(),
            history: need_history.then(|| req.history.clone()),
            done: is_lookup,
            failed: false,
            started: Instant::now(),
        })))
    }

    /// Use the model's ordinary one-row packet for an MTP tail whenever that
    /// capability is declared. The packet owns target capture as well as state.
    fn execute_target_tail(&mut self, req: &mut RequestState) -> Result<()> {
        if self.manifest.batch_profiles.contains(&1) {
            let allow_replay = req.limit - req.generated >= 2;
            let segments = self.prepare_batch_inputs(&mut [req], &[(0, 1)])?;
            let (plan, _) = self.batch_plans.cached_batch(
                &segments,
                orinfer_model_sdk::packet::BatchOperation::Ordinary,
            )?;
            self.execution.execute_batch(
                segments.iter().map(|s| (s.slot, s.tokens)).collect(),
                &plan,
                true,
                allow_replay,
            )
        } else {
            let pending = *req.history.last().ok_or("Missing target tail input")?;
            self.upload_ids(&self.manifest.token, &[pending])?;
            self.prepare_inputs(&[pending], &req.history[..req.history.len() - 1])?;
            self.upload_segment_controls(1)?;
            self.launch_program("decode", ExecutionPhase::Decode)?;
            if let Some(spec) = &self.manifest.mtp {
                self.mtp_capture(spec, 1, ExecutionPhase::Decode)?;
            }
            Ok(())
        }
    }
    fn consume_draft(
        &mut self,
        req: &mut RequestState,
        build: &mut DraftRound,
        controls: Option<[i32; 2]>,
        shortlist: Option<crate::sampling::Distribution>,
    ) -> Result<()> {
        let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
        let round = &mut build.round;
        let vocab = round.vocab;
        let host_sampling = round.host_sampling;
        let drafts = &mut round.drafts;
        let proposals = &mut round.proposals;
        let draft_decoder = &mut build.decoder;
        let draft_history = &mut build.history;
        let draft_options = crate::sampling::Options {
            top_logprobs: None,
            ..req.sampling.clone()
        };
        let i = drafts.len();
        let [selected, status] = match controls {
            Some(values) => values,
            None => self
                .execution
                .read_control_group([&spec.token, &spec.status])?,
        };
        if status != 0 || selected < 0 || selected as usize >= vocab {
            return Err("Invalid request draft token".into());
        }
        let token = if !host_sampling {
            let token = match draft_decoder
                .greedy_candidate(selected as u32, vocab)
                .inspect_err(|error| {
                    if draft_decoder.failure().is_some() {
                        req.decoder.fail(error.clone());
                    }
                })? {
                Some(token) => token,
                None => {
                    self.execution.activate_sequence(req.slot)?;
                    let raw = self
                        .execution
                        .download_bytes(&spec.draft_logits, vocab * 4)?;
                    let fallback_history;
                    let hist: &[u32] = match draft_history.as_deref() {
                        Some(h) => h,
                        None => {
                            let mut h = req.history.clone();
                            h.extend_from_slice(drafts);
                            fallback_history = h;
                            &fallback_history
                        }
                    };
                    draft_decoder
                        .law_validated(
                            &floats(&raw, crate::artifact::Dtype::F32),
                            hist,
                            &draft_options,
                        )
                        .inspect_err(|error| {
                            if draft_decoder.failure().is_some() {
                                req.decoder.fail(error.clone());
                            }
                        })?
                        .distribution
                        .draw(0.0)?
                }
            };
            if token != selected as u32 {
                self.execution
                    .upload_sequence_ids(req.slot, &spec.token, &[token])?;
            }
            draft_decoder.consume(token).inspect_err(|error| {
                req.decoder.fail(error.clone());
            })?;
            token
        } else {
            let distribution = if let Some(dist) = shortlist {
                dist
            } else {
                self.execution.activate_sequence(req.slot)?;
                let raw = self
                    .execution
                    .download_bytes(&spec.draft_logits, vocab * 4)?;
                let fallback_history;
                let hist: &[u32] = match draft_history.as_deref() {
                    Some(h) => h,
                    None => {
                        let mut h = req.history.clone();
                        h.extend_from_slice(drafts);
                        fallback_history = h;
                        &fallback_history
                    }
                };
                draft_decoder
                    .law_validated(
                        &floats(&raw, crate::artifact::Dtype::F32),
                        hist,
                        &draft_options,
                    )
                    .inspect_err(|error| {
                        if draft_decoder.failure().is_some() {
                            req.decoder.fail(error.clone());
                        }
                    })?
                    .distribution
            };
            let token = distribution.draw(crate::sampling::counter_uniform(
                req.sampling.seed,
                crate::mtp::DRAFT_STREAM,
                (req.generated + i) as u64,
            ))?;
            proposals.push(crate::mtp::Proposal {
                token,
                distribution,
            });
            if drafts.len() + 1 < round.plan.tokens - 1 {
                self.execution
                    .upload_sequence_ids(req.slot, &spec.token, &[token])?;
            }
            draft_decoder.consume(token).inspect_err(|error| {
                req.decoder.fail(error.clone());
            })?;
            token
        };
        drafts.push(token);
        if let Some(h) = draft_history.as_mut() {
            h.push(token);
        }
        build.done = draft_decoder.finished() || drafts.len() == round.plan.tokens - 1;
        Ok(())
    }
    fn finish_drafts(req: &mut RequestState, mut build: DraftRound) -> Result<PreparedRound> {
        let round = &mut build.round;
        req.mtp.proposed_tokens += round.drafts.len();
        // Padding after EOS has no authority over the parser or committed tokens.
        round.drafts.resize(
            round.plan.tokens - 1,
            *round.drafts.last().ok_or("Empty draft profile")?,
        );
        round.verification.extend_from_slice(&round.drafts);
        req.mtp.draft_s += build.started.elapsed().as_secs_f64();
        Ok(build.round)
    }
    pub(super) fn prepare_speculative_round(
        &mut self,
        req: &mut RequestState,
        max_rows: usize,
    ) -> Result<Preparation> {
        let mut build = match self.start_speculative_round(req, max_rows, None)? {
            DraftPreparation::Finished(tokens) => return Ok(Preparation::Finished(tokens)),
            DraftPreparation::Draft(build) => *build,
        };
        while !build.done {
            if !build.round.drafts.is_empty() {
                let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
                self.prepare_program_inputs(
                    &spec.draft_program,
                    &[*build.round.drafts.last().unwrap()],
                    &[],
                )?;
                let program = spec.draft_program.clone();
                if self.manifest.packet_table().is_some() {
                    self.execution.ensure_sequence_program_at(
                        req.slot,
                        &program,
                        build.round.position + build.round.drafts.len() - 1,
                        1,
                    )?;
                    self.execute_spec_packet(
                        &[BatchSegment {
                            slot: req.slot,
                            tokens: 1,
                        }],
                        orinfer_model_sdk::packet::BatchOperation::Draft,
                    )?;
                } else {
                    self.launch_rows(&program, 1, ExecutionPhase::Decode)?;
                }
            }
            let shortlist = if build.round.host_sampling
                && supports_gpu_shortlist(req)
                && let Some(batch) = self
                    .manifest
                    .sampling
                    .as_ref()
                    .and_then(|s| s.batch.as_ref())
                    .cloned()
                && let Some(spec) = self.manifest.mtp.as_ref()
            {
                let draft_logits = spec.draft_logits.clone();
                let row = [SamplingRow {
                    source: (&draft_logits, req.slot, 0),
                    history: build.history.as_deref().unwrap_or(&[]),
                    options: &req.sampling,
                    step: req.generated + build.round.drafts.len(),
                    mask: None,
                }];
                self.gpu_sampling_shortlists(&batch, &row)
                    .ok()
                    .and_then(|mut v| v.pop().flatten())
            } else {
                None
            };
            self.consume_draft(req, &mut build, None, shortlist)?;
        }
        Ok(Preparation::Round(Self::finish_drafts(req, build)?))
    }
    pub(super) fn verify_single_round(
        &mut self,
        req: &mut RequestState,
        round: &PreparedRound,
    ) -> Result<()> {
        let plan = &round.plan;
        let verification = &round.verification;
        let at = Instant::now();
        let packet = self
            .manifest
            .mtp
            .as_ref()
            .is_some_and(|spec| spec.batch_verification_tokens.contains(&plan.tokens));
        self.upload_segment_controls(plan.tokens)?;
        if packet {
            self.execution
                .ensure_sequence_program(req.slot, &plan.program)?;
        }
        self.upload_ids(&self.manifest.input, verification)?;
        self.prepare_verification_inputs(
            &plan.program,
            verification,
            &req.history[..req.history.len() - 1],
        )?;
        if packet {
            self.execute_spec_packet(
                &[BatchSegment {
                    slot: req.slot,
                    tokens: plan.tokens,
                }],
                orinfer_model_sdk::packet::BatchOperation::Verification,
            )?;
        } else {
            self.launch_rows(&plan.program, plan.tokens, ExecutionPhase::Decode)?;
            self.launch_rows(&plan.capture_program, plan.tokens, ExecutionPhase::Decode)?;
        }
        req.mtp.verification_s += at.elapsed().as_secs_f64();
        Ok(())
    }
    fn sample_verified_round(
        &mut self,
        req: &mut RequestState,
        round: PreparedRound,
        controls: Option<(&[u32], &[u32])>,
        shortlists: Option<Vec<crate::sampling::Distribution>>,
    ) -> Result<CommittedRound> {
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        let PreparedRound {
            plan,
            position,
            remaining,
            vocab,
            host_sampling,
            is_lookup,
            drafts,
            proposals,
            verification: _,
        } = round;
        let owned;
        let (target, status) = if let Some(values) = controls {
            values
        } else {
            owned = (
                self.read_controls(&spec.verification_tokens, plan.tokens)?,
                self.read_controls(&spec.verification_status, plan.tokens)?,
            );
            (owned.0.as_slice(), owned.1.as_slice())
        };
        if target.len() != plan.tokens || status.len() != plan.tokens {
            return Err("Verification control extent mismatch".into());
        }
        if target.iter().any(|&id| id as usize >= vocab) || status.iter().any(|&s| s != 0) {
            return Err("Invalid request verification output".into());
        }
        req.mtp.rounds += 1;
        let at = Instant::now();
        let committed = if !host_sampling {
            let mut committed = Vec::with_capacity(plan.tokens);
            let mut logits = None;
            let mut history = req.history.clone();
            for (row, &selected) in target.iter().enumerate() {
                let token = match req.decoder.greedy_candidate(selected, vocab)? {
                    Some(token) => token,
                    None => {
                        if logits.is_none() {
                            self.execution.activate_sequence(req.slot)?;
                            let raw = self.execution.download_bytes(
                                &spec.verification_logits,
                                plan.tokens * vocab * 4,
                            )?;
                            logits = Some(floats(&raw, crate::artifact::Dtype::F32));
                        }
                        req.core
                            .decoder
                            .law_validated(
                                &logits.as_ref().unwrap()[row * vocab..(row + 1) * vocab],
                                &history,
                                &req.core.sampling,
                            )?
                            .distribution
                            .draw(0.0)?
                    }
                };
                req.decoder.consume(token)?;
                committed.push(token);
                history.push(token);
                if drafts.get(row) != Some(&token) || req.decoder.finished() {
                    break;
                }
            }
            committed
        } else if let Some(targets) = shortlists {
            let core = &mut req.core;
            crate::sampling::verify_distributions(
                &proposals,
                &targets,
                &core.sampling,
                &mut core.decoder,
                core.generated,
            )?
        } else {
            self.execution.activate_sequence(req.slot)?;
            let raw = self
                .execution
                .download_bytes(&spec.verification_logits, plan.tokens * vocab * 4)?;
            let core = &mut req.core;
            crate::sampling::verify_validated(
                &proposals,
                &floats(&raw, crate::artifact::Dtype::F32),
                &core.history,
                &core.sampling,
                &mut core.decoder,
                core.generated,
                vocab,
            )?
        };
        if committed.is_empty() || committed.len() > remaining {
            return Err("Invalid speculative commit length".into());
        }
        req.mtp.sampling_s += at.elapsed().as_secs_f64();
        let accepted = if host_sampling {
            committed
                .iter()
                .zip(&proposals)
                .take_while(|(token, proposal)| **token == proposal.token)
                .count()
        } else {
            committed
                .iter()
                .zip(&drafts)
                .take_while(|(token, draft)| token == draft)
                .count()
        };
        req.mtp.accepted_draft_tokens += accepted;
        if !is_lookup {
            req.draft_acceptance.observe(drafts.len(), accepted);
        }
        if is_lookup {
            req.mtp.lookup_accepted_draft_tokens += accepted;
            req.prompt_lookup
                .observe(accepted, drafts.len(), req.history.len() + committed.len());
        }
        Ok(CommittedRound {
            tokens: committed,
            plan,
            position,
            is_lookup,
        })
    }
    fn restore_verified_cursor(
        &mut self,
        req: &mut RequestState,
        round: &CommittedRound,
        restored: bool,
    ) -> Result<()> {
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        let CommittedRound {
            tokens: committed,
            plan,
            position,
            is_lookup,
        } = round;
        let at = Instant::now();
        if !restored {
            self.execution.activate_sequence(req.slot)?;
        }
        if !restored && (spec.commit_always || committed.len() < plan.tokens) {
            self.upload_ids(&spec.accepted_inputs, &[committed.len() as u32])?;
            self.launch_rows(&plan.restore_program, plan.tokens, ExecutionPhase::Decode)?;
        }
        if restored || spec.commit_always || committed.len() < plan.tokens {
            self.set_target_cursor(req.slot, *position + committed.len())?;
        }
        req.mtp.restore_s += at.elapsed().as_secs_f64();
        req.history.extend_from_slice(committed);
        req.generated += committed.len();
        let at = Instant::now();
        if !*is_lookup
            && plan.tokens >= 3
            && let Some(restore) = &spec.draft_restore_program
        {
            let submitted = match self.manifest.programs.get(restore) {
                Some(ops) => self
                    .execution
                    .try_submit_sequence_copy_program(req.slot, ops)?,
                None => false,
            };
            if !submitted {
                self.execution.activate_sequence(req.slot)?;
                self.execution
                    .submit_program(restore, ExecutionPhase::Decode)?;
            }
        }
        self.execution
            .upload_sequence_ids(req.slot, &spec.position, &[*position as u32])?;
        req.mtp.refresh_s += at.elapsed().as_secs_f64();
        Ok(())
    }
    fn finish_warmed_commit(
        &mut self,
        req: &mut RequestState,
        round: CommittedRound,
        position: Option<usize>,
    ) -> Result<Vec<u32>> {
        let committed = round.tokens;
        req.warm.tokens = round.position + committed.len();
        self.execution.upload_sequence_ids(
            req.slot,
            &self.manifest.token,
            &[*committed.last().expect("nonempty commit")],
        )?;
        if match position {
            Some(p) => p,
            None => self.read_control(&self.manifest.position)? as usize,
        } != req.input.len() + req.generated - 1
        {
            return Err("Private speculative position mismatch".into());
        }
        req.mtp.committed_tokens = req.generated;
        Ok(committed)
    }
    fn finish_verified_round(
        &mut self,
        req: &mut RequestState,
        round: CommittedRound,
        restored: bool,
    ) -> Result<Vec<u32>> {
        self.restore_verified_cursor(req, &round, restored)?;
        let spec = self.manifest.mtp.clone().ok_or("Missing MTP adapter")?;
        if self.manifest.packet_table().is_some() {
            let committed = (0, round);
            self.warm_committed_batch(&mut [req], std::slice::from_ref(&committed))?;
            return self.finish_warmed_commit(req, committed.1, None);
        }
        let at = Instant::now();
        self.mtp_warm(&spec, &round.tokens, &|| false, ExecutionPhase::Decode)?;
        req.mtp.refresh_s += at.elapsed().as_secs_f64();
        self.finish_warmed_commit(req, round, None)
    }
    pub(super) fn commit_verified_round(
        &mut self,
        req: &mut RequestState,
        round: PreparedRound,
    ) -> Result<Vec<u32>> {
        let shortlists = if round.host_sampling
            && supports_gpu_shortlist(req)
            && let Some(batch) = self
                .manifest
                .sampling
                .as_ref()
                .and_then(|s| s.batch.as_ref())
                .cloned()
            && round.plan.tokens <= batch.capacity
            && let Some(spec) = self.manifest.mtp.as_ref()
        {
            let verify_logits = spec.verification_logits.clone();
            let mut history = req.history.clone();
            history.extend_from_slice(&round.drafts);
            let base_len = req.history.len();
            let rows_spec: Vec<_> = (0..round.plan.tokens)
                .map(|offset| SamplingRow {
                    source: (&verify_logits, req.slot, offset),
                    history: &history[..base_len + offset],
                    options: &req.sampling,
                    step: req.generated + offset,
                    mask: None,
                })
                .collect();
            self.gpu_sampling_shortlists(&batch, &rows_spec)
                .ok()
                .and_then(|dists| {
                    (dists.len() == round.plan.tokens && dists.iter().all(Option::is_some))
                        .then(|| dists.into_iter().map(Option::unwrap).collect())
                })
        } else {
            None
        };
        let committed = self.sample_verified_round(req, round, None, shortlists)?;
        let deferred = self.deferred_verification() || self.manifest.packet_table().is_some();
        if deferred {
            let spec = self.manifest.mtp.as_ref().ok_or("Missing MTP adapter")?;
            self.execution.upload_sequence_ids(
                req.slot,
                &spec.accepted_inputs,
                &[committed.tokens.len() as u32],
            )?;
            self.commit_spec_packet(&[BatchSegment {
                slot: req.slot,
                tokens: committed.plan.tokens,
            }])?;
        }
        self.finish_verified_round(req, committed, deferred)
    }
}

#[cfg(test)]
#[path = "tests/mtp_graph.rs"]
mod graph_tests;

#[cfg(test)]
#[path = "tests/verification.rs"]
mod verification_tests;

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    #[ignore = "Requires real MTP model and exclusive GPU experiment lock"]
    fn validate_flash_warm_input_ownership() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            model: std::path::PathBuf,
            cases: Vec<GenerationInput>,
            cuda_graph: String,
        }
        let fixture: Fixture = crate::model::read(&std::path::PathBuf::from(
            std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
        ))
        .unwrap();
        let mut model = ModelRuntime::load_with_options(
            &fixture.model,
            LoadOptions {
                cuda_graph: fixture.cuda_graph.parse().unwrap(),
                prefix_cache_bytes: 0,
                mtp_drafts: Some(3),
                ..Default::default()
            },
        )
        .unwrap();
        let spec = model.manifest.mtp.clone().unwrap();
        let mut requests = Vec::new();
        let mut committed = Vec::new();
        for (i, input) in fixture.cases.into_iter().take(2).enumerate() {
            let mut req = model.start_request(input, &|| false).unwrap();
            while req.prefilling {
                model
                    .with_request(&mut req, |m, r| {
                        m.advance_prefill(r, r.input.len().min(4096), false)
                    })
                    .unwrap();
            }
            let round = model
                .with_request(&mut req, |m, r| {
                    let Preparation::Round(round) = m.prepare_speculative_round(r, 4)? else {
                        return Err("Expected a live speculative round".into());
                    };
                    m.verify_single_round(r, &round)?;
                    let committed = m.sample_verified_round(r, round, None, None)?;
                    m.restore_verified_cursor(r, &committed, false)?;
                    Ok(committed)
                })
                .unwrap();
            committed.push((i, round));
            requests.push(req);
        }
        assert_eq!(requests.len(), 2);
        for req in &mut requests {
            model
                .with_request(req, |m, _| {
                    // A previous request/round may leave any control value.
                    // Mapping must use this owner's newly uploaded warm length.
                    m.upload_ids("MtpLength", &[0])?;
                    m.upload_ids(&spec.input, &[0; 8])
                })
                .unwrap();
        }
        model
            .warm_committed_batch(&mut requests.iter_mut().collect::<Vec<_>>(), &committed)
            .unwrap();
        for (i, round) in &committed {
            model
                .with_request(&mut requests[*i], |m, _| {
                    assert_eq!(m.read_control("MtpLength")? as usize, round.tokens.len());
                    assert_eq!(
                        m.read_controls(&spec.input, round.tokens.len())?,
                        round.tokens
                    );
                    assert_eq!(
                        m.read_control(&spec.position)? as usize,
                        round.position + round.tokens.len()
                    );
                    Ok(())
                })
                .unwrap();
        }
        for req in &mut requests {
            model.finish_request(req, false).unwrap();
        }
    }
    #[test]
    #[ignore = "Requires real MTP model and exclusive GPU experiment lock"]
    fn validate_batched_drafts_and_commits() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            model: std::path::PathBuf,
            output: std::path::PathBuf,
            cases: Vec<GenerationInput>,
            cuda_graph: String,
        }
        let fixture: Fixture = crate::model::read(&std::path::PathBuf::from(
            std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
        ))
        .unwrap();
        assert!(!fixture.output.exists());
        let mut model = ModelRuntime::load_with_options(
            &fixture.model,
            LoadOptions {
                cuda_graph: fixture.cuda_graph.parse().unwrap(),
                prefix_cache_bytes: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let spec = model.manifest.mtp.clone().unwrap();
        assert!(spec.batch_draft_profiles.last().is_some_and(|&n| n >= 8));
        assert!(spec.batch_commit);
        assert!(spec.batch_warm);
        let options = scheduler::Options {
            target_tpot_ms: 1000.,
            memory_reserve_bytes: 0,
            ..Default::default()
        };
        let source = &fixture.cases[0];
        let input = |lane: usize| {
            let mut tokens = source.input_tokens.clone();
            tokens.extend([32, 32 + lane as u32]);
            GenerationInput {
                audios: vec![],
                input_tokens: tokens,
                images: source.images.clone(),
                max_new_tokens: 16,
                sampling: source.sampling.clone(),
                prefix_hints: vec![],
            }
        };
        let log_probs = |values: &[f32]| {
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let norm = values
                .iter()
                .map(|&x| (x as f64 - max).exp())
                .sum::<f64>()
                .ln()
                + max;
            values.iter().map(|&x| x as f64 - norm).collect::<Vec<_>>()
        };
        let mut rows = vec![];
        for count in [2, 3, 4, 8] {
            let mut baselines = vec![];
            let mut candidates = vec![];
            for lane in 0..count {
                let mut req = model.start_request(input(lane), &|| false).unwrap();
                while req.prefilling {
                    model.advance_requests(&mut [&mut req], &options).unwrap();
                }
                // Fix the shifted token history independently of a rounded
                // draft selection; compare the whole distribution at each step.
                let mut scores = vec![];
                let mut tokens = vec![];
                for _ in 0..3 {
                    let selected = model
                        .with_request(&mut req, |m, _| {
                            let raw = m
                                .execution
                                .download_bytes(&spec.draft_logits, m.manifest.vocab * 4)?;
                            scores.push(log_probs(&floats(&raw, crate::artifact::Dtype::F32)));
                            Ok(m.read_control(&spec.token)? as u32)
                        })
                        .unwrap();
                    tokens.push(selected);
                    model
                        .with_request(&mut req, |m, _| {
                            m.prepare_program_inputs(&spec.draft_program, &[selected], &[])?;
                            m.launch_rows(&spec.draft_program, 1, ExecutionPhase::Decode)
                        })
                        .unwrap();
                }
                baselines.push(scores);
                candidates.push(tokens);
                model.finish_request(&mut req, false).unwrap();
            }
            let mut requests = vec![];
            for lane in 0..count {
                let mut req = model.start_request(input(lane), &|| false).unwrap();
                while req.prefilling {
                    model.advance_requests(&mut [&mut req], &options).unwrap();
                }
                requests.push(req);
            }
            let mut max_kl = 0f64;
            for depth in 0..3 {
                for (lane, req) in requests.iter_mut().enumerate() {
                    let score = model
                        .with_request(req, |m, _| {
                            let raw = m
                                .execution
                                .download_bytes(&spec.draft_logits, m.manifest.vocab * 4)?;
                            Ok(log_probs(&floats(&raw, crate::artifact::Dtype::F32)))
                        })
                        .unwrap();
                    let baseline = &baselines[lane][depth];
                    let kl: f64 = baseline
                        .iter()
                        .zip(&score)
                        .map(|(b, a)| b.exp() * (b - a))
                        .sum();
                    assert!(kl < 0.05, "draft KL {count}/{lane}/{depth}: {kl}");
                    let token = candidates[lane][depth] as usize;
                    assert!(
                        (baseline[token] - score[token]).abs() < 0.1,
                        "draft selected NLL delta"
                    );
                    max_kl = max_kl.max(kl);
                    model
                        .execution
                        .ensure_sequence_program(req.slot, &spec.draft_program)
                        .unwrap();
                    model
                        .prepare_program_inputs(
                            &spec.draft_program,
                            &[candidates[lane][depth]],
                            &[],
                        )
                        .unwrap();
                }
                let segments: Vec<_> = requests
                    .iter()
                    .map(|r| BatchSegment {
                        slot: r.slot,
                        tokens: 1,
                    })
                    .collect();
                let (plan, bindings) = model
                    .batch_plans
                    .batch_operation(
                        &segments,
                        orinfer_model_sdk::packet::BatchOperation::Draft,
                        true,
                    )
                    .unwrap();
                model
                    .upload_spec_bindings(
                        &segments,
                        orinfer_model_sdk::packet::BatchOperation::Draft,
                        std::rc::Rc::new(bindings),
                    )
                    .unwrap();
                model
                    .execution
                    .execute_batch_operation(
                        orinfer_model_sdk::packet::BatchOperation::Draft,
                        segments.iter().map(|s| (s.slot, s.tokens)).collect(),
                        &plan,
                        true,
                        true,
                    )
                    .unwrap();
            }
            for req in &mut requests {
                model.finish_request(req, false).unwrap();
            }
            // Exercise complete native rounds with unequal histories, changing
            // membership and tail fallback, then cancellation/arena reuse.
            let mut outputs = vec![vec![]; count];
            requests.clear();
            for (lane, output) in outputs.iter_mut().enumerate() {
                let mut req = model.start_request(input(lane), &|| false).unwrap();
                while req.prefilling {
                    for step in model.advance_requests(&mut [&mut req], &options).unwrap() {
                        output.extend(step.tokens);
                    }
                }
                requests.push(req);
            }
            let at = Instant::now();
            for _ in 0..3 {
                let selected: Vec<_> = requests
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.limit - r.generated >= 4)
                    .map(|(i, _)| (i, 4))
                    .collect();
                assert_eq!(selected.len(), count);
                let mut active: Vec<_> = requests.iter_mut().collect();
                let mut steps = vec![];
                model
                    .speculative_batch_step(&mut active, &selected, &mut steps)
                    .unwrap();
                for step in steps {
                    outputs[step.request].extend(step.tokens);
                }
            }
            let round_s = at.elapsed().as_secs_f64();
            while requests.iter().any(|r| !r.is_finished()) {
                let mut active: Vec<_> = requests.iter_mut().collect();
                for step in model.advance_requests(&mut active, &options).unwrap() {
                    outputs[step.request].extend(step.tokens);
                }
            }
            for (lane, req) in requests.iter_mut().enumerate() {
                assert_eq!(req.generated, outputs[lane].len());
                model
                    .with_request(req, |m, r| {
                        assert_eq!(
                            m.read_control(&m.manifest.position)? as usize,
                            r.input.len() + r.generated - 1
                        );
                        Ok(())
                    })
                    .unwrap();
                model.finish_request(req, false).unwrap();
            }
            model.execution.reclaim_idle_state().unwrap();
            assert_eq!(model.execution.resident_kv_bytes(), 0);
            rows.push(serde_json::json!({"batch":count,"draft_max_kl":max_kl,"three_rounds_s":round_s,"outputs":outputs,"position_and_cleanup_passed":true}));
            std::fs::write(&fixture.output, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
        }
        let mut peers = vec![];
        for lane in 0..2 {
            let mut req = model.start_request(input(lane), &|| false).unwrap();
            while req.prefilling {
                model.advance_requests(&mut [&mut req], &options).unwrap();
            }
            peers.push(req);
        }
        peers[0]
            .decoder
            .fail("Injected request constraint failure".into());
        let before = peers[1].generated;
        let mut output = vec![];
        model
            .speculative_batch_step(
                &mut peers.iter_mut().collect::<Vec<_>>(),
                &[(0, 4), (1, 4)],
                &mut output,
            )
            .unwrap();
        assert!(output.iter().any(|o| o.request == 0 && o.tokens.is_empty()));
        assert!(peers[1].failure().is_none() && peers[1].generated > before);
        for req in &mut peers {
            model.finish_request(req, false).unwrap();
        }
    }
}
