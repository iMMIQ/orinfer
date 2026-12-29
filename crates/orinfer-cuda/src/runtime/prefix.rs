use super::*;
use crate::backend::snapshot::Range;
use crate::prefix::{Admission, Entry, Media, hash_floats};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct Context {
    parent: Option<(bool, u64)>,
    private_checkpoint_bytes: usize,
    pub statistics: crate::prefix::Statistics,
}

impl Context {
    pub(super) fn device_parent(&self) -> Option<u64> {
        self.parent.and_then(|(host, id)| (!host).then_some(id))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Checkpoint {
    Reusable,
    Intermediate,
    Decoded,
}

impl Checkpoint {
    pub(super) fn prefill(position: usize, end: usize, matched: usize) -> Self {
        if position == matched || end - position <= 8 {
            Self::Reusable
        } else {
            Self::Intermediate
        }
    }

    fn allows_eviction(self, adjacent: bool) -> bool {
        self == Self::Reusable && !adjacent
    }

    fn admits_device(self, admission: &Admission, adjacent: bool, headroom: bool) -> bool {
        match admission {
            Admission::Ready => headroom || self.allows_eviction(adjacent),
            Admission::Reclaim => self.allows_eviction(adjacent),
            Admission::TooLarge => false,
        }
    }
}

fn checkpoint_headroom(private_bytes: usize, projected_bytes: usize, budget: usize) -> bool {
    // Reserve half the cache for reusable endpoints when private state is costly.
    private_bytes <= budget / 32 || projected_bytes <= budget / 2
}

impl ModelRuntime {
    pub(crate) fn prefix_media(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
        audios: &[crate::audio::AudioInput],
    ) -> Result<Media> {
        let mut media = Media::images(input, images, self.manifest.vision.as_ref())?.0;
        let mut cursor = 0;
        for audio in audios {
            let a = self
                .manifest
                .audio
                .as_ref()
                .ok_or("Model has no audio adapter")?;
            let features = audio.features()?;
            let start = input
                .iter()
                .skip(cursor)
                .position(|&t| t == a.token_id)
                .map(|i| i + cursor)
                .ok_or("Missing audio marker")?;
            let mut hash = Sha256::new();
            hash.update((audio.frames as u64).to_le_bytes());
            hash_floats(&mut hash, &audio.mel);
            media.push((start, hash.finalize().into()));
            cursor = start
                .checked_add(features)
                .filter(|&n| n <= input.len())
                .ok_or("Audio span outside prompt")?;
        }
        media.sort_by_key(|item| item.0);
        Ok(Media(media))
    }
    pub fn prefix_match_tokens(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<usize> {
        self.prefix_match_cost(input, images)
            .map(|(tokens, _)| tokens)
    }
    pub(crate) fn prefix_match_cost(
        &self,
        input: &[u32],
        images: &[crate::vision::ImageInput],
    ) -> Result<(usize, usize)> {
        if !self.prefix_enabled() {
            return Ok((0, 0));
        }
        let media = self.prefix_media(input, images, &[])?;
        Ok(self.prefix_match_media(input, &media))
    }
    pub(super) fn prefix_match_media(&self, input: &[u32], media: &Media) -> (usize, usize) {
        if !self.prefix_enabled() {
            return (0, 0);
        }
        self.prefix_hit(input, media)
            .map(|(host, id)| {
                if host {
                    let e = &self.prefix_cache.host.entries[&id];
                    (e.tokens.len(), e.bytes)
                } else {
                    let e = &self.prefix_cache.device.entries[&id];
                    (e.tokens.len(), e.bytes)
                }
            })
            .unwrap_or((0, 0))
    }
    pub fn prefix_enabled(&self) -> bool {
        self.prefix_cache.enabled()
    }
    fn prefix_hit_for(
        &self,
        input: &[u32],
        media: &Media,
        require_mtp: bool,
    ) -> Option<(bool, u64)> {
        self.prefix_cache.matched(
            input,
            media,
            |e| {
                (!require_mtp || e.mtp_warmed)
                    .then(|| {
                        self.prefill_costs
                            .score(e.tokens.len(), input.len(), e.bytes)
                    })
                    .flatten()
            },
            |e| {
                (!require_mtp || e.mtp_warmed)
                    .then(|| {
                        self.prefill_costs
                            .score(e.tokens.len(), input.len(), e.bytes)
                    })
                    .flatten()
            },
        )
    }
    fn prefix_hit(&self, input: &[u32], media: &Media) -> Option<(bool, u64)> {
        self.prefix_hit_for(input, media, false)
    }
    pub(super) fn restore_prefix(
        &mut self,
        input: &[u32],
        media: &Media,
        require_mtp: bool,
        context: &mut Context,
    ) -> Result<(usize, super::speculation::PrefillWarm, bool)> {
        context.statistics = crate::prefix::Statistics::default();
        context.parent = None;
        self.execution.collect_snapshots()?;
        let at = Instant::now();
        let hit = self.prefix_hit_for(input, media, require_mtp);
        let device_match = self
            .prefix_cache
            .device
            .match_prefix_by(input, media, |_| None)
            .matched_tokens;
        let host_match = self
            .prefix_cache
            .host
            .match_prefix_by(input, media, |_| None)
            .matched_tokens;
        context.statistics.matched_tokens = device_match.max(host_match);
        context.statistics.lookup_s = at.elapsed().as_secs_f64();
        let Some((host, id)) = hit else {
            return Ok((0, super::speculation::PrefillWarm::default(), true));
        };
        let at = Instant::now();
        let (tokens, warm, bytes, mtp_warmed) = if host {
            let e = self.prefix_cache.host.touch(id);
            self.execution.restore_host_snapshot(&e.snapshot)?;
            context.statistics.host_hits += 1;
            (e.tokens.len(), e.warm_tokens, e.bytes, e.mtp_warmed)
        } else {
            let e = self.prefix_cache.device.touch(id);
            self.execution.restore_snapshot(&e.snapshot)?;
            (e.tokens.len(), e.warm_tokens, e.bytes, e.mtp_warmed)
        };
        context.parent = Some((host, id));
        context.statistics.cached_tokens = tokens;
        context.statistics.restore_s = at.elapsed().as_secs_f64();
        self.prefill_costs
            .observe_restore(bytes, context.statistics.restore_s);
        Ok((
            tokens,
            super::speculation::PrefillWarm {
                tokens: warm,
                seconds: 0.0,
            },
            mtp_warmed,
        ))
    }
    pub(super) fn admit_prefix_checkpoint(
        &self,
        prefix: usize,
        end: usize,
        start: usize,
        checkpoints: &BTreeSet<usize>,
        reused: bool,
    ) -> Result<bool> {
        let bytes = self.prefix_ranges(prefix)?.values().map(|r| r.bytes).sum();
        Ok(bytes
            <= self
                .prefix_cache
                .device
                .budget
                .max(self.prefix_cache.host.budget)
            && self
                .prefill_costs
                .admit_with_reuse(prefix, end, bytes, start, checkpoints, reused))
    }
    pub(super) fn prefix_ranges(&self, tokens: usize) -> Result<BTreeMap<String, Range>> {
        self.prefix_ranges_for(tokens, true)
    }
    pub(super) fn prefix_ranges_for(
        &self,
        tokens: usize,
        include_mtp: bool,
    ) -> Result<BTreeMap<String, Range>> {
        let m = &self.manifest;
        let mut names: BTreeSet<String> = m.reset_buffers.iter().cloned().collect();
        names.extend([
            m.position.clone(),
            m.token.clone(),
            m.status.clone(),
            m.logits.clone(),
        ]);
        let mut mtp_kv = BTreeSet::new();
        if let Some(kv) = &m.kv_cache {
            for g in kv.growth.values().filter(|g| g.position != m.position) {
                mtp_kv.extend(g.buffers.iter().cloned());
            }
        }
        let mtp_enabled = include_mtp && m.mtp.is_some();
        if let Some(spec) = &m.mtp {
            names.insert(spec.target_length.clone());
            if include_mtp {
                names.insert(spec.position.clone());
                if let Some(ring) = &spec.hidden_ring {
                    names.insert(ring.clone());
                }
            }
            if let Some(kv) = &m.kv_cache {
                for growth in kv.growth.values().filter(|g| g.position == spec.position) {
                    mtp_kv.extend(growth.buffers.iter().cloned());
                }
            }
        }
        let mut ranges = BTreeMap::new();
        for name in names {
            if !mtp_enabled && mtp_kv.contains(&name) {
                continue;
            }
            if !include_mtp
                && m.mtp
                    .as_ref()
                    .is_some_and(|s| name == s.position || s.hidden_ring.as_ref() == Some(&name))
            {
                continue;
            }
            let b = m
                .buffers
                .iter()
                .find(|b| b.name == name)
                .ok_or("Missing prefix state buffer")?;
            let range = if let Some(stride) = m.kv_cache.as_ref().and_then(|k| k.buffers.get(&name))
            {
                let count = if mtp_kv.contains(&name) {
                    tokens - 1
                } else {
                    tokens
                };
                let divisor = m
                    .kv_cache
                    .as_ref()
                    .and_then(|k| k.prefix_divisors.get(&name))
                    .copied()
                    .unwrap_or(1);
                Range {
                    offset: 0,
                    bytes: (count / divisor * divisor)
                        .checked_mul(*stride)
                        .ok_or("Prefix KV extent overflow")?,
                }
            } else if m.mtp.as_ref().and_then(|s| s.hidden_ring.as_ref()) == Some(&name) {
                // A warmed checkpoint only needs h[P-1] for the next bridge.
                let rows = b.shape[0];
                let row = b.bytes()? / rows;
                Range {
                    offset: (tokens - 1) % rows * row,
                    bytes: row,
                }
            } else if name == "MtpCondition" && b.shape.len() == 2 && b.shape[0] > 1 {
                // Only row 0 of MtpCondition carries the bridged draft residual across steps.
                let row = b.bytes()? / b.shape[0];
                Range {
                    offset: 0,
                    bytes: row,
                }
            } else {
                Range {
                    offset: 0,
                    bytes: b.bytes()?,
                }
            };
            ranges.insert(name, range);
        }
        Ok(ranges)
    }
    pub(super) fn should_store_decoded_prefix(&self, context: &Context) -> bool {
        let device = &self.prefix_cache.device;
        let projected = device
            .bytes
            .saturating_add(context.private_checkpoint_bytes);
        self.prefix_enabled()
            && (self.prefix_cache.host.budget != 0
                || (projected <= device.budget
                    && checkpoint_headroom(
                        context.private_checkpoint_bytes,
                        projected,
                        device.budget,
                    )))
    }
    #[cfg(test)]
    pub(super) fn store_prefix(
        &mut self,
        input: &[u32],
        media: &Media,
        warm_tokens: usize,
        checkpoint: Checkpoint,
        context: &mut Context,
    ) -> Result<()> {
        self.store_prefix_with_mtp(input, media, warm_tokens, true, checkpoint, context)
    }
    pub(super) fn store_prefix_with_mtp(
        &mut self,
        input: &[u32],
        media: &Media,
        warm_tokens: usize,
        mtp_warmed: bool,
        checkpoint: Checkpoint,
        context: &mut Context,
    ) -> Result<()> {
        let at = Instant::now();
        let logits_valid = checkpoint != Checkpoint::Decoded;
        let include_mtp = mtp_warmed || self.manifest.mtp.is_none();
        if self.prefix_enabled()
            && include_mtp
            && self.manifest.mtp.is_some()
            && (input.is_empty() || warm_tokens != input.len() - 1)
        {
            return Err("Prefix checkpoint must retain exactly P-1 MTP inputs".into());
        }
        let same = self.prefix_cache.device.entries.values().any(|e| {
            e.tokens == input
                && e.media.common_tokens(media, input.len()) == input.len()
                && (!logits_valid || e.logits_valid)
                && (!include_mtp || e.mtp_warmed)
        }) || self.prefix_cache.host.entries.values().any(|e| {
            e.tokens == input
                && e.media.common_tokens(media, input.len()) == input.len()
                && (!logits_valid || e.logits_valid)
                && (!include_mtp || e.mtp_warmed)
        });
        if self.prefix_enabled()
            && !same
            && self
                .manifest
                .kv_cache
                .as_ref()
                .is_some_and(|k| k.direct_prefill)
            && self
                .manifest
                .mtp
                .as_ref()
                .is_none_or(|s| s.hidden_ring.is_some())
        {
            let ranges = self.prefix_ranges_for(input.len(), include_mtp)?;
            let minimum = ranges.values().try_fold(0usize, |n, r| {
                n.checked_add(r.bytes).ok_or("Prefix size overflow")
            })?;
            if minimum
                > self
                    .prefix_cache
                    .device
                    .budget
                    .max(self.prefix_cache.host.budget)
            {
                context.statistics.store_s += at.elapsed().as_secs_f64();
                self.update_prefix_usage(context);
                return Ok(());
            }
            let kv_names: BTreeSet<_> = self
                .manifest
                .kv_cache
                .as_ref()
                .map(|k| k.buffers.keys().cloned().collect())
                .unwrap_or_default();
            // Non-KV ranges always need a private bank. The lower bound
            // lets a finished request release its arena without warming the
            // draft just to decline a speculative snapshot.
            context.private_checkpoint_bytes = ranges
                .iter()
                .filter(|(name, _)| !kv_names.contains(*name))
                .try_fold(0usize, |bytes, (_, range)| {
                    bytes
                        .checked_add(range.bytes)
                        .ok_or("Prefix state size overflow")
                })?;
            let parent = context
                .device_parent()
                .and_then(|id| self.prefix_cache.device.entries.get(&id))
                .filter(|e| {
                    input.starts_with(&e.tokens)
                        && e.media.common_tokens(media, e.tokens.len()) == e.tokens.len()
                });
            let adjacent = parent.is_some_and(|e| {
                e.logits_valid && e.tokens.len() < input.len() && input.len() - e.tokens.len() <= 8
            });
            let plan =
                self.execution
                    .plan_snapshot(ranges, &kv_names, parent.map(|e| &e.snapshot))?;
            let device = &self.prefix_cache.device;
            let headroom = checkpoint_headroom(
                context.private_checkpoint_bytes,
                device
                    .resident_with(Some(&plan))
                    .saturating_add(plan.new_bytes),
                device.budget,
            );
            let mut admission = device.admission(&plan, plan.new_bytes);
            if !checkpoint.admits_device(&admission, adjacent, headroom) {
                // Keep the nearby device parent for subsequent tokens and for
                // the request's reservation when the final snapshot is redundant.
                if !adjacent {
                    self.store_host_prefix(
                        input,
                        media,
                        warm_tokens,
                        logits_valid,
                        include_mtp,
                        &plan,
                        context,
                    )?;
                }
                context.statistics.store_s += at.elapsed().as_secs_f64();
                self.update_prefix_usage(context);
                return Ok(());
            }
            let allow_evict = checkpoint.allows_eviction(adjacent);
            // Reclaim before allocating so capture itself respects the budget,
            // including shared blocks pinned by the pending checkpoint. Defer
            // releasing evicted snapshots into snapshot_recycling so matching
            // cuMemAlloc slabs are reused in-place without nvmap free+alloc.
            let mut recycled = Vec::new();
            while admission != Admission::Ready {
                if !(allow_evict
                    && self.evict_prefix_deferred(Some(context), true, &mut recycled)?)
                {
                    drop(recycled);
                    let _ = self.execution.collect_snapshots();
                    return Err("Prefix budget planning failure".into());
                }
                admission = self.prefix_cache.device.admission(&plan, plan.new_bytes);
            }
            let snapshot = loop {
                if let Some(s) = self.execution.snapshot_recycling(&plan, &mut recycled)? {
                    break Some(s);
                }
                if !(allow_evict
                    && self.evict_prefix_deferred(Some(context), true, &mut recycled)?)
                {
                    break None;
                }
            };
            drop(recycled);
            self.execution.collect_snapshots()?;
            if let Some(snapshot) = snapshot {
                let fitting = self.prefix_cache.device.admission(&snapshot, 0);
                if fitting == Admission::Ready || (fitting == Admission::Reclaim && allow_evict) {
                    while self.prefix_cache.device.admission(&snapshot, 0) != Admission::Ready {
                        if !(allow_evict && self.evict_prefix(Some(context))?) {
                            return Err("Prefix budget accounting failure".into());
                        }
                    }
                    // Upgrade a head-less or target-only endpoint, rather than keeping two states.
                    let obsolete: Vec<_> = self
                        .prefix_cache
                        .device
                        .entries
                        .iter()
                        .filter(|(_, e)| {
                            e.tokens == input
                                && e.media.common_tokens(media, input.len()) == input.len()
                        })
                        .map(|(&id, _)| id)
                        .collect();
                    for id in obsolete {
                        let e = self.prefix_cache.device.remove(id).expect("known endpoint");
                        self.execution.release_snapshot(e.snapshot)?;
                    }
                    let bytes = snapshot.bytes;
                    self.remove_host_endpoint(input, media);
                    let id = self.prefix_cache.device.insert(
                        Entry::new(
                            input.to_vec(),
                            media.clone(),
                            snapshot,
                            bytes,
                            warm_tokens,
                            logits_valid,
                        )
                        .with_mtp_warmed(include_mtp),
                    );
                    context.parent = Some((false, id));
                    context.statistics.checkpoints_stored += 1;
                    self.prefill_costs.observe_store(at.elapsed().as_secs_f64());
                } else {
                    self.execution.release_snapshot(snapshot)?;
                    if !adjacent {
                        self.store_host_prefix(
                            input,
                            media,
                            warm_tokens,
                            logits_valid,
                            include_mtp,
                            &plan,
                            context,
                        )?;
                    }
                }
            } else if !adjacent {
                self.store_host_prefix(
                    input,
                    media,
                    warm_tokens,
                    logits_valid,
                    include_mtp,
                    &plan,
                    context,
                )?;
            }
        }
        context.statistics.store_s += at.elapsed().as_secs_f64();
        self.update_prefix_usage(context);
        Ok(())
    }
    fn active_device_lineage(&self) -> std::collections::HashSet<u64> {
        let mut active = std::collections::HashSet::new();
        for request in self.reserved_requests.values() {
            if let Some(id) = request.prompt_prefix {
                self.prefix_cache.device.ancestor_ids(id, &mut active);
            }
        }
        active
    }
    fn host_dominates(
        &self,
        tokens: &[u32],
        media: &Media,
        logits_valid: bool,
        mtp_warmed: bool,
    ) -> bool {
        host_cache_dominates(
            &self.prefix_cache.host,
            tokens,
            media,
            logits_valid,
            mtp_warmed,
        )
    }
    fn reserve_host_prefix(
        &mut self,
        banks: BTreeMap<u64, usize>,
        extra: usize,
        metadata: usize,
        context: Option<&mut Context>,
    ) -> Option<Vec<std::rc::Rc<crate::backend::kv::host::HostBank>>> {
        let extra = extra.checked_add(metadata)?;
        let plan = crate::backend::kv::host::Budget(banks);
        let evicted = match self.prefix_cache.host.reclaim_for(&plan, extra) {
            crate::prefix::Reclaim::Ready(evicted) => evicted,
            crate::prefix::Reclaim::TooLarge => return None,
        };
        let count = evicted.len();
        if count > 0 {
            self.host_prefix_evictions_total =
                self.host_prefix_evictions_total.saturating_add(count);
            if let Some(ctx) = context {
                ctx.statistics.host_evictions += count;
            } else {
                self.cache_reclamation.host += count;
            }
        }
        Some(retain_shared_host_banks(evicted, &plan.0))
    }
    fn host_metadata(tokens: usize, banks: usize) -> Result<usize> {
        tokens
            .checked_mul(16)
            .and_then(|n| banks.checked_mul(1024).and_then(|b| n.checked_add(b)))
            .and_then(|n| n.checked_add(8192))
            .ok_or_else(|| "Host cache metadata overflow".into())
    }
    #[allow(clippy::too_many_arguments)]
    fn store_host_prefix(
        &mut self,
        input: &[u32],
        media: &Media,
        warm: usize,
        logits: bool,
        mtp_warmed: bool,
        plan: &crate::backend::snapshot::Plan,
        context: &mut Context,
    ) -> Result<()> {
        if self.prefix_cache.host.budget == 0 {
            return Ok(());
        }
        let parent = context
            .parent
            .filter(|(host, _)| *host)
            .and_then(|(_, id)| self.prefix_cache.host.entries.get(&id))
            .filter(|e| {
                input.starts_with(&e.tokens)
                    && e.media.common_tokens(media, e.tokens.len()) == e.tokens.len()
            })
            .map(|e| &e.snapshot);
        let plan = plan.for_host_parent(parent)?;
        let banks = plan.host_banks();
        let metadata =
            Self::host_metadata(input.len(), banks.len().max(self.manifest.buffers.len()))?;
        let Some(retained) =
            self.reserve_host_prefix(banks, plan.new_bytes, metadata, Some(context))
        else {
            return Ok(());
        };
        let mut snapshot = self
            .execution
            .host_snapshot(&plan, &mut self.host_kv_pool)?;
        drop(retained);
        snapshot.metadata_bytes = metadata;
        let bytes = snapshot.bytes;
        self.remove_host_endpoint(input, media);
        let id = self.prefix_cache.host.insert(
            Entry::new(input.to_vec(), media.clone(), snapshot, bytes, warm, logits)
                .with_mtp_warmed(mtp_warmed),
        );
        context.parent = Some((true, id));
        context.statistics.host_stores += 1;
        context.statistics.checkpoints_stored += 1;
        Ok(())
    }
    fn remove_host_endpoint(&mut self, input: &[u32], media: &Media) {
        for id in self.prefix_cache.host.exact_matches(input, media) {
            self.prefix_cache.host.remove(id);
        }
    }
    pub(super) fn evict_prefix(&mut self, context: Option<&mut Context>) -> Result<bool> {
        let mut recycled = Vec::new();
        let evicted = self.evict_prefix_deferred(context, true, &mut recycled)?;
        for source in recycled {
            self.execution.release_snapshot(source)?;
        }
        Ok(evicted)
    }
    pub(super) fn evict_prefix_for_pressure(&mut self, allow_offload: bool) -> Result<bool> {
        let mut recycled = Vec::new();
        let evicted = self.evict_prefix_deferred(None, allow_offload, &mut recycled)?;
        for source in recycled {
            self.execution.release_snapshot(source)?;
        }
        Ok(evicted)
    }
    pub(super) fn evict_host_one_for_pressure(&mut self) -> bool {
        if self.prefix_cache.host.evict_one().is_some() {
            self.host_prefix_evictions_total = self.host_prefix_evictions_total.saturating_add(1);
            self.cache_reclamation.host += 1;
            true
        } else {
            false
        }
    }
    pub(super) fn clear_prefix_cache(&mut self) -> Result<()> {
        for snapshot in self.prefix_cache.device.clear() {
            self.execution.release_snapshot(snapshot)?;
        }
        let _ = self.prefix_cache.host.clear();
        self.cache_reclamation = Default::default();
        self.execution.collect_snapshots()
    }
    fn evict_prefix_deferred(
        &mut self,
        mut context: Option<&mut Context>,
        allow_offload: bool,
        recycled: &mut Vec<crate::backend::snapshot::Snapshot>,
    ) -> Result<bool> {
        let active = self.active_device_lineage();
        let Some(id) = (if context.is_some() {
            self.prefix_cache
                .device
                .victim_for_capture(|id| active.contains(&id))
        } else {
            self.prefix_cache
                .device
                .victim_except_with_active(None, |id| active.contains(&id))
        }) else {
            return Ok(false);
        };
        let mut host_snapshot = None;
        if allow_offload && self.prefix_cache.host.budget > 0 {
            let entry = &self.prefix_cache.device.entries[&id];
            if !self.host_dominates(
                &entry.tokens,
                &entry.media,
                entry.logits_valid,
                entry.mtp_warmed,
            ) {
                let banks = entry.snapshot.host_banks();
                let metadata = Self::host_metadata(
                    entry.tokens.len(),
                    banks.len().max(self.manifest.buffers.len()),
                )?;
                if let Some(retained) =
                    self.reserve_host_prefix(banks, 0, metadata, context.as_deref_mut())
                {
                    let entry = &self.prefix_cache.device.entries[&id];
                    let mut snapshot = self
                        .execution
                        .offload_snapshot(&entry.snapshot, &mut self.host_kv_pool)?;
                    drop(retained);
                    snapshot.metadata_bytes = metadata;
                    host_snapshot = Some(snapshot);
                }
            }
        }
        // Keep the device endpoint indexed until the CPU copy is complete.
        let entry = self
            .prefix_cache
            .device
            .remove(id)
            .ok_or("Missing device prefix")?;
        let source = if let Some(snapshot) = host_snapshot {
            self.remove_host_endpoint(&entry.tokens, &entry.media);
            let (entry, source) = entry.replace_snapshot(snapshot);
            self.prefix_cache.host.insert(entry);
            if let Some(ctx) = context.as_deref_mut() {
                ctx.statistics.host_stores += 1;
            } else {
                self.cache_reclamation.demotions += 1;
            }
            source
        } else {
            entry.snapshot
        };
        recycled.push(source);
        self.prefix_evictions_total = self.prefix_evictions_total.saturating_add(1);
        if let Some(ctx) = context {
            ctx.statistics.evictions += 1;
        } else {
            self.cache_reclamation.device += 1;
        }
        Ok(true)
    }
    pub(super) fn update_prefix_usage(&self, context: &mut Context) {
        self.prefix_cache
            .update_statistics(1, &mut context.statistics);
    }
    #[cfg(test)]
    pub(super) fn store_decoded_prefix(
        &mut self,
        history: &[u32],
        media: &Media,
        cancelled: &impl Fn() -> bool,
        context: &mut Context,
    ) -> Result<()> {
        self.store_decoded_prefix_with_mtp(history, media, cancelled, true, context)
    }
    pub(super) fn store_decoded_prefix_with_mtp(
        &mut self,
        history: &[u32],
        media: &Media,
        cancelled: &impl Fn() -> bool,
        mtp_warmed: bool,
        context: &mut Context,
    ) -> Result<()> {
        let position = self.read_control(&self.manifest.position)? as usize;
        if self.prefix_enabled() && !cancelled() && position != 0 && position <= history.len() {
            let spec = mtp_warmed.then(|| self.manifest.mtp.clone()).flatten();
            let warm = if let Some(s) = &spec {
                // The draft has already consumed the pending token's embedding.
                // Cache only the prefix-consistent P-1 range; preserve the live cursor.
                let old = self.read_control(&s.position)? as usize;
                if old != position {
                    return Err("Decoded MTP cache position mismatch".into());
                }
                self.upload_ids(&s.position, &[(position - 1) as u32])?;
                position - 1
            } else {
                0
            };
            let result = self.store_prefix_with_mtp(
                &history[..position],
                media,
                warm,
                mtp_warmed,
                Checkpoint::Decoded,
                context,
            );
            if let Some(s) = &spec {
                self.upload_ids(&s.position, &[position as u32])?;
            }
            result?;
        }
        self.execution.collect_snapshots()
    }
}

fn host_cache_dominates(
    host: &crate::prefix::Cache<crate::backend::kv::host::HostSnapshot>,
    tokens: &[u32],
    media: &Media,
    logits_valid: bool,
    mtp_warmed: bool,
) -> bool {
    host.exact_matches(tokens, media).into_iter().any(|id| {
        let e = &host.entries[&id];
        (!logits_valid || e.logits_valid) && (!mtp_warmed || e.mtp_warmed)
    })
}

/// Release unrelated evicted CPU banks immediately while keeping any evicted
/// bank shared with `incoming_banks` alive in HostPool until DMA finishes.
fn retain_shared_host_banks(
    evicted: Vec<crate::backend::kv::host::HostSnapshot>,
    incoming_banks: &BTreeMap<u64, usize>,
) -> Vec<std::rc::Rc<crate::backend::kv::host::HostBank>> {
    let mut retained = Vec::new();
    for snapshot in evicted {
        for piece in snapshot.state.into_iter().chain(snapshot.kv) {
            if piece
                .data
                .bank
                .descriptor()
                .is_some_and(|d| incoming_banks.contains_key(&d.id))
            {
                retained.push(piece.data.bank);
            }
        }
    }
    retained
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::requests::{PressureReclaim, max_reclaimable_free, next_pressure_reclaim};

    #[test]
    fn pressure_reclaim_avoids_offload_under_unified_or_host_memory_pressure() {
        // Unified memory (Jetson Orin): both caches free physical RAM; host
        // tier is reclaimed first, then device tier without offloading.
        assert_eq!(max_reclaimable_free(400, 400, 200, 300, true), 900);
        assert_eq!(
            next_pressure_reclaim(400, 400, 700, 3, 2, true),
            Some(PressureReclaim::HostOnly)
        );
        assert_eq!(
            next_pressure_reclaim(400, 400, 700, 3, 0, true),
            Some(PressureReclaim::DeviceNoOffload)
        );
        assert_eq!(next_pressure_reclaim(400, 400, 700, 0, 0, true), None);

        // Discrete GPU: host pressure only reclaims host cache and never
        // discards VRAM; VRAM pressure offloads only when host has headroom.
        assert_eq!(max_reclaimable_free(400, 1000, 200, 300, false), 600);
        assert_eq!(max_reclaimable_free(1000, 400, 200, 300, false), 700);
        assert_eq!(
            next_pressure_reclaim(1000, 400, 700, 3, 2, false),
            Some(PressureReclaim::HostOnly)
        );
        assert_eq!(next_pressure_reclaim(1000, 400, 700, 3, 0, false), None);
        assert_eq!(
            next_pressure_reclaim(400, 1000, 700, 3, 2, false),
            Some(PressureReclaim::DeviceWithOffload)
        );
        assert_eq!(
            next_pressure_reclaim(400, 700, 700, 3, 2, false),
            Some(PressureReclaim::DeviceNoOffload)
        );
        assert_eq!(next_pressure_reclaim(400, 1000, 700, 0, 2, false), None);
    }

    #[test]
    fn host_dominates_prevents_downgrading_complete_host_endpoint() {
        let owner = orinfer_model_sdk::device::DeviceOwner::new(
            orinfer_model_sdk::device::Backend::Cuda,
            0,
        );
        let mut host = crate::prefix::Cache::new(1024);
        let snap = crate::backend::kv::host::HostSnapshot {
            owner,
            state: vec![],
            kv: vec![],
            bytes: 0,
            metadata_id: 2,
            metadata_bytes: 16,
        };
        host.insert(
            Entry::new(vec![1, 2, 3], Media::default(), snap, 0, 2, true).with_mtp_warmed(true),
        );
        assert!(host_cache_dominates(
            &host,
            &[1, 2, 3],
            &Media::default(),
            false,
            false
        ));
        assert!(host_cache_dominates(
            &host,
            &[1, 2, 3],
            &Media::default(),
            true,
            true
        ));
        assert!(!host_cache_dominates(
            &host,
            &[1, 2, 4],
            &Media::default(),
            false,
            false
        ));

        let mut weak_host = crate::prefix::Cache::new(1024);
        let weak_snap = crate::backend::kv::host::HostSnapshot {
            owner,
            state: vec![],
            kv: vec![],
            bytes: 0,
            metadata_id: 4,
            metadata_bytes: 16,
        };
        weak_host.insert(
            Entry::new(vec![1, 2, 3], Media::default(), weak_snap, 0, 2, false)
                .with_mtp_warmed(false),
        );
        assert!(!host_cache_dominates(
            &weak_host,
            &[1, 2, 3],
            &Media::default(),
            true,
            false
        ));
        assert!(!host_cache_dominates(
            &weak_host,
            &[1, 2, 3],
            &Media::default(),
            false,
            true
        ));
    }

    #[test]
    fn retained_shared_host_banks_avoid_redownload_after_fallback_eviction() {
        let owner = orinfer_model_sdk::device::DeviceOwner::new(
            orinfer_model_sdk::device::Backend::Cuda,
            0,
        );
        let mut pool = crate::backend::kv::host::HostPool::default();
        let shared_alloc = std::rc::Rc::new(crate::backend::snapshot::Allocation {
            owner,
            id: 20,
            address: 0,
            bytes: 64,
            used: 64,
            handle: Some(1),
            native: None,
        });
        let private_alloc = std::rc::Rc::new(crate::backend::snapshot::Allocation {
            owner,
            id: 22,
            address: 0,
            bytes: 32,
            used: 32,
            handle: None,
            native: None,
        });
        let snap = pool
            .capture(
                &crate::backend::snapshot::Snapshot {
                    owner,
                    bytes: 96,
                    state: vec![crate::backend::snapshot::Piece {
                        allocation: private_alloc,
                        name: "state".into(),
                        range: Range {
                            offset: 0,
                            bytes: 32,
                        },
                        source: 0,
                    }],
                    kv: vec![crate::backend::snapshot::Piece {
                        allocation: shared_alloc,
                        name: "kv".into(),
                        range: Range {
                            offset: 0,
                            bytes: 64,
                        },
                        source: 0,
                    }],
                },
                |regions, output| {
                    for (_, _, dest, bytes) in regions {
                        output[*dest..dest + bytes].fill(7);
                    }
                    Ok(())
                },
            )
            .unwrap();
        let shared_bank_ptr = std::rc::Rc::clone(&snap.kv[0].data.bank);
        let private_bank_weak = std::rc::Rc::downgrade(&snap.state[0].data.bank);

        let incoming_banks = BTreeMap::from([(20u64, 64usize)]);
        let retained = retain_shared_host_banks(vec![snap], &incoming_banks);
        assert_eq!(retained.len(), 1);
        assert!(
            private_bank_weak.upgrade().is_none(),
            "unrelated bank must be released immediately"
        );
        // Re-requesting bank 20 from HostPool hits the already-valid CPU bank.
        let reused = pool.bank(20, 64).unwrap();
        assert!(std::rc::Rc::ptr_eq(&reused, &shared_bank_ptr));
        assert!(
            reused
                .missing_regions(vec![(0u8, 0, 0, 64)])
                .unwrap()
                .regions
                .is_empty()
        );
        drop(retained);
    }

    #[test]
    fn costly_checkpoints_leave_room_for_other_requests() {
        let budget = 4 << 30;
        let private = 150 << 20;
        let spare = checkpoint_headroom(private, 1500 << 20, budget);
        let tight = checkpoint_headroom(private, 3500 << 20, budget);
        let small = checkpoint_headroom(18 << 20, 3500 << 20, budget);
        assert!(spare && small && !tight);
        for headroom in [spare, small] {
            assert!(Checkpoint::Reusable.admits_device(&Admission::Ready, true, headroom));
        }
        for admission in [Admission::Ready, Admission::Reclaim] {
            for kind in [Checkpoint::Intermediate, Checkpoint::Decoded] {
                assert!(!kind.admits_device(&admission, false, tight));
            }
            assert!(!Checkpoint::Reusable.admits_device(&admission, true, tight));
            assert!(Checkpoint::Reusable.admits_device(&admission, false, tight));
        }
        assert!(!Checkpoint::Reusable.admits_device(&Admission::Reclaim, true, spare));
        assert!(Checkpoint::prefill(8184, 8192, 0) == Checkpoint::Reusable);
        assert!(Checkpoint::prefill(8183, 8192, 0) == Checkpoint::Intermediate);
        assert!(Checkpoint::prefill(4096, 8192, 4096) == Checkpoint::Reusable);
    }

    #[test]
    fn media_hash_preserves_little_endian_float_bits_and_tails() {
        let values: Vec<_> = (0..1025u32)
            .map(|i| f32::from_bits(i.wrapping_mul(1664525)))
            .chain([0., -0., f32::INFINITY, f32::from_bits(0x7fc00001)])
            .collect();
        for n in [0, 1, 255, 256, 257, 1025, values.len()] {
            let mut expected = Sha256::new();
            for value in &values[..n] {
                expected.update(value.to_bits().to_le_bytes());
            }
            let mut actual = Sha256::new();
            hash_floats(&mut actual, &values[..n]);
            assert_eq!(actual.finalize(), expected.finalize());
        }
    }
}
