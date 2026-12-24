//! A second radix cache for complete CPU state endpoints, under a global budget.
use super::*;
type Hit = (bool, u64);
pub(super) fn min_partial_prefix(reserve: usize) -> usize {
    if reserve >= 64 { 256 } else { 2 }
}

/// Filter caller-supplied prefix hints down to restorable, non-overlapping A2
/// checkpoints that respect the final decoder window and image span boundaries.
pub(super) fn admit_prefix_hints(
    hints: &[usize],
    offset: usize,
    prompt_len: usize,
    keep: usize,
    image_spans: &[std::ops::Range<usize>],
    enabled: bool,
) -> BTreeSet<usize> {
    let mut checkpoints = BTreeSet::new();
    if !enabled || hints.is_empty() {
        return checkpoints;
    }
    let min_partial = min_partial_prefix(keep);
    let max_checkpoint = prompt_len.saturating_sub(keep.max(1));
    if max_checkpoint < min_partial || max_checkpoint <= offset {
        return checkpoints;
    }
    let mut sorted = hints.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    for hint in sorted {
        if hint <= offset || hint < min_partial || hint > max_checkpoint {
            continue;
        }
        if image_spans
            .iter()
            .any(|span| hint > span.start && hint < span.end)
        {
            continue;
        }
        if checkpoints
            .last()
            .is_some_and(|&prev| hint.saturating_sub(prev) < min_partial)
        {
            continue;
        }
        checkpoints.insert(hint);
    }
    checkpoints
}

/// Defer only for a future endpoint this owner can actually publish and the
/// waiting request can restore. A shared BOS alone provides no new work.
#[allow(clippy::too_many_arguments)]
pub(super) fn pending_endpoint(
    offset: usize,
    owner: usize,
    waiting: usize,
    common: usize,
    cached: usize,
    keep: usize,
    complete: bool,
    checkpoints: &BTreeSet<usize>,
) -> bool {
    let next = (offset / 4096 + 1) * 4096;
    [
        (next, false),
        (owner.saturating_sub(keep), false),
        (owner, complete),
    ]
    .into_iter()
    .chain(checkpoints.iter().map(|&end| (end, false)))
    .any(|(end, head)| {
        offset >= cached
            && end > offset
            && end > cached
            && end <= common
            && end <= owner
            && (end < waiting && end <= waiting.saturating_sub(keep) || end == waiting && head)
    })
}
impl Runtime {
    pub(super) fn matched(&self, input: &[u32], media: &Media) -> Option<Hit> {
        matched_tier(&self.cache, input, media, self.final_decoder_window())
    }
    pub(super) fn matched_hint(&self, hint: &scheduler::RequestHint) -> Option<Hit> {
        hint.checkpoint
            .lookup(&self.cache, || self.matched(&hint.tokens, &hint.media))
    }
    pub(super) fn entry(&self, hit: Hit) -> &Entry<Snapshot> {
        if hit.0 {
            &self.cache.host.entries[&hit.1]
        } else {
            &self.cache.device.entries[&hit.1]
        }
    }
    /// Conservative per-rank reservation covers histories, names, pieces, radix
    /// metadata and CPU heads. Payload capacity is accounted separately by bank.
    pub(super) fn host_overhead(&self, tokens: usize, banks: usize) -> Result<usize> {
        let contract = self
            .team
            .model
            .batch
            .as_ref()
            .ok_or("Missing A2 cache contract")?;
        let layouts = contract.state.iter().chain(
            contract
                .decoder_replay
                .iter()
                .flat_map(|r| &r.decoder_state),
        );
        let mut piece_bytes = 0usize;
        for layout in layouts {
            piece_bytes = piece_bytes
                .checked_add(512 + layout.buffer.len() * 2)
                .ok_or("Host metadata size overflow")?;
        }
        piece_bytes
            .checked_mul(banks.checked_add(1).ok_or("Host bank count overflow")?)
            .and_then(|n| tokens.checked_mul(16).and_then(|t| n.checked_add(t)))
            .and_then(|n| n.checked_add(8192))
            .ok_or_else(|| "Host metadata size overflow".into())
    }
    pub(super) fn evict_host_for(&mut self, incoming: &Snapshot) -> Result<Option<Vec<u64>>> {
        let started = Instant::now();
        let Reclaim::Ready(evicted) = self.cache.host.reclaim_for(incoming, 0) else {
            return Ok(None);
        };
        if evicted.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let count = evicted.len();
        let mut immediate = Vec::new();
        let mut deferred = Vec::new();
        for victim in evicted {
            if victim
                .banks
                .keys()
                .any(|bank_id| incoming.banks.contains_key(bank_id))
            {
                deferred.push(victim.id);
            } else {
                immediate.push(victim.id);
            }
        }
        if !immediate.is_empty() {
            self.team.exchange(Command::Evict(immediate))?;
        }
        self.cache_reclamation.host += count;
        self.health.host_prefix_evictions += count;
        self.health.host_evict_max_s = self
            .health
            .host_evict_max_s
            .max(started.elapsed().as_secs_f64());
        Ok(Some(deferred))
    }
    fn active_device_lineage(&self) -> std::collections::HashSet<u64> {
        let mut active = std::collections::HashSet::new();
        for &key in self.active_prefixes.values() {
            self.cache.device.ancestor_ids(key, &mut active);
        }
        active
    }
    /// Exact upper bound on device prefix bytes reclaimable by evicting only
    /// inactive entries (excluding `protected` and every active request's lineage).
    pub(super) fn reclaimable_inactive_device_bytes(&self, protected: Option<u64>) -> usize {
        let active = self.active_device_lineage();
        self.cache
            .device
            .reclaimable_bytes_excluding(|id| Some(id) == protected || active.contains(&id))
    }
    /// Reclaim stale inactive device prefixes directly on device without synchronous
    /// PCIe host offload, protecting active conversation lineages and stopping
    /// once a bounded HBM quantum has been reclaimed to avoid cache overshoot.
    pub(super) fn evict_fast_inactive_except(
        &mut self,
        protected: Option<u64>,
        max_batch: usize,
        target_bytes: usize,
    ) -> Result<bool> {
        self.evict_batch_except(protected, max_batch, target_bytes, false, true)
    }
    fn evict_batch_except(
        &mut self,
        protected: Option<u64>,
        max_batch: usize,
        target_bytes: usize,
        stop_on_offloadable: bool,
        inactive_only: bool,
    ) -> Result<bool> {
        let target = target_bytes.max(64 << 20);
        let active = self.active_device_lineage();
        let before_bytes = self.cache.device.bytes;
        let mut victims = Vec::with_capacity(max_batch.max(1));
        for _ in 0..max_batch.max(1) {
            let Some(key) = (if inactive_only {
                self.cache
                    .device
                    .victim_inactive_except(protected, |id| active.contains(&id))
            } else {
                self.cache
                    .device
                    .victim_except_with_active(protected, |id| active.contains(&id))
            }) else {
                break;
            };
            if stop_on_offloadable && !victims.is_empty() && self.should_offload_entry(key) {
                break;
            }
            let entry = self
                .cache
                .device
                .remove(key)
                .ok_or("Missing device prefix")?;
            victims.push(entry.snapshot.id);
            if before_bytes.saturating_sub(self.cache.device.bytes) >= target {
                break;
            }
        }
        if victims.is_empty() {
            return Ok(false);
        }
        let count = victims.len();
        self.team.exchange(Command::Evict(victims))?;
        self.cache_reclamation.device += count;
        self.health.prefix_evictions += count;
        self.cache
            .update_statistics(self.team.ranks(), &mut self.prefix);
        Ok(true)
    }
    /// Reclaim device prefix entries under HBM pressure. When CPU host offload is
    /// configured (`--kv-offload-mib > 0`), demote restorable victims to host RAM
    /// using a burst-tolerant wall-time budget so multi-entry spills and long
    /// prefixes reach host RAM without stalling active decode cohorts indefinitely.
    pub(super) fn evict_for_pressure(&mut self, protected: Option<u64>) -> Result<bool> {
        self.evict_for_pressure_with_policy(protected, None, false)
    }
    pub(super) fn evict_for_pressure_with_policy(
        &mut self,
        protected_device: Option<u64>,
        protected_host: Option<u64>,
        inactive_only: bool,
    ) -> Result<bool> {
        if self.cache.host.budget == 0 {
            return self.evict_batch_except(protected_device, 16, 64 << 20, false, inactive_only);
        }
        let active = self.active_device_lineage();
        let Some(first_key) = (if inactive_only {
            self.cache
                .device
                .victim_inactive_except(protected_device, |id| active.contains(&id))
        } else {
            self.cache
                .device
                .victim_except_with_active(protected_device, |id| active.contains(&id))
        }) else {
            return Ok(false);
        };
        if self.should_offload_entry(first_key) {
            let now = Instant::now();
            let needs_dma = self.entry_new_host_bytes(first_key) > 0;
            if self.active.is_empty() || !needs_dma || self.pressure_offload_budget.allows(now) {
                let started = Instant::now();
                let (evicted, did_dma) = self.evict_victim_key(first_key, protected_host)?;
                if !self.active.is_empty() && did_dma {
                    self.pressure_offload_budget
                        .record(Instant::now(), started.elapsed().as_secs_f64());
                }
                return Ok(evicted);
            }
            return self.evict_batch_except(protected_device, 16, 64 << 20, false, inactive_only);
        }
        // Batch-evict consecutive non-offloadable entries without discarding
        // offload-eligible entries behind them.
        self.evict_batch_except(protected_device, 16, 64 << 20, true, inactive_only)
    }
    fn entry_new_host_bytes(&self, key: u64) -> usize {
        let Some(entry) = self.cache.device.entries.get(&key) else {
            return 0;
        };
        entry
            .snapshot
            .banks
            .iter()
            .filter(|(bank_id, _)| !self.cache.host.contains_bank(bank_id.saturating_mul(2)))
            .map(|(_, bytes)| *bytes)
            .sum()
    }
    fn should_offload_entry(&self, key: u64) -> bool {
        if self.cache.host.budget == 0 {
            return false;
        }
        let Some(entry) = self.cache.device.entries.get(&key) else {
            return false;
        };
        let min_tokens = min_partial_prefix(self.final_decoder_window());
        entry.tokens.len() >= min_tokens || entry.snapshot.output.is_some()
    }
    pub(super) fn evict_for_incoming(&mut self, incoming: &Snapshot) -> Result<bool> {
        let active = self.active_device_lineage();
        let Some(key) = self.cache.device.victim_for_incoming_with_active(
            None,
            |id| active.contains(&id),
            incoming,
        ) else {
            return Ok(false);
        };
        self.evict_victim_key(key, None).map(|(evicted, _)| evicted)
    }
    fn evict_victim_key(&mut self, key: u64, protected_host: Option<u64>) -> Result<(bool, bool)> {
        let Some(entry) = self.cache.device.entries.get(&key) else {
            return Ok((false, false));
        };
        let dominated_by_host = self
            .cache
            .host
            .exact_matches(&entry.tokens, &entry.media)
            .into_iter()
            .any(|hid| !entry.logits_valid || self.cache.host.entries[&hid].logits_valid);
        let allow_offload = !dominated_by_host && self.should_offload_entry(key);
        let needs_dma = allow_offload && self.entry_new_host_bytes(key) > 0;
        let id = entry.snapshot.id;
        let mut host_snapshot = None;
        let mut did_dma = false;
        let mut deferred_host_evicts = Vec::new();
        if allow_offload {
            let banks = self.team.offload_allocations(id)?;
            let snapshot = Snapshot {
                id,
                host_overhead: self.host_overhead(entry.tokens.len(), banks.len())?,
                banks,
                output: entry.snapshot.output.clone(),
            };
            let evict_started = Instant::now();
            if let Reclaim::Ready(evicted) =
                self.cache
                    .host
                    .reclaim_for_except(&snapshot, 0, protected_host)
            {
                let count = evicted.len();
                let mut immediate = Vec::new();
                for victim in evicted {
                    if victim
                        .banks
                        .keys()
                        .any(|bank_id| snapshot.banks.contains_key(bank_id))
                    {
                        deferred_host_evicts.push(victim.id);
                    } else {
                        immediate.push(victim.id);
                    }
                }
                if !immediate.is_empty() {
                    self.team.exchange(Command::Evict(immediate))?;
                }
                if count > 0 {
                    self.cache_reclamation.host += count;
                    self.health.host_prefix_evictions += count;
                    self.health.host_evict_max_s = self
                        .health
                        .host_evict_max_s
                        .max(evict_started.elapsed().as_secs_f64());
                }
                if self.cache.host.admission(&snapshot, 0) == Admission::Ready {
                    if self.team.try_offload(id)? {
                        host_snapshot = Some(snapshot);
                        did_dma = needs_dma;
                    } else {
                        self.health.prefix_save_skips += 1;
                    }
                }
            }
        }
        if host_snapshot.is_none() {
            deferred_host_evicts.push(id);
        }
        if !deferred_host_evicts.is_empty() {
            self.team.exchange(Command::Evict(deferred_host_evicts))?;
        }
        let entry = self
            .cache
            .device
            .remove(key)
            .ok_or("Missing device prefix")?;
        if let Some(snapshot) = host_snapshot {
            let obsolete: Vec<_> = self
                .cache
                .host
                .exact_matches(&entry.tokens, &entry.media)
                .into_iter()
                .filter_map(|old| self.cache.host.remove(old).map(|e| e.snapshot.id))
                .collect();
            if !obsolete.is_empty() {
                self.team.defer_evict_many(obsolete);
            }
            let (mut entry, _) = entry.replace_snapshot(snapshot);
            let mut allocations = BTreeMap::new();
            entry.snapshot.allocations(&mut allocations);
            entry.bytes = allocations.values().sum();
            self.cache.host.insert(entry);
            self.cache_reclamation.demotions += 1;
        }
        self.cache_reclamation.device += 1;
        self.health.prefix_evictions += 1;
        self.cache
            .update_statistics(self.team.ranks(), &mut self.prefix);
        Ok((true, did_dma))
    }
}
/// Burst-tolerant leaky-bucket limiter for active-serving synchronous host
/// offload. Allows short multi-entry bursts (up to 50 ms) and long-context
/// offloads to reach CPU RAM while capping sustained offload overhead at 15%
/// of wall time (and bounding worst-case pause to ~1.3 s).
#[derive(Default, Debug, Clone)]
pub(super) struct PressureOffloadBudget {
    debt_s: f64,
    updated: Option<Instant>,
}
impl PressureOffloadBudget {
    const BURST_S: f64 = 0.050;
    const DUTY_CYCLE: f64 = 0.15;
    const MAX_DEBT_S: f64 = 0.250;

    fn decay(&mut self, now: Instant) {
        if let Some(prev) = self.updated {
            let elapsed = now.saturating_duration_since(prev).as_secs_f64();
            self.debt_s = (self.debt_s - elapsed * Self::DUTY_CYCLE).max(0.0);
        }
        self.updated = Some(now);
    }
    pub(super) fn allows(&mut self, now: Instant) -> bool {
        self.decay(now);
        self.debt_s < Self::BURST_S
    }
    pub(super) fn record(&mut self, now: Instant, elapsed_s: f64) {
        self.decay(now);
        if elapsed_s.is_finite() && elapsed_s > 0.0 {
            self.debt_s = (self.debt_s + elapsed_s).min(Self::MAX_DEBT_S);
        }
    }
}
fn matched_tier(
    cache: &Tiered<Snapshot, Snapshot>,
    input: &[u32],
    media: &Media,
    reserve: usize,
) -> Option<Hit> {
    // Restoring a tiny prefix snapshot on a multi-token prompt costs ~10–40 ms
    // of 8-rank VMM/DMA work; only restore partial prefixes once the saved
    // prefill exceeds restore latency (>= 256 tokens when reserve >= 64).
    let min_partial = min_partial_prefix(reserve);
    let score = |entry: &Entry<Snapshot>| {
        ((entry.tokens.len() >= min_partial || entry.tokens.len() == input.len())
            && (entry.tokens.len() <= input.len().saturating_sub(reserve)
                || entry.tokens.len() == input.len() && entry.snapshot.output.is_some()))
        .then_some(-(entry.tokens.len() as f64))
    };
    cache.matched(input, media, score, score)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_prefixes_require_new_restorable_endpoints() {
        let none = BTreeSet::new();
        assert!(!pending_endpoint(1, 772, 772, 1, 1, 128, true, &none));
        assert!(pending_endpoint(1, 7000, 7500, 5000, 1, 128, true, &none));
        assert!(!pending_endpoint(
            4096, 7000, 7500, 5000, 4096, 128, true, &none
        ));
        assert!(pending_endpoint(
            4096, 6000, 6500, 5900, 4096, 128, true, &none
        ));
        assert!(!pending_endpoint(
            4096, 6000, 5900, 5900, 4096, 128, true, &none
        ));
        assert!(pending_endpoint(1, 1000, 1000, 1000, 1, 128, true, &none));
        assert!(!pending_endpoint(1, 1000, 1000, 1, 1, 128, true, &none));
        let hinted = BTreeSet::from([1024usize]);
        assert!(!pending_endpoint(0, 2048, 2048, 1024, 0, 128, true, &none));
        assert!(pending_endpoint(0, 2048, 2048, 1024, 0, 128, true, &hinted));
        assert!(!pending_endpoint(
            0, 2048, 1100, 1024, 0, 128, true, &hinted
        ));
    }
    fn entry(tokens: &[u32], id: u64) -> Entry<Snapshot> {
        Entry::new(
            tokens.to_vec(),
            Media::default(),
            Snapshot {
                id,
                banks: [(id, 64)].into(),
                output: None,
                host_overhead: 16,
            },
            80,
            0,
            false,
        )
    }
    #[test]
    fn identical_image_token_ids_match_only_their_own_media_across_tiers() {
        let tokens = [1, 129264, 129264, 129264, 2];
        let mut query = tokens.to_vec();
        query.push(3);
        let a = Media(vec![(1, [3; 32])]);
        let b = Media(vec![(1, [7; 32])]);
        let mut cache = Tiered::new(256, 256);
        let mut first = entry(&tokens, 1);
        first.media = a.clone();
        let mut second = entry(&tokens, 2);
        second.media = b.clone();
        cache.device.insert(first);
        cache.host.insert(second);
        assert_eq!(matched_tier(&cache, &query, &a, 0), Some((false, 1)));
        assert_eq!(matched_tier(&cache, &query, &b, 0), Some((true, 1)));
        assert_eq!(
            matched_tier(&cache, &query, &Media(vec![(1, [9; 32])]), 0),
            None
        );
    }
    #[test]
    fn tier_lookup_preserves_decoder_boundary_and_device_ties() {
        let mut cache = Tiered::new(256, 256);
        cache.device.insert(entry(&[1, 2], 1));
        cache.host.insert(entry(&[1, 2, 3], 2));
        assert_eq!(
            matched_tier(&cache, &[1, 2, 3, 4, 5], &Media::default(), 2),
            Some((true, 1))
        );
        assert_eq!(
            matched_tier(&cache, &[1, 2, 3, 4], &Media::default(), 2),
            Some((false, 1))
        );
        cache.device.insert(entry(&[1, 2, 3], 3));
        assert_eq!(
            matched_tier(&cache, &[1, 2, 3, 4, 5], &Media::default(), 2),
            Some((false, 2))
        );
        let moved = cache.device.evict_entry_one_except(Some(1)).unwrap();
        cache.host.insert(moved);
        let mut stats = crate::prefix::Statistics::default();
        cache.update_statistics(8, &mut stats);
        assert_eq!(stats.resident_bytes, 80);
        assert_eq!(stats.host_resident_bytes, 160 * 8);
        assert_eq!(stats.host_entries, 2);
        assert!(cache.host.bytes * 8 <= cache.host.budget * 8);
    }
    #[test]
    fn partial_prefix_restore_requires_minimum_saved_tokens_when_reserving_decoder_window() {
        let mut cache = Tiered::<Snapshot, Snapshot>::new(4096, 4096);
        let short_prefix: Vec<u32> = (0..128).collect();
        let long_prefix: Vec<u32> = (0..256).collect();
        let query: Vec<u32> = (0..512).collect();

        cache.device.insert(entry(&short_prefix, 1));
        assert_eq!(matched_tier(&cache, &query, &Media::default(), 128), None);

        // Exact complete prompt with cached output head still matches even below 256 tokens.
        let mut exact = entry(&short_prefix, 2);
        exact.snapshot.output = Some(Arc::new(Output::default()));
        exact.logits_valid = true;
        cache.device.insert(exact);
        assert_eq!(
            matched_tier(&cache, &short_prefix, &Media::default(), 128),
            Some((false, 2))
        );

        // Partial prefixes at or above 256 tokens restore normally.
        cache.device.insert(entry(&long_prefix, 3));
        assert_eq!(
            matched_tier(&cache, &query, &Media::default(), 128),
            Some((false, 3))
        );
    }
    #[test]
    fn host_bank_deduplication_uses_even_allocation_key_space() {
        let mut cache = Tiered::<Snapshot, Snapshot>::new(4096, 4096);
        let bank_id = 7u64;
        cache.host.insert(Entry::new(
            (0..256).collect(),
            Media::default(),
            Snapshot {
                id: 1,
                banks: [(bank_id, 64)].into(),
                output: None,
                host_overhead: 16,
            },
            80,
            0,
            false,
        ));
        // `Resident::allocations` maps device/host bank IDs into even keys (`bank_id * 2`).
        assert!(!cache.host.contains_bank(bank_id));
        assert!(cache.host.contains_bank(bank_id.saturating_mul(2)));
    }
    #[test]
    fn active_pressure_offload_budget_allows_bursts_and_caps_sustained_duty_cycle() {
        let now = Instant::now();
        let mut budget = PressureOffloadBudget::default();
        assert!(budget.allows(now));
        // Five 8 ms offloads fit within the 50 ms burst allowance so a multi-entry
        // spill demotes cleanly to CPU RAM instead of discarding entries 2..5.
        for _ in 0..5 {
            assert!(budget.allows(now));
            budget.record(now, 0.008);
        }
        assert!(budget.allows(now));
        // One more 15 ms offload pushes debt to 55 ms -> throttles briefly.
        budget.record(now, 0.015);
        assert!(!budget.allows(now));
        // After 40 ms wall time (40ms * 0.15 = 6ms decay), debt drops to 49ms < 50ms.
        assert!(budget.allows(now + std::time::Duration::from_millis(40)));
        // Huge stall clamps at MAX_DEBT_S (250ms), recovering in ~1.34s rather than 10s.
        budget.record(now + std::time::Duration::from_millis(40), 2.0);
        assert!(!budget.allows(now + std::time::Duration::from_millis(500)));
        assert!(budget.allows(now + std::time::Duration::from_millis(1400)));
    }
    #[test]
    fn host_reclaim_preserves_shared_bank_parent_in_even_key_space() {
        let mut cache = Tiered::<Snapshot, Snapshot>::new(100, 100);
        let parent = cache.host.insert(Entry::new(
            (0..256).collect(),
            Media::default(),
            Snapshot {
                id: 1,
                banks: [(10, 80)].into(),
                output: None,
                host_overhead: 1,
            },
            81,
            0,
            false,
        ));
        let unrelated = cache.host.insert(Entry::new(
            (1000..1256).collect(),
            Media::default(),
            Snapshot {
                id: 2,
                banks: [(20, 18)].into(),
                output: None,
                host_overhead: 1,
            },
            19,
            0,
            false,
        ));
        let incoming = Snapshot {
            id: 3,
            banks: [(10, 80), (11, 10)].into(),
            output: None,
            host_overhead: 1,
        };
        let Reclaim::Ready(evicted) = cache.host.reclaim_for(&incoming, 0) else {
            panic!("expected Ready");
        };
        assert_eq!(evicted.iter().map(|s| s.id).collect::<Vec<_>>(), vec![2]);
        assert!(cache.host.entries.contains_key(&parent));
        assert!(!cache.host.entries.contains_key(&unrelated));
        assert_eq!(cache.host.admission(&incoming, 0), Admission::Ready);
    }
}
