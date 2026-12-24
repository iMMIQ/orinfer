use super::*;
use crate::sampling::{Constraint, TokenLogprob};
#[test]
fn cache_reclamation_survives_request_snapshots_and_is_counted_once() {
    let mut events = CacheReclamation {
        device: 3,
        demotions: 2,
        host: 1,
    };
    let mut first = crate::prefix::Statistics {
        host_stores: 4,
        ..Default::default()
    };
    events.drain_into(&mut first);
    assert_eq!(
        (first.evictions, first.host_stores, first.host_evictions),
        (3, 6, 1)
    );
    let mut next = crate::prefix::Statistics::default();
    events.drain_into(&mut next);
    assert_eq!(
        (next.evictions, next.host_stores, next.host_evictions),
        (0, 0, 0)
    );
    events.device = 1;
    events.host = 2;
    events.drain_into(&mut next);
    assert_eq!(
        (next.evictions, next.host_stores, next.host_evictions),
        (1, 0, 2)
    );
}
fn output() -> Arc<Output> {
    Arc::new(Output {
        owner: 17,
        token: 2,
        value: 3.,
        logits: vec![-1., 0., 3., 1.],
        ..Default::default()
    })
}

#[test]
fn device_sampling_keeps_cached_heads_raw_and_respects_host_fallbacks() {
    let mut request = request(output(), crate::sampling::Options::default());
    request.device_sampling = true;
    assert!(
        request.needs_logits(),
        "The first token and cached head retain raw logits"
    );
    request.prefilling = false;
    assert!(!request.needs_logits());
    let sampled = Output {
        owner: request.slot,
        token: 3,
        value: 1.0,
        logits: vec![],
        ..Default::default()
    };
    assert_eq!(request.accept_output(&sampled).unwrap(), 3);
    assert_eq!(request.history.last(), Some(&3));
    request.sampling.top_p = 0.9;
    assert!(request.needs_logits());
    request.sampling.top_p = 1.0;
    request.sampling.top_logprobs = Some(0);
    assert!(request.needs_logits());
    request.sampling.top_logprobs = None;
    request.device_sampling = false;
    assert!(
        request.needs_logits(),
        "Older execution packages keep the host sampler"
    );
}
#[test]
fn zero_and_positive_temperatures_share_device_selection_and_owner_controls() {
    for temperature in [0., 0.7, 1., 2.] {
        let mut r = request(
            output(),
            crate::sampling::Options {
                temperature,
                ..Default::default()
            },
        );
        r.device_sampling = true;
        r.prefilling = false;
        assert!(r.device_sample());
        assert!(!r.needs_logits());
        let readout = packet::draft_readout(&[&mut r]);
        let draw = &readout.draws[&r.slot];
        assert_eq!(draw.temperature, temperature);
        let control = draw.control(0).unwrap();
        assert_eq!(
            f32::from_bits(control[2] as u32),
            if temperature == 0. {
                0.
            } else {
                (1. / temperature) as f32
            }
        );
    }
    let mut r = request(
        output(),
        crate::sampling::Options {
            temperature: 0.,
            top_k: 20,
            top_p: 0.9,
            ..Default::default()
        },
    );
    r.device_sampling = true;
    r.prefilling = false;
    assert!(
        r.device_sample(),
        "Truncation does not change greedy argmax"
    );
    r.sampling.frequency_penalty = 0.5;
    assert!(!r.device_sample());
    assert!(
        r.needs_logits(),
        "History processors retain their established fallback"
    );
}
#[test]
fn device_prefix_commit_is_shared_by_zero_and_positive_temperatures() {
    for temperature in [0., 1.] {
        let mut r = request(
            output(),
            crate::sampling::Options {
                temperature,
                ..Default::default()
            },
        );
        r.device_sampling = true;
        r.processed_sampling = true;
        r.prefilling = false;
        let values = [1, 3, 4].map(|token| Output {
            owner: r.slot,
            token,
            value: 1.,
            ..Default::default()
        });
        let actual = r
            .verify_device(&[1, 2], &values.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(
            actual,
            crate::mtp::greedy_commit(&[1, 2], &[1, 3, 4]).unwrap()
        );
    }
}
#[test]
fn shared_banks_and_cpu_heads_are_charged_once_after_parent_eviction() {
    let mut cache = Cache::new(4096);
    let head = output();
    let head_bytes = head.logits.len() * 4 + std::mem::size_of::<Output>();
    let parent = cache.insert(Entry::new(
        vec![1, 2],
        Media::default(),
        Snapshot {
            id: 2,
            banks: [(1, 128), (2, 256)].into(),
            output: Some(head),
            host_overhead: 0,
        },
        384 + head_bytes,
        0,
        true,
    ));
    cache.insert(Entry::new(
        vec![1, 2, 3],
        Media::default(),
        Snapshot {
            id: 3,
            banks: [(1, 128), (2, 256), (3, 512)].into(),
            output: None,
            host_overhead: 0,
        },
        896,
        0,
        false,
    ));
    let mut statistics = crate::prefix::Statistics::default();
    cache.update_statistics(&mut statistics);
    assert_eq!(statistics.resident_bytes, 896 + head_bytes);
    assert_eq!(statistics.logical_bytes, 1280 + head_bytes);
    assert_eq!(statistics.shared_bytes, 384);
    cache.remove(parent).unwrap();
    cache.update_statistics(&mut statistics);
    assert_eq!(statistics.resident_bytes, 896);
    assert_eq!(statistics.shared_bytes, 0);
    assert_eq!(statistics.entries, 1);
}
pub(super) fn request(output: Arc<Output>, sampling: crate::sampling::Options) -> Request {
    Request {
        core: RequestCore::new(1, 91, Default::default(), vec![0, 1], 2, sampling, 2),
        media: Default::default(),
        pending_images: Default::default(),
        image_features: Default::default(),
        device_sampling: false,
        processed_sampling: false,
        draft_feedback: Default::default(),
        prefix: Default::default(),
        ready_output: Some(output),
        shared_prefix_wanted: false,
        checkpoints: Default::default(),
    }
}
#[test]
fn complete_head_matches_only_identical_prompt_and_keeps_prefix_backoff() {
    let mut cache = Cache::new(1024);
    let input = (0..256).collect::<Vec<u32>>();
    let prefix = cache.insert(Entry::new(
        input[..128].to_vec(),
        Media::default(),
        Snapshot {
            id: 1,
            banks: BTreeMap::new(),
            output: None,
            host_overhead: 0,
        },
        0,
        0,
        false,
    ));
    let headless = cache.insert(Entry::new(
        input.clone(),
        Media::default(),
        Snapshot {
            id: 2,
            banks: BTreeMap::new(),
            output: None,
            host_overhead: 0,
        },
        0,
        0,
        false,
    ));
    assert_eq!(matched(&cache, &input, 128), Some(prefix));
    let full = cache.insert(Entry::new(
        input.clone(),
        Media::default(),
        Snapshot {
            id: 3,
            banks: BTreeMap::new(),
            output: Some(output()),
            host_overhead: 0,
        },
        0,
        0,
        true,
    ));
    assert_eq!(matched(&cache, &input, 128), Some(full));
    let mut changed = input.clone();
    changed[255] = 999;
    assert_eq!(matched(&cache, &changed, 128), Some(prefix));
    let mut extended = input.clone();
    extended.push(999);
    assert_eq!(matched(&cache, &extended, 128), Some(prefix));
    extended.extend(1000..1127);
    assert!([Some(full), Some(headless)].contains(&matched(&cache, &extended, 128)));
    cache.remove(full).unwrap();
    assert_eq!(matched(&cache, &input, 128), Some(prefix));
}
#[test]
fn cached_head_reuses_logits_but_applies_current_sampling_and_reports() {
    let shared = output();
    let options = crate::sampling::Options {
        temperature: 0.,
        ..Default::default()
    };
    let mut greedy = request(Arc::clone(&shared), options.clone());
    let steps = cached_outputs(&mut [&mut greedy]).unwrap();
    assert_eq!(steps[0].tokens, vec![2]);
    assert_eq!(greedy.history, vec![0, 1, 2]);
    assert!(!greedy.prefilling && greedy.generated == 1 && greedy.offset == 2);
    assert!(cached_outputs(&mut [&mut greedy]).unwrap().is_empty());
    let mut biased = request(
        Arc::clone(&shared),
        crate::sampling::Options {
            logit_bias: [(0, 100.)].into(),
            top_logprobs: Some(4),
            ..options
        },
    );
    assert_eq!(
        cached_outputs(&mut [&mut biased]).unwrap()[0].tokens,
        vec![0]
    );
    let records = biased.take_logprobs();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].token, 0);
    assert!(records[0].logprob.is_finite());
    assert_eq!(shared.logits, vec![-1., 0., 3., 1.]);
    let mut selected = BTreeSet::new();
    for seed in 0..32 {
        let mut sampled = request(
            Arc::clone(&shared),
            crate::sampling::Options {
                temperature: 2.,
                seed,
                ..Default::default()
            },
        );
        selected.insert(cached_outputs(&mut [&mut sampled]).unwrap()[0].tokens[0]);
    }
    assert!(
        selected.len() > 1,
        "cache must store logits, not a previous sampled token"
    );
}
#[test]
fn constraint_attached_after_cache_restore_controls_the_head() {
    #[derive(Clone)]
    struct Fixed;
    impl Constraint for Fixed {
        fn fork(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
        fn mask(&mut self) -> Result<Vec<u32>> {
            Ok(vec![1 << 1])
        }
        fn consume(&mut self, token: u32) -> Result<()> {
            assert_eq!(token, 1);
            Ok(())
        }
        fn finished(&self) -> bool {
            false
        }
    }
    let mut r = request(
        output(),
        crate::sampling::Options {
            temperature: 0.,
            ..Default::default()
        },
    );
    r.set_constraint(Box::new(Fixed)).unwrap();
    assert_eq!(cached_outputs(&mut [&mut r]).unwrap()[0].tokens, vec![1]);
    assert!(r.ready_output.is_none());
}

#[test]
fn packet_order_finishes_cached_suffixes_before_cold_prompts_and_keeps_decoders_first() {
    let mut long = request(output(), Default::default());
    long.ready_output = None;
    long.input = vec![7; 40_000];
    long.offset = 0;
    let mut suffix = request(output(), Default::default());
    suffix.ready_output = None;
    suffix.input = vec![8; 128_000];
    suffix.offset = 127_740;
    let mut decoder = request(output(), Default::default());
    decoder.ready_output = None;
    decoder.prefilling = false;
    let mut cached = request(output(), Default::default());
    assert_eq!(
        packet::request_order(
            &[&mut long, &mut suffix, &mut decoder, &mut cached],
            false,
            |r| r.remaining_prefill_tokens() as f64 / 4000.
        ),
        vec![2, 1, 0]
    );
}

#[test]
fn packet_order_promotes_waiting_long_prompt_then_resets_on_progress() {
    let mut long = request(output(), Default::default());
    long.ready_output = None;
    long.input = vec![7; 40_000];
    long.offset = 0;
    long.last_prefill = Instant::now() - std::time::Duration::from_secs(31);
    let mut suffix = request(output(), Default::default());
    suffix.ready_output = None;
    suffix.input = vec![8; 128_000];
    suffix.offset = 127_740;
    assert_eq!(
        packet::request_order(
            &[&mut long, &mut suffix],
            false,
            |r| r.remaining_prefill_tokens() as f64 / 4000.
        ),
        vec![0, 1]
    );
    long.offset += 800;
    long.last_prefill = Instant::now();
    assert_eq!(
        packet::request_order(
            &[&mut long, &mut suffix],
            false,
            |r| r.remaining_prefill_tokens() as f64 / 4000.
        ),
        vec![1, 0]
    );
}

#[test]
fn shared_scheduling_membership_survives_a_single_owner_tail() {
    let mut a = request(output(), Default::default());
    let mut b = request(output(), Default::default());
    a.slot = 7;
    b.slot = 11;
    assert!(packet::mark_shared(
        &[(0, 1), (1, 1)],
        &mut [&mut a, &mut b]
    ));
    assert!(packet::mark_shared(&[(0, 1)], &mut [&mut a]));
    let mut fresh = request(output(), Default::default());
    assert!(!packet::mark_shared(&[(0, 1)], &mut [&mut fresh]));
}

#[derive(Clone)]
struct Steps(usize);
impl Constraint for Steps {
    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(self.clone())
    }
    fn mask(&mut self) -> Result<Vec<u32>> {
        Ok(vec![match self.0 {
            0 => 1 << 2,
            1 => 1 << 3,
            _ => 0,
        }])
    }
    fn consume(&mut self, token: u32) -> Result<()> {
        if token != 2 + self.0 as u32 {
            return Err("Invalid step token".into());
        }
        self.0 += 1;
        Ok(())
    }
    fn finished(&self) -> bool {
        self.0 == 2
    }
}

#[test]
fn processed_masks_follow_proposals_without_mutating_the_live_decoder() {
    let mut r = request(output(), Default::default());
    r.device_sampling = true;
    r.processed_sampling = true;
    r.prefilling = false;
    r.set_constraint(Box::new(Steps(0))).unwrap();
    assert!(!r.needs_logits());
    for (draft, expected) in [
        (vec![2, 3], vec![Some(4), Some(8), None]),
        (vec![1, 3], vec![Some(4), None, None]),
    ] {
        let readout =
            packet::target_readout(&[&mut r], false, &[(0, draft)].into(), 4, &[(0, 3)]).unwrap();
        let rows = readout.parameters.get().unwrap();
        assert_eq!(
            rows[&r.slot]
                .iter()
                .map(|p| p.mask.as_ref().map(|m| m[0]))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(r.decoder.gpu_mask().unwrap(), Some(vec![4]));
    }
}

#[test]
fn verification_commits_only_accepted_device_reports_and_grammar_states() {
    let make = |token| Output {
        token,
        report: Some(TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5)],
        }),
        ..Default::default()
    };
    let values = [make(2), make(3), make(0)];
    for (draft, accepted) in [(vec![1, 3], vec![2]), (vec![2, 3], vec![2, 3])] {
        let mut r = request(
            output(),
            crate::sampling::Options {
                top_logprobs: Some(1),
                ..Default::default()
            },
        );
        r.set_constraint(Box::new(Steps(0))).unwrap();
        assert_eq!(
            r.verify_device(&draft, &values.iter().collect::<Vec<_>>())
                .unwrap(),
            accepted
        );
        assert_eq!(
            r.take_logprobs()
                .iter()
                .map(|v| v.token)
                .collect::<Vec<_>>(),
            accepted
        );
        assert_eq!(r.decoder.finished(), accepted.len() == 2);
    }
}

#[test]
fn impossible_grammar_is_isolated_to_failing_request_in_batch() {
    #[derive(Clone)]
    struct Empty;
    impl Constraint for Empty {
        fn fork(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
        fn mask(&mut self) -> Result<Vec<u32>> {
            Ok(vec![0])
        }
        fn consume(&mut self, _: u32) -> Result<()> {
            unreachable!()
        }
        fn finished(&self) -> bool {
            false
        }
    }
    let mut bad = request(output(), Default::default());
    bad.slot = 1;
    bad.device_sampling = true;
    bad.processed_sampling = true;
    bad.prefilling = false;
    bad.set_constraint(Box::new(Empty)).unwrap();

    let mut good = request(output(), Default::default());
    good.slot = 2;
    good.device_sampling = true;
    good.processed_sampling = true;
    good.prefilling = false;
    good.set_constraint(Box::new(Steps(0))).unwrap();

    let readout = packet::target_readout(
        &[&mut bad, &mut good],
        false,
        &BTreeMap::new(),
        4,
        &[(0, 1), (1, 1)],
    )
    .unwrap();
    let params = readout.parameters.get().unwrap();
    assert_eq!(
        params[&bad.slot][0].error.as_deref(),
        Some("Grammar permits no tokens")
    );
    assert!(params[&bad.slot][0].mask.is_none());
    assert!(params[&good.slot][0].error.is_none());
    assert_eq!(params[&good.slot][0].mask.as_deref(), Some(&[4u32][..]));

    let bad_out = Output {
        owner: bad.slot,
        error: Some("Grammar permits no tokens".into()),
        ..Default::default()
    };
    assert!(bad.accept_output(&bad_out).is_err());
    assert_eq!(bad.decoder.failure(), Some("Grammar permits no tokens"));
    assert!(bad.is_finished());

    let good_out = Output {
        owner: good.slot,
        token: 2,
        value: 1.0,
        ..Default::default()
    };
    assert_eq!(good.accept_output(&good_out).unwrap(), 2);
    assert!(good.decoder.failure().is_none());
}

#[test]
fn nonfinite_processed_sampling_is_isolated_to_failing_request_in_batch() {
    let mut bad = request(
        Arc::new(Output {
            owner: 1,
            token: 0,
            value: 1.0,
            logits: vec![-2.0, 1.0, 0.5, 0.0],
            ..Default::default()
        }),
        crate::sampling::Options {
            temperature: 0.0,
            repetition_penalty: f64::MAX,
            ..Default::default()
        },
    );
    bad.slot = 1;
    bad.history = vec![0];

    let mut good = request(
        Arc::new(Output {
            owner: 2,
            token: 1,
            value: 3.0,
            logits: vec![0.0, 3.0, 1.0, 0.5],
            ..Default::default()
        }),
        crate::sampling::Options {
            temperature: 0.0,
            ..Default::default()
        },
    );
    good.slot = 2;

    let steps = cached_outputs(&mut [&mut bad, &mut good]).unwrap();
    assert_eq!(bad.failure(), Some("Nonfinite processed sampling logits"));
    assert!(bad.is_finished());
    assert!(good.failure().is_none());
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].request, 1);
    assert_eq!(steps[0].tokens, vec![1]);
}

#[test]
fn speculative_future_grammar_dead_end_preserves_valid_prefix_when_draft_rejected() {
    #[derive(Clone)]
    struct DeadEndAfterOne(bool);
    impl Constraint for DeadEndAfterOne {
        fn fork(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
        fn mask(&mut self) -> Result<Vec<u32>> {
            // Position 0 allows tokens 1 and 2; after consuming token 1,
            // position 1 hits a grammar dead-end (empty mask).
            Ok(vec![if self.0 { 0 } else { 0b110 }])
        }
        fn consume(&mut self, token: u32) -> Result<()> {
            if token == 1 {
                self.0 = true;
            }
            Ok(())
        }
        fn finished(&self) -> bool {
            false
        }
    }

    let mut req = request(output(), Default::default());
    req.slot = 3;
    req.device_sampling = true;
    req.processed_sampling = true;
    req.prefilling = false;
    req.set_constraint(Box::new(DeadEndAfterOne(false)))
        .unwrap();

    let proposals = BTreeMap::from([(0usize, vec![1u32])]);
    let readout = packet::target_readout(&[&mut req], false, &proposals, 4, &[(0, 2)]).unwrap();
    let params = readout.parameters.get().unwrap();
    assert_eq!(params[&req.slot].len(), 2);
    assert!(params[&req.slot][0].error.is_none());
    assert_eq!(params[&req.slot][0].mask.as_deref(), Some(&[0b110u32][..]));
    assert_eq!(
        params[&req.slot][1].error.as_deref(),
        Some("Grammar permits no tokens")
    );

    // Target chooses token 2 (!= draft 1): unaccepted speculative row 1 is ignored.
    let target_reject = [
        Output {
            owner: req.slot,
            token: 2,
            value: 1.0,
            ..Default::default()
        },
        Output {
            owner: req.slot,
            error: Some("Grammar permits no tokens".into()),
            ..Default::default()
        },
    ];
    let refs: Vec<&Output> = target_reject.iter().collect();
    assert_eq!(req.verify_device(&[1], &refs).unwrap(), vec![2]);
    assert!(req.decoder.failure().is_none());
    assert!(!req.is_finished());

    // If target actually accepts draft token 1, position 1 fails cleanly for this request.
    let target_accept = [
        Output {
            owner: req.slot,
            token: 1,
            value: 1.0,
            ..Default::default()
        },
        Output {
            owner: req.slot,
            error: Some("Grammar permits no tokens".into()),
            ..Default::default()
        },
    ];
    let refs: Vec<&Output> = target_accept.iter().collect();
    assert!(req.verify_device(&[1], &refs).is_err());
    assert_eq!(req.decoder.failure(), Some("Grammar permits no tokens"));
    assert!(req.is_finished());
}

#[test]
fn windows_are_strictly_ascending_and_mixed_budget_prefers_4096_over_3584() {
    for cap in [2048usize, 4096, 6144, 8192] {
        let w: Vec<usize> = packet::windows(cap).collect();
        assert_eq!(w.last().copied(), Some(cap));
        for pair in w.windows(2) {
            assert!(
                pair[0] < pair[1],
                "windows({cap}) must be strictly ascending: {w:?}"
            );
        }
    }
    assert_eq!(
        packet::windows(6144).collect::<Vec<_>>(),
        vec![
            128, 256, 512, 1024, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144
        ]
    );

    let mut prefill = request(output(), Default::default());
    prefill.slot = 0;
    prefill.input = vec![1; 16384];
    prefill.offset = 0;
    prefill.prefilling = true;
    prefill.ready_output = None;
    let mut decode = request(output(), Default::default());
    decode.slot = 1;
    decode.prefilling = false;
    decode.ready_output = None;

    let mut refs = [&mut prefill, &mut decode];
    let order = [0usize, 1];
    // Simulate a spike where 6144 exceeds ceiling_s=0.60s while 4096 and 3584 fit.
    let chosen = packet::mixed_budget(&refs, &order, None, 128, 6144, 0.60, |sel| {
        let total: usize = sel.iter().map(|&(_, n)| n).sum();
        if total > 4096 { 0.65 } else { 0.30 }
    });
    assert_eq!(chosen, 4096);

    // Pure prefill snapping covers 512-spaced buckets up to 8192 without oversized gaps.
    assert_eq!(packet::bucket_pure_prefill_rows(4100), 4608);
    assert_eq!(packet::bucket_pure_prefill_rows(4609), 5120);
    assert_eq!(packet::bucket_pure_prefill_rows(5121), 5632);
    assert_eq!(packet::bucket_pure_prefill_rows(5633), 6144);
    assert_eq!(packet::bucket_pure_prefill_rows(6145), 6656);
    assert_eq!(packet::bucket_pure_prefill_rows(7681), 8192);
    let _ = &mut refs;
}

#[test]
fn explicit_prefix_hints_split_prefill_chunks_and_trigger_checkpoint_store() {
    // Admission respects prefix_cache enabled, min_partial, final decoder window,
    // image span boundaries, and minimum spacing between hints.
    let admitted = offload::admit_prefix_hints(
        &[0, 128, 256, 300, 1024, 1500, 1920, 1950, 2048],
        0,
        2048,
        128,
        &[1400..1600, 1700..1750],
        true,
    );
    assert_eq!(admitted, BTreeSet::from([256, 1024, 1920]));
    assert!(
        offload::admit_prefix_hints(&[1024], 0, 2048, 128, &[], false).is_empty(),
        "disabled prefix cache admits no hints"
    );
    assert_eq!(
        offload::admit_prefix_hints(&[1024], 1024, 2048, 128, &[], true),
        BTreeSet::new()
    );

    // Pure prefill with explicit checkpoint at 1024 stops at 1024, triggers store,
    // and then finishes the remaining 1024 tokens.
    let mut req = request(output(), Default::default());
    req.slot = 1;
    req.input = vec![7; 2048];
    req.offset = 0;
    req.prefilling = true;
    req.ready_output = None;
    req.cache_prompt = true;
    req.checkpoints = offload::admit_prefix_hints(&[1024], 0, 2048, 128, &[], true);

    let (_, first) = packet::select_rows(&[&mut req], &[0], None, 8192, 128, 8192);
    assert_eq!(first, vec![(0, 1024)]);
    req.offset += 1024;
    assert!(should_store_prefill_checkpoint(&req, 8192, 32768, 128));
    let (_, second) = packet::select_rows(&[&mut req], &[0], None, 8192, 128, 8192);
    assert_eq!(second, vec![(0, 1024)]);

    // Under a smaller mixed budget, chunks still align exactly on the 1024 checkpoint.
    req.offset = 0;
    let (_, c1) = packet::select_rows(&[&mut req], &[0], None, 512, 128, 8192);
    assert_eq!(c1, vec![(0, 512)]);
    req.offset += 512;
    assert!(!should_store_prefill_checkpoint(&req, 8192, 32768, 128));
    let (_, c2) = packet::select_rows(&[&mut req], &[0], None, 512, 128, 8192);
    assert_eq!(c2, vec![(0, 512)]);
    req.offset += 512;
    assert!(should_store_prefill_checkpoint(&req, 8192, 32768, 128));

    // When cache_prompt is disabled, hints do not artificially split the prompt.
    req.offset = 0;
    req.cache_prompt = false;
    let (_, uncached) = packet::select_rows(&[&mut req], &[0], None, 8192, 128, 8192);
    assert_eq!(uncached, vec![(0, 2048)]);
    assert!(!should_store_prefill_checkpoint(&req, 8192, 32768, 128));
}

#[test]
fn request_input_contract_rejects_empty_prompts_and_preserves_visual_images() {
    let greedy = crate::sampling::Options {
        temperature: 0.,
        ..Default::default()
    };
    let vision = crate::vision::VisionSpec {
        layout: crate::vision::ImageLayout::DeepseekV41,
        max_image_tokens: Some(64),
        min_pixels: None,
        pixel_stride: None,
        dtype: crate::vision::Precision::Bf16,
        hidden: 5120,
        patch_size: 2,
        temporal_patch_size: 1,
        merge_size: 2,
        max_patches: 64,
        max_features: 64,
        pixels: "pixels".into(),
        grid: "grid".into(),
        length: "length".into(),
        output: "output".into(),
        features: "features".into(),
        feature_index: "feature_index".into(),
        mrope_positions: "mrope".into(),
        batch: None,
        plans: vec![crate::vision::VisionPlan {
            patches: 64,
            min_patches: 0,
            program: "vision".into(),
        }],
        image_token_id: 99,
        vision_start_token_id: 98,
        vision_end_token_id: 100,
    };
    // Empty prompts and zero/invalid budgets must fail at start_request / generate entry.
    assert!(validate_input_contract(&[], &[], &[], 4, &greedy, Some(&vision), 128, 1000).is_err());
    assert!(
        validate_input_contract(&[1, 2], &[], &[], 0, &greedy, Some(&vision), 128, 1000).is_err()
    );
    assert!(
        validate_input_contract(&[1, 2], &[], &[], 127, &greedy, Some(&vision), 128, 1000).is_err()
    );
    assert!(
        validate_input_contract(
            &[1, 2],
            &[],
            &[],
            usize::MAX,
            &greedy,
            Some(&vision),
            128,
            1000
        )
        .is_err()
    );
    assert!(
        validate_input_contract(&[1000], &[], &[], 1, &greedy, Some(&vision), 128, 1000).is_err()
    );
    let mut bad_sampling = greedy.clone();
    bad_sampling.temperature = -1.0;
    assert!(
        validate_input_contract(&[1], &[], &[], 1, &bad_sampling, Some(&vision), 128, 1000)
            .is_err()
    );

    // A 2x2 patch grid with merge_size=2 produces ceil(2/2)*(ceil(2/2)+1)+2 = 4 image tokens.
    let image = crate::vision::ImageInput {
        grid_height: 2,
        grid_width: 2,
        pixels: vec![0.0; 2 * 2 * 2 * 2 * 3],
        rgb: vec![],
    };
    let tokens = [1, 99, 99, 99, 99, 2];
    let visual = generation_input(&tokens, std::slice::from_ref(&image), 8, &greedy, vec![]);
    assert_eq!(visual.images.len(), 1);
    assert_eq!(
        validate_input_contract(
            &visual.input_tokens,
            &visual.images,
            &visual.audios,
            visual.max_new_tokens,
            &visual.sampling,
            Some(&vision),
            128,
            1000,
        )
        .unwrap(),
        14
    );
    // Dropping images on the same prompt fails with Unbound image tokens.
    let dropped = generation_input(&tokens, &[], 8, &greedy, vec![]);
    assert_eq!(
        validate_input_contract(
            &dropped.input_tokens,
            &dropped.images,
            &dropped.audios,
            dropped.max_new_tokens,
            &dropped.sampling,
            Some(&vision),
            128,
            1000,
        )
        .unwrap_err(),
        "Unbound image tokens"
    );
    // Without a vision adapter, supplying images is rejected.
    assert!(
        validate_input_contract(
            &visual.input_tokens,
            &visual.images,
            &visual.audios,
            visual.max_new_tokens,
            &visual.sampling,
            None,
            128,
            1000,
        )
        .is_err()
    );
}

#[test]
fn sync_generation_surfaces_sampling_failure_and_skips_caching() {
    let mut ok_req = request(output(), crate::sampling::Options::default());
    ok_req.limit = 4;
    ok_req.prefilling = false;
    ok_req.device_sampling = true;
    let mut ok_step = 0u32;
    let mut ok_emitted = vec![];
    let (count, cache) = drive_generation(
        &mut ok_req,
        &|| false,
        |req| {
            ok_step += 1;
            let token = req.accept_output(&Output {
                owner: req.slot,
                token: ok_step,
                value: 1.,
                ..Default::default()
            })?;
            Ok(vec![StepOutput {
                request: 0,
                tokens: vec![token],
            }])
        },
        |token| {
            ok_emitted.push(token);
            true
        },
    )
    .unwrap();
    assert_eq!((count, cache), (4, true));
    assert_eq!(ok_emitted, vec![1, 2, 3, 4]);

    let mut failed_req = request(output(), crate::sampling::Options::default());
    failed_req.limit = 4;
    failed_req.prefilling = false;
    failed_req.device_sampling = true;
    let mut step_index = 0usize;
    let mut emitted = vec![];
    let err = drive_generation(
        &mut failed_req,
        &|| false,
        |req| {
            step_index += 1;
            let out = if step_index <= 2 {
                Output {
                    owner: req.slot,
                    token: step_index as u32,
                    value: 1.,
                    ..Default::default()
                }
            } else {
                Output {
                    owner: req.slot,
                    error: Some("Injected sampling error".into()),
                    ..Default::default()
                }
            };
            match req.accept_output(&out) {
                Ok(token) => Ok(vec![StepOutput {
                    request: 0,
                    tokens: vec![token],
                }]),
                Err(_) if req.decoder.failure().is_some() => Ok(vec![]),
                Err(error) => Err(error),
            }
        },
        |token| {
            emitted.push(token);
            true
        },
    )
    .unwrap_err();
    assert_eq!(err, "Injected sampling error");
    assert_eq!(emitted, vec![1, 2]);
    assert_eq!(failed_req.failure(), Some("Injected sampling error"));
    assert!(failed_req.is_finished());
}

#[test]
fn verify_device_stops_at_eos_without_overshooting_speculative_tokens() {
    let make = |token: u32| Output {
        token,
        report: Some(crate::sampling::TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5)],
        }),
        ..Default::default()
    };
    let values = [make(1), make(99), make(3), make(4)];
    let mut r = request(
        output(),
        crate::sampling::Options {
            top_logprobs: Some(1),
            ..Default::default()
        },
    );
    r.set_eos_tokens(vec![99]);
    let accepted = r
        .verify_device(&[1, 99, 3], &values.iter().collect::<Vec<_>>())
        .unwrap();
    assert_eq!(accepted, vec![1, 99]);
    assert!(r.decoder.stopped());
    assert!(!r.decoder.finished());
    assert!(r.is_finished());
    assert!(!r.constraint_finished());
    assert_eq!(
        r.take_logprobs()
            .iter()
            .map(|v| v.token)
            .collect::<Vec<_>>(),
        vec![1, 99]
    );
}

#[test]
fn prefill_checkpoint_saves_final_window_from_256_tokens() {
    let make_req = |input_len: usize, offset: usize, cached_tokens: usize| {
        let mut r = request(output(), Default::default());
        r.input = vec![1; input_len];
        r.offset = offset;
        r.prefilling = true;
        r.cache_prompt = true;
        r.prefix.cached_tokens = cached_tokens;
        r
    };
    // Keep = 128 -> min_partial_prefix(128) = 256.
    // A 384-token prompt saves its 256-token prefill checkpoint (L - 128).
    assert!(should_store_prefill_checkpoint(
        &make_req(384, 256, 0),
        4096,
        32768,
        128
    ));
    // Below 256 tokens or below 256 new tokens beyond cached_tokens does not save.
    assert!(!should_store_prefill_checkpoint(
        &make_req(383, 255, 0),
        4096,
        32768,
        128
    ));
    assert!(!should_store_prefill_checkpoint(
        &make_req(640, 512, 300),
        4096,
        32768,
        128
    ));
    assert!(should_store_prefill_checkpoint(
        &make_req(640, 512, 256),
        4096,
        32768,
        128
    ));
}
