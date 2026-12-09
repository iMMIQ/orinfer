use super::*;
use crate::sampling::TokenLogprob;

fn strict_hccl() -> bool {
    std::env::var("HCCL_DETERMINISTIC").is_ok_and(|value| value.eq_ignore_ascii_case("strict"))
}

fn max_softmax_prob_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let softmax = |logits: &[f32]| -> Vec<f64> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = logits.iter().map(|&x| (x as f64 - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    };
    softmax(a)
        .into_iter()
        .zip(softmax(b))
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f64, f64::max)
}

#[derive(Debug, Clone, Copy)]
struct FixedPrefixMetrics {
    positions: usize,
    token_mismatches: usize,
    max_probability_error_bound: f64,
    max_logprob_error: f64,
    mean_abs_logprob_error: f64,
    mean_nll_delta: f64,
}

// Compare probability bounds and target logprobs while history is identical.
// Free-running branches and the ordinary repeated control are recorded
// independently of state checks. Outside both top-20 sets each probability mass
// is bounded by its set's smallest mass.
fn compare_fixed_prefix(
    reference: &[Vec<TokenLogprob>],
    actual: &[Vec<TokenLogprob>],
) -> FixedPrefixMetrics {
    assert_eq!(reference.len(), actual.len());
    let mut maximum = 0f64;
    let mut max_logprob_error = 0f64;
    let mut sum_abs_logprob_error = 0f64;
    let mut ref_nll = 0f64;
    let mut actual_nll = 0f64;
    let mut positions = 0usize;
    let mut token_mismatches = 0usize;
    for (owner, (expected, observed)) in reference.iter().zip(actual).enumerate() {
        assert_eq!(expected.len(), observed.len());
        for (position, (a, b)) in expected.iter().zip(observed).enumerate() {
            assert_eq!(a.top.len(), 20);
            assert_eq!(b.top.len(), 20);
            let p = a
                .top
                .iter()
                .map(|&(id, lp)| (id, lp.exp()))
                .collect::<BTreeMap<_, _>>();
            let q = b
                .top
                .iter()
                .map(|&(id, lp)| (id, lp.exp()))
                .collect::<BTreeMap<_, _>>();
            let tail = a
                .top
                .last()
                .unwrap()
                .1
                .exp()
                .max(b.top.last().unwrap().1.exp());
            let error = p
                .keys()
                .chain(q.keys())
                .map(|id| {
                    (p.get(id).copied().unwrap_or(0.) - q.get(id).copied().unwrap_or(0.)).abs()
                })
                .fold(tail, f64::max);
            let observed_ref_lp = b
                .top
                .iter()
                .find(|&&(id, _)| id == a.token)
                .map_or_else(|| b.top.last().unwrap().1, |&(_, lp)| lp);
            let logprob_error = (a.logprob - observed_ref_lp).abs();
            maximum = maximum.max(error);
            max_logprob_error = max_logprob_error.max(logprob_error);
            sum_abs_logprob_error += logprob_error;
            ref_nll += -a.logprob;
            actual_nll += -observed_ref_lp;
            positions += 1;
            if a.token != b.token {
                token_mismatches += 1;
                eprintln!(
                    "DSPARK_GENERATION_BRANCH owner={owner} position={position} tokens={}/{} probability_error_bound={error} logprob_error={logprob_error}",
                    a.token, b.token
                );
                break; // Later free-running histories are different.
            }
        }
    }
    let denom = positions.max(1) as f64;
    let metrics = FixedPrefixMetrics {
        positions,
        token_mismatches,
        max_probability_error_bound: maximum,
        max_logprob_error,
        mean_abs_logprob_error: sum_abs_logprob_error / denom,
        mean_nll_delta: (ref_nll - actual_nll).abs() / denom,
    };
    eprintln!(
        "DSPARK_FIXED_HISTORY positions={} token_mismatches={} max_probability_error_bound={} max_logprob_error={} mean_abs_logprob_error={} mean_nll_delta={}",
        metrics.positions,
        metrics.token_mismatches,
        metrics.max_probability_error_bound,
        metrics.max_logprob_error,
        metrics.mean_abs_logprob_error,
        metrics.mean_nll_delta
    );
    metrics
}
fn logprob_rows(records: &[Vec<TokenLogprob>]) -> serde_json::Value {
    serde_json::json!(
        records
            .iter()
            .map(|owner| owner
                .iter()
                .map(|p| serde_json::json!({"token":p.token,"logprob":p.logprob,"top":p.top}))
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}

#[test]
#[ignore = "Measures warmed DSpark concurrency; requires the A2 package and eight NPUs"]
fn concurrent_decode_throughput() {
    use std::os::fd::AsRawFd;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open("artifacts/gpu-experiment.lock")
        .unwrap();
    assert_eq!(
        // SAFETY: the descriptor retains the GPU lock through worker teardown.
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let model = std::path::PathBuf::from(std::env::var_os("ORINFER_A2_DSPARK_MODEL").unwrap());
    let input: Vec<u32> = crate::model::read(&std::path::PathBuf::from(
        std::env::var_os("ORINFER_A2_DSPARK_INPUT").unwrap(),
    ))
    .unwrap();
    let output = std::path::PathBuf::from(
        std::env::var_os("ORINFER_A2_DSPARK_REPORT")
            .unwrap_or_else(|| "artifacts/dspark/concurrency.json".into()),
    );
    let mut runtime = Runtime::load(
        &model,
        crate::execution::LoadOptions {
            mtp_drafts: None,
            prefix_cache_bytes: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let options = crate::sampling::Options {
        temperature: 0.,
        ..Default::default()
    };
    let cases = |name: &str, default: &str| {
        std::env::var(name)
            .unwrap_or_else(|_| default.into())
            .split(',')
            .map(|v| v.parse::<usize>().unwrap())
            .collect::<Vec<_>>()
    };
    let batches = cases("ORINFER_A2_DSPARK_BATCHES", "1,2,4,8,16,32");
    let depths = cases("ORINFER_A2_DSPARK_DEPTHS", "0,5,0,5");
    assert!(
        batches
            .iter()
            .all(|&b| (1..=runtime.team.model.batch.as_ref().unwrap().owners).contains(&b))
    );
    assert!(
        depths
            .iter()
            .all(|&d| d <= runtime.team.draft_blocks.last().copied().unwrap_or(0))
    );
    let strict = strict_hccl();
    let mut reports = vec![];
    for batch in batches {
        let mut expected: Option<Vec<Vec<u32>>> = None;
        for (round, &drafts) in depths.iter().enumerate() {
            runtime.draft_limit = drafts;
            let mut requests = vec![];
            let mut outputs = vec![vec![]; batch];
            // Prefill each owner to its first output before timing the cohort.
            // Earlier owners stay idle, so all start decode at the same position.
            for tokens in &mut outputs {
                let mut request = runtime
                    .start_request(
                        GenerationInput {
                            input_tokens: input.clone(),
                            images: vec![],
                            audios: vec![],
                            max_new_tokens: 64,
                            sampling: options.clone(),
                            prefix_hints: vec![],
                        },
                        || false,
                    )
                    .unwrap();
                while request.generated == 0 {
                    for step in runtime
                        .advance_requests(&mut [&mut request], &scheduler::Options::default())
                        .unwrap()
                    {
                        tokens.extend(step.tokens);
                    }
                }
                assert_eq!(tokens.len(), 1);
                requests.push(request);
            }
            let proposed = runtime.speculation.proposed_tokens;
            let accepted = runtime.speculation.accepted_draft_tokens;
            let mut finished_s = vec![None; batch];
            let started = Instant::now();
            while requests.iter().any(|r| !r.is_finished()) {
                let mut refs = requests.iter_mut().collect::<Vec<_>>();
                for step in runtime
                    .advance_requests(&mut refs, &scheduler::Options::default())
                    .unwrap()
                {
                    outputs[step.request].extend(step.tokens);
                }
                let elapsed = started.elapsed().as_secs_f64();
                for (request, finished) in requests.iter().zip(&mut finished_s) {
                    if request.is_finished() {
                        finished.get_or_insert(elapsed);
                    }
                }
            }
            let seconds = started.elapsed().as_secs_f64();
            for request in &mut requests {
                runtime.finish_request(request, false).unwrap();
            }
            assert!(outputs.iter().all(|tokens| tokens.len() == 64));
            if let Some(reference) = &expected {
                if strict {
                    assert_eq!(&outputs, reference);
                } else if &outputs != reference {
                    eprintln!(
                        "DSPARK_CONCURRENCY_DIVERGENCE batch={batch} drafts={drafts} (default fast HCCL; set HCCL_DETERMINISTIC=strict for token-exact checks)"
                    );
                }
            } else {
                expected = Some(outputs);
            }
            let report = serde_json::json!({
                "batch": batch, "drafts": drafts, "warm": round >= depths.len().div_ceil(2),
                "prompt_tokens_per_request": input.len(), "output_tokens_per_request": 64,
                "decode_tokens": batch * 63, "decode_s": seconds,
                "aggregate_decode_tps": (batch * 63) as f64 / seconds,
                "per_request_decode_tps": finished_s.into_iter()
                    .map(|s| 63. / s.unwrap()).collect::<Vec<_>>(),
                "proposed": runtime.speculation.proposed_tokens - proposed,
                "accepted": runtime.speculation.accepted_draft_tokens - accepted,
            });
            eprintln!("DSPARK_CONCURRENCY {report}");
            reports.push(report);
            std::fs::write(&output, serde_json::to_vec_pretty(&reports).unwrap()).unwrap();
        }
    }
}

#[test]
#[ignore = "Requires the DSpark A2 package and eight NPUs (set HCCL_DETERMINISTIC=strict for token-exact assertions)"]
fn block_draft_matches_target_with_prefix_restore_and_cancellation() {
    use std::os::fd::AsRawFd;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open("artifacts/gpu-experiment.lock")
        .unwrap();
    assert_eq!(
        // SAFETY: the descriptor owns the GPU lock until all native workers drop.
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let model = std::path::PathBuf::from(std::env::var_os("ORINFER_A2_DSPARK_MODEL").unwrap());
    let input: Vec<u32> = crate::model::read(&std::path::PathBuf::from(
        std::env::var_os("ORINFER_A2_DSPARK_INPUT").unwrap(),
    ))
    .unwrap();
    let mut runtime = Runtime::load(
        &model,
        crate::execution::LoadOptions {
            mtp_drafts: None,
            prefix_cache_bytes: 2 << 30,
            ..Default::default()
        },
    )
    .unwrap();
    let maximum = runtime.team.draft_blocks.last().copied().unwrap_or(0);
    let verification_rows = maximum + 1;
    let options = crate::sampling::Options {
        temperature: 0.,
        ..Default::default()
    };
    assert!(
        runtime
            .generate(&[], 4, &options, || false, |_| true)
            .is_err(),
        "empty prompt must fail before entering generation loop"
    );
    assert!(
        runtime
            .generate(
                &input[..8],
                4,
                &crate::sampling::Options {
                    repetition_penalty: 1e308,
                    ..options.clone()
                },
                || false,
                |_| true,
            )
            .is_err(),
        "overflowing repetition_penalty must fail before entering generation loop"
    );
    let strict = strict_hccl();
    let mut expected: Option<Vec<u32>> = None;
    let mut reports = vec![];
    for drafts in [0, maximum, 0, maximum] {
        runtime.draft_limit = drafts;
        let mut tokens = vec![];
        let mut first = None;
        let mut last = Instant::now();
        runtime
            .generate(
                &input,
                64,
                &options,
                || false,
                |token| {
                    let now = Instant::now();
                    first.get_or_insert(now);
                    last = now;
                    tokens.push(token);
                    true
                },
            )
            .unwrap();
        assert_eq!(tokens.len(), 64);
        if let Some(reference) = &expected {
            assert_eq!(
                tokens[0], reference[0],
                "cached prompt head token must match"
            );
            if strict {
                assert_eq!(&tokens, reference);
            } else if let Some(pos) = tokens.iter().zip(reference).position(|(a, b)| a != b) {
                eprintln!(
                    "DSPARK_FAST_HCCL_BRANCH drafts={drafts} position={pos} tokens={}/{} (set HCCL_DETERMINISTIC=strict for token-exact checks)",
                    tokens[pos], reference[pos]
                );
            }
        } else {
            expected = Some(tokens.clone());
        }
        let seconds = last.duration_since(first.unwrap()).as_secs_f64();
        let report = serde_json::json!({"drafts": drafts, "decode_tokens": tokens.len() - 1,
            "decode_s": seconds, "decode_tps": (tokens.len() - 1) as f64 / seconds,
            "speculation": runtime.speculation});
        eprintln!("DSPARK {:?}", report);
        reports.push(report);
    }
    // A cancelled owner must release its private rings and proposal workspace.
    let mut count = 0;
    runtime
        .generate(
            &input,
            16,
            &options,
            || false,
            |_| {
                count += 1;
                count < 3
            },
        )
        .unwrap();
    let mut replay = vec![];
    runtime
        .generate(
            &input,
            16,
            &options,
            || false,
            |token| {
                replay.push(token);
                true
            },
        )
        .unwrap();
    let expected = expected.unwrap();
    assert_eq!(replay.len(), 16);
    assert_eq!(replay[0], expected[0]);
    if strict {
        assert_eq!(replay, expected[..16]);
    }
    assert!(runtime.speculation.rounds > 0);
    assert!(runtime.speculation.proposed_tokens > 0);
    // Force every accepted-prefix length, independently of draft quality.
    runtime.draft_limit = 0;
    let mut request = runtime
        .start_request(
            GenerationInput {
                input_tokens: input.clone(),
                images: vec![],
                audios: vec![],
                max_new_tokens: 64,
                sampling: options.clone(),
                prefix_hints: vec![],
            },
            || false,
        )
        .unwrap();
    while request.generated == 0 {
        runtime
            .advance_requests(&mut [&mut request], &scheduler::Options::default())
            .unwrap();
    }
    let slot = request.slot;
    let owners = runtime.team.model.batch.as_ref().unwrap().owners;
    runtime
        .team
        .exchange(Command::Save {
            owner: slot,
            snapshot: 1_000_128,
            complete: true,
        })
        .unwrap();
    for keep in 1..=verification_rows {
        runtime
            .team
            .exchange(Command::Restore {
                owner: slot,
                snapshot: 1_000_128,
            })
            .unwrap();
        runtime
            .team
            .exchange(Command::BeginVerification(vec![(slot, verification_rows)]))
            .unwrap();
        let verify = Layout::verification(
            vec![BatchSegment {
                slot,
                tokens: verification_rows,
            }],
            runtime.team.rows,
            owners,
        )
        .unwrap();
        runtime
            .team
            .forward(verify, vec![expected[..verification_rows].to_vec()], false)
            .unwrap();
        runtime
            .team
            .exchange(Command::FinishVerification(vec![(slot, keep)]))
            .unwrap();
        let next = Layout::new(
            vec![BatchSegment { slot, tokens: 1 }],
            vec![0],
            true,
            runtime.team.rows,
            owners,
        )
        .unwrap();
        let full_logits = matches!(keep, 1 | 4 | 5 | 8 | 16);
        let (outputs, _, _) = runtime
            .team
            .forward(next.clone(), vec![vec![expected[keep]]], full_logits)
            .unwrap();
        if strict {
            assert_eq!(
                outputs[0].token,
                expected[keep + 1],
                "accepted prefix {keep}"
            );
        }
        if full_logits {
            let rolled = &outputs[0];
            runtime
                .team
                .exchange(Command::Restore {
                    owner: slot,
                    snapshot: 1_000_128,
                })
                .unwrap();
            let short_verify = Layout::verification(
                vec![BatchSegment { slot, tokens: keep }],
                runtime.team.rows,
                owners,
            )
            .unwrap();
            runtime
                .team
                .forward(short_verify, vec![expected[..keep].to_vec()], false)
                .unwrap();
            let (short_next, _, _) = runtime
                .team
                .forward(next.clone(), vec![vec![expected[keep]]], true)
                .unwrap();
            runtime
                .team
                .exchange(Command::Restore {
                    owner: slot,
                    snapshot: 1_000_128,
                })
                .unwrap();
            for &token in &expected[..keep] {
                runtime
                    .team
                    .forward(next.clone(), vec![vec![token]], false)
                    .unwrap();
            }
            let (serial, _, _) = runtime
                .team
                .forward(next, vec![vec![expected[keep]]], true)
                .unwrap();
            if strict {
                assert_eq!(
                    serial[0].token,
                    expected[keep + 1],
                    "serial single-token decode keep={keep}"
                );
                assert_eq!(
                    short_next[0].token,
                    expected[keep + 1],
                    "short verification keep={keep}"
                );
            }
            let max_diff = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let serial_vs_short = max_diff(&serial[0].logits, &short_next[0].logits);
            let short_vs_rolled = max_diff(&short_next[0].logits, &rolled.logits);
            let serial_vs_short_prob =
                max_softmax_prob_diff(&serial[0].logits, &short_next[0].logits);
            let short_vs_rolled_prob = max_softmax_prob_diff(&short_next[0].logits, &rolled.logits);
            eprintln!(
                "DSPARK_DIFF keep={keep} ref={} serial={} short={} rolled={} serial_vs_short_max_abs={serial_vs_short} short_vs_rolled_max_abs={short_vs_rolled} serial_vs_short_prob={serial_vs_short_prob} short_vs_rolled_prob={short_vs_rolled_prob}",
                expected[keep + 1],
                serial[0].token,
                short_next[0].token,
                rolled.token
            );
            if strict {
                assert_eq!(
                    serial[0].logits, short_next[0].logits,
                    "serial vs short logits differ at keep={keep} (max_abs={serial_vs_short})"
                );
                assert_eq!(
                    short_next[0].logits, rolled.logits,
                    "short vs rolled logits differ at keep={keep} (max_abs={short_vs_rolled})"
                );
            } else {
                assert!(
                    serial_vs_short_prob <= 0.02,
                    "serial vs short probability diff exceeds bound at keep={keep}: {serial_vs_short_prob}"
                );
                assert!(
                    short_vs_rolled_prob <= 0.02,
                    "short vs rolled probability diff exceeds bound at keep={keep}: {short_vs_rolled_prob}"
                );
            }
        }
    }
    runtime
        .team
        .exchange(Command::Evict(vec![1_000_128]))
        .unwrap();
    runtime.finish_request(&mut request, false).unwrap();
    eprintln!("DSPARK_STATE accepted-prefix lengths 1..{verification_rows} passed");
    let mut short_reference: Option<Vec<u32>> = None;
    for drafts in [0, maximum, 0, maximum] {
        runtime.draft_limit = drafts;
        let before = runtime.speculation.accepted_draft_tokens;
        let mut tokens = vec![];
        runtime
            .generate(
                &input[..128],
                64,
                &options,
                || false,
                |t| {
                    tokens.push(t);
                    true
                },
            )
            .unwrap();
        assert_eq!(tokens.len(), 64);
        if let Some(reference) = &short_reference {
            assert_eq!(
                tokens[0], reference[0],
                "cached short prompt head token must match"
            );
            if strict {
                assert_eq!(&tokens, reference);
            }
        } else {
            short_reference = Some(tokens);
        }
        eprintln!(
            "DSPARK_SHORT drafts={drafts} accepted={}",
            runtime.speculation.accepted_draft_tokens - before
        );
    }
    // Paired mixed lengths exercise owner addressing and the 2048/2049 tail.
    let mut concurrent_reference: Option<Vec<Vec<TokenLogprob>>> = None;
    let mut batch_options = options.clone();
    batch_options.top_logprobs = Some(20);
    for (repetition, drafts) in [0, 0, maximum].into_iter().enumerate() {
        runtime.draft_limit = drafts;
        let mut requests = (0..3)
            .map(|owner| {
                let mut prompt = input.clone();
                if owner != 0 {
                    prompt.push(if owner == 1 { 223 } else { 678 });
                }
                runtime
                    .start_request(
                        GenerationInput {
                            input_tokens: prompt,
                            images: vec![],
                            audios: vec![],
                            max_new_tokens: 32,
                            sampling: batch_options.clone(),
                            prefix_hints: vec![],
                        },
                        || false,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut outputs = vec![vec![]; 3];
        while requests.iter().any(|r| !r.is_finished()) {
            let mut refs = requests.iter_mut().collect::<Vec<_>>();
            for step in runtime
                .advance_requests(&mut refs, &scheduler::Options::default())
                .unwrap()
            {
                outputs[step.request].extend(step.tokens);
            }
        }
        let records = requests
            .iter_mut()
            .map(|r| r.take_logprobs())
            .collect::<Vec<_>>();
        std::fs::write(
            format!("artifacts/dspark/mixed-b3-control-{repetition}-{drafts}.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"outputs":outputs,"logprobs":logprob_rows(&records)}),
            )
            .unwrap(),
        )
        .unwrap();
        for request in &mut requests {
            runtime.finish_request(request, true).unwrap();
        }
        assert!(outputs.iter().all(|tokens| tokens.len() == 32));
        if let Some(reference) = &concurrent_reference {
            let metrics = compare_fixed_prefix(reference, &records);
            if strict {
                assert_eq!(
                    metrics.token_mismatches, 0,
                    "concurrent same-family batch tokens diverged under strict HCCL"
                );
                assert!(
                    metrics.max_probability_error_bound <= 0.02,
                    "concurrent same-family probability diff exceeded bound: {metrics:?}"
                );
            }
        } else {
            concurrent_reference = Some(records);
        }
        eprintln!(
            "DSPARK_BATCH drafts={drafts} B=3 lengths=2048,2049,2049 completed; probabilities recorded"
        );
    }
    // Explicit prefix checkpoint hints must split prefill, store a restorable
    // snapshot at the hinted offset, and preserve exact outputs on restore.
    if input.len() >= 1024 + 128 {
        runtime.draft_limit = 0;
        let mut hinted_prompt = input.clone();
        hinted_prompt[1] = 1024;
        let mut continuation = hinted_prompt.clone();
        continuation[1024] = if continuation[1024] == 100 { 101 } else { 100 };

        let mut cold = runtime
            .start_request(
                GenerationInput {
                    input_tokens: continuation.clone(),
                    images: vec![],
                    audios: vec![],
                    max_new_tokens: 8,
                    sampling: options.clone(),
                    prefix_hints: vec![],
                },
                || false,
            )
            .unwrap();
        cold.cache_prompt = false;
        cold.cache_generated = false;
        assert_eq!(cold.prefix_statistics().cached_tokens, 0);
        let mut cold_tokens = vec![];
        while !cold.is_finished() {
            for step in runtime
                .advance_requests(&mut [&mut cold], &scheduler::Options::default())
                .unwrap()
            {
                cold_tokens.extend(step.tokens);
            }
        }
        runtime.finish_request(&mut cold, false).unwrap();

        let mut first = runtime
            .start_request(
                GenerationInput {
                    input_tokens: hinted_prompt,
                    images: vec![],
                    audios: vec![],
                    max_new_tokens: 4,
                    sampling: options.clone(),
                    prefix_hints: vec![1024],
                },
                || false,
            )
            .unwrap();
        while !first.is_finished() {
            runtime
                .advance_requests(&mut [&mut first], &scheduler::Options::default())
                .unwrap();
        }
        runtime.finish_request(&mut first, true).unwrap();

        let mut second = runtime
            .start_request(
                GenerationInput {
                    input_tokens: continuation,
                    images: vec![],
                    audios: vec![],
                    max_new_tokens: 8,
                    sampling: options.clone(),
                    prefix_hints: vec![],
                },
                || false,
            )
            .unwrap();
        let cached = second.prefix_statistics().cached_tokens;
        assert_eq!(
            cached, 1024,
            "continuation sharing hinted prefix must restore all 1024 tokens"
        );
        let mut restored_tokens = vec![];
        while !second.is_finished() {
            for step in runtime
                .advance_requests(&mut [&mut second], &scheduler::Options::default())
                .unwrap()
            {
                restored_tokens.extend(step.tokens);
            }
        }
        runtime.finish_request(&mut second, false).unwrap();
        assert_eq!(restored_tokens.len(), 8);
        if strict {
            assert_eq!(
                restored_tokens, cold_tokens,
                "1024-token checkpoint restore must match cold continuation under strict HCCL"
            );
        }
        eprintln!(
            "DSPARK_PREFIX_HINT hint=1024 continuation_cached={cached} strict={strict} restored={restored_tokens:?} cold={cold_tokens:?}"
        );
        reports.push(serde_json::json!({
            "kind": "prefix_hint",
            "hint": 1024,
            "continuation_cached": cached,
            "restored_tokens": restored_tokens,
            "cold_tokens": cold_tokens,
        }));
    }
    // Decode verification and newly arriving prompts share the target packet.
    // Prompt writes are not journalled with the speculative decoder owners.
    let mut mixed_reference: Option<Vec<Vec<TokenLogprob>>> = None;
    for drafts in [0, maximum] {
        runtime.draft_limit = drafts;
        if drafts > 0 {
            let mixed_timing = super::super::super::team::Timing {
                seconds: 0.120,
                ..Default::default()
            };
            for batch in 1..=4 {
                for full in [false, true] {
                    for rows in [256usize, 2048, runtime.team.rows] {
                        let work = dspark::Work {
                            rows,
                            prefill_rows: rows.saturating_sub(batch),
                            context: 4096,
                        };
                        for _ in 0..4 {
                            runtime.speculation_policy.baseline_execution(
                                batch,
                                full,
                                work,
                                &mixed_timing,
                            );
                        }
                    }
                }
            }
        }
        let before = runtime.statistics.mixed_speculative_iterations;
        let mut requests = vec![];
        let mut outputs = vec![vec![]; 4];
        for (owner, tokens) in outputs.iter_mut().enumerate() {
            let mut prompt = if owner == 2 {
                input.iter().cycle().take(8193).copied().collect()
            } else if owner == 3 {
                input[..128].to_vec()
            } else {
                input.clone()
            };
            // Keep this admission independent of the earlier cached fixtures.
            prompt[1] = 42 + owner as u32;
            let mut request = runtime
                .start_request(
                    GenerationInput {
                        input_tokens: prompt,
                        images: vec![],
                        audios: vec![],
                        max_new_tokens: 64,
                        sampling: batch_options.clone(),
                        prefix_hints: vec![],
                    },
                    || false,
                )
                .unwrap();
            request.cache_prompt = false;
            request.cache_generated = false;
            if owner < 2 {
                while request.generated == 0 {
                    for step in runtime
                        .advance_requests(&mut [&mut request], &scheduler::Options::default())
                        .unwrap()
                    {
                        tokens.extend(step.tokens);
                    }
                }
            }
            requests.push(request);
        }
        let started = Instant::now();
        while requests.iter().any(|r| !r.is_finished()) {
            let mut refs = requests.iter_mut().collect::<Vec<_>>();
            for step in runtime
                .advance_requests(&mut refs, &scheduler::Options::default())
                .unwrap()
            {
                outputs[step.request].extend(step.tokens);
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        let records = requests
            .iter_mut()
            .map(|r| r.take_logprobs())
            .collect::<Vec<_>>();
        std::fs::write(
            format!("artifacts/dspark/mixed-cohort-{drafts}.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"outputs":outputs,"logprobs":logprob_rows(&records)}),
            )
            .unwrap(),
        )
        .unwrap();
        for request in &mut requests {
            runtime.finish_request(request, false).unwrap();
        }
        assert!(outputs.iter().all(|tokens| tokens.len() == 64));
        if let Some(reference) = &mixed_reference {
            // Continuing decoders (owners 0..2) and long prompt owner 2 cross the SP
            // (P[3]) / non-SP (P[1]/P[2]) boundary where 1-ULP mHC/collective differences
            // can shift a single low-margin token's softmax probability by a few percent
            // while keeping target NLL and logprobs tightly aligned. Owner 3's 8-token
            // prefix covers the clipped trunk=P[3] -> tail=P[2] verification step
            // (guarding against post-DecoderRows work-table truncation); later positions
            // on a short synthetic prompt can cross a free-running SP tie-break.
            let continuing = compare_fixed_prefix(&reference[..2], &records[..2]);
            let long_prompt = compare_fixed_prefix(&reference[2..3], &records[2..3]);
            let short_tail_prefix =
                compare_fixed_prefix(&[reference[3][..8].to_vec()], &[records[3][..8].to_vec()]);
            for (label, m) in [
                ("continuing", continuing),
                ("long_prompt", long_prompt),
                ("short_tail_prefix", short_tail_prefix),
            ] {
                assert!(
                    m.mean_abs_logprob_error <= 0.02,
                    "{label} mean |dlogp| exceeded bound: {m:?}"
                );
                assert!(
                    m.mean_nll_delta <= 0.01,
                    "{label} mean NLL delta exceeded bound: {m:?}"
                );
                assert!(
                    m.max_logprob_error <= 0.25,
                    "{label} max |dlogp| exceeded bound: {m:?}"
                );
            }
            assert!(
                short_tail_prefix.max_probability_error_bound <= 0.05,
                "short_tail_prefix probability bound exceeded (possible clipped tail truncation): {short_tail_prefix:?}"
            );
            if strict {
                for (owner, (a, b)) in reference[..3].iter().zip(&records[..3]).enumerate() {
                    assert_eq!(
                        a.iter().map(|p| p.token).collect::<Vec<_>>(),
                        b.iter().map(|p| p.token).collect::<Vec<_>>(),
                        "mixed cohort owner {owner} tokens diverged under strict HCCL"
                    );
                }
                assert_eq!(
                    reference[3][..8]
                        .iter()
                        .map(|p| p.token)
                        .collect::<Vec<_>>(),
                    records[3][..8].iter().map(|p| p.token).collect::<Vec<_>>(),
                    "mixed cohort owner 3 clipped tail prefix diverged under strict HCCL"
                );
            }
            compare_fixed_prefix(reference, &records);
        } else {
            mixed_reference = Some(records);
        }
        let rounds = runtime.statistics.mixed_speculative_iterations - before;
        if drafts > 0 {
            assert!(rounds > 0);
        }
        eprintln!("DSPARK_MIXED drafts={drafts} wall_s={seconds} speculative_rounds={rounds}");
        reports.push(serde_json::json!({"kind":"mixed", "drafts":drafts,
            "wall_s":seconds,"mixed_speculative_iterations":rounds}));
    }
    std::fs::write(
        "artifacts/dspark/end-to-end.json",
        serde_json::to_vec_pretty(&reports).unwrap(),
    )
    .unwrap();
}

#[test]
fn fixed_prefix_metrics_separates_cross_sp_jitter_from_owner_corruption() {
    let make = |token: u32, p: f64, alt: u32| -> TokenLogprob {
        let lp = p.ln();
        let rem = ((1.0 - p) / 19.0).max(1e-12).ln();
        let mut top = vec![(token, lp), (alt, rem)];
        for id in 0..18u32 {
            let tid = 500 + id;
            top.push((tid, rem));
        }
        TokenLogprob {
            token,
            logprob: lp,
            top,
        }
    };
    let reference = vec![vec![make(10, 0.79, 11); 64]];
    let mut jittered = reference.clone();
    jittered[0][17] = make(10, 0.72, 11);
    let m_jitter = compare_fixed_prefix(&reference, &jittered);
    assert_eq!(m_jitter.token_mismatches, 0);
    assert!(m_jitter.max_probability_error_bound > 0.06);
    assert!(m_jitter.mean_abs_logprob_error <= 0.02);
    assert!(m_jitter.mean_nll_delta <= 0.01);
    assert!(m_jitter.max_logprob_error <= 0.25);

    let mut corrupted = reference.clone();
    corrupted[0][4] = make(999, 0.99, 11);
    let m_corrupt = compare_fixed_prefix(&reference, &corrupted);
    assert_eq!(m_corrupt.token_mismatches, 1);
    assert!(m_corrupt.max_logprob_error > 1.0);
    assert!(m_corrupt.mean_abs_logprob_error > 0.2);
}
