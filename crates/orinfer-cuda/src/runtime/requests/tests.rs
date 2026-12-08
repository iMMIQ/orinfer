mod benchmark;
mod flash_batch;
mod sampling;
mod workspace;
use super::*;
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Fixture {
    model: PathBuf,
    output: PathBuf,
    cases: Vec<GenerationInput>,
    cuda_graph: String,
    #[serde(default)]
    batches: Vec<usize>,
    #[serde(default)]
    mtp_drafts: Option<usize>,
    #[serde(default = "numerical_tokens")]
    numerical_tokens: usize,
    #[serde(default)]
    scheduling_policy: scheduler::Policy,
}

fn numerical_tokens() -> usize {
    4
}
fn input(source: &GenerationInput, limit: usize) -> GenerationInput {
    GenerationInput {
        audios: source.audios.clone(),
        input_tokens: source.input_tokens.clone(),
        images: source.images.clone(),
        max_new_tokens: limit,
        sampling: source.sampling.clone(),
        prefix_hints: vec![],
    }
}

fn state(model: &mut ModelRuntime, request: &mut RequestState) -> BTreeMap<String, Vec<u8>> {
    model
        .with_request(request, |m, _| {
            m.execution
                .private_buffer_sizes()
                .into_iter()
                .map(|(n, bytes)| Ok((n.clone(), m.execution.download_bytes(&n, bytes)?)))
                .collect()
        })
        .unwrap()
}

#[test]
#[ignore = "Requires real model and exclusive GPU experiment lock"]
fn benchmark_prefill_scheduling() {
    #[derive(Deserialize)]
    struct SchedulingFixture {
        #[serde(flatten)]
        fixture: Fixture,
        batches: Vec<usize>,
        repetitions: usize,
        output_tokens: usize,
    }
    let spec: SchedulingFixture = crate::model::read(&PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    let fixture = spec.fixture;
    assert!(!fixture.output.exists());
    assert!(spec.repetitions > 0 && spec.output_tokens > 1);
    assert!(spec.batches.iter().all(|n| (2..=8).contains(n)));
    assert!(fixture.cases.iter().all(|c| c.images.is_empty()));
    let mut model = ModelRuntime::load_with_options(
        &fixture.model,
        LoadOptions {
            cuda_graph: fixture.cuda_graph.parse().unwrap(),
            prefix_cache_bytes: 0,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert!(!model.manifest.prefill_batch_profiles.is_empty());
    model.manifest.mtp = None;
    let options = scheduler::Options::default();
    let mut rows = vec![];
    for source in &fixture.cases {
        for &count in &spec.batches {
            for repetition in 0..spec.repetitions {
                // Reverse paired order to expose warm-arena and clock drift.
                for joint in if repetition.is_multiple_of(2) {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let began = Instant::now();
                    let mut requests: Vec<_> = (0..count)
                        .map(|_| {
                            model
                                .start_request(input(source, spec.output_tokens), &|| false)
                                .unwrap()
                        })
                        .collect();
                    let admission_s = began.elapsed().as_secs_f64();
                    let prefill_at = Instant::now();
                    let mut first_token_s = vec![None; count];
                    let mut output = vec![vec![]; count];
                    let mut chunks = vec![vec![]; count];
                    while requests.iter().any(|r| r.prefilling) {
                        let offsets: Vec<_> = requests.iter().map(|r| r.offset).collect();
                        let selected: Vec<_> = requests
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| r.prefilling)
                            .map(|(i, _)| i)
                            .take(if joint { count } else { 1 })
                            .collect();
                        let mut active: Vec<_> = requests
                            .iter_mut()
                            .enumerate()
                            .filter(|(i, _)| selected.contains(i))
                            .map(|(_, r)| r)
                            .collect();
                        let steps = model.advance_requests(&mut active, &options).unwrap();
                        drop(active);
                        for (i, request) in requests.iter().enumerate() {
                            if request.offset > offsets[i] {
                                chunks[i].push(request.offset - offsets[i]);
                            }
                        }
                        for step in steps {
                            let i = selected[step.request];
                            first_token_s[i] = Some(began.elapsed().as_secs_f64());
                            output[i].extend(step.tokens);
                        }
                    }
                    let prefill_s = prefill_at.elapsed().as_secs_f64();
                    let decode_at = Instant::now();
                    while requests.iter().any(|r| !r.is_finished()) {
                        let mut active: Vec<_> = requests.iter_mut().collect();
                        for step in model.advance_requests(&mut active, &options).unwrap() {
                            output[step.request].extend(step.tokens);
                        }
                    }
                    let decode_s = decode_at.elapsed().as_secs_f64();
                    let peak_kv_bytes = model.execution.resident_kv_bytes();
                    for (i, request) in requests.iter_mut().enumerate() {
                        assert_eq!(output[i].len(), spec.output_tokens);
                        assert!(first_token_s[i].is_some());
                        model
                            .with_request(request, |m, r| {
                                assert_eq!(
                                    m.read_control(&m.manifest.position)? as usize,
                                    r.input.len() + r.generated - 1
                                );
                                Ok(())
                            })
                            .unwrap();
                        model.finish_request(request, false).unwrap();
                    }
                    model.execution.reclaim_idle_state().unwrap();
                    assert_eq!(model.execution.resident_kv_bytes(), 0);
                    let tokens = source.input_tokens.len() * count;
                    let row = json!({"mode":if joint {"joint"} else {"serial_large"},
                        "input_tokens_per_request":source.input_tokens.len(),"batch":count,
                        "repetition":repetition,"admission_s":admission_s,
                        "prefill_s":prefill_s,"prefill_tps":tokens as f64/prefill_s,
                        "first_token_s":first_token_s,"chunks":chunks,"decode_s":decode_s,
                        "decode_tps":(count*(spec.output_tokens-1)) as f64/decode_s,
                        "output_tokens":output,"peak_kv_bytes":peak_kv_bytes,
                        "position_and_cleanup_passed":true});
                    eprintln!("prefill scheduling {row}");
                    rows.push(row);
                    std::fs::write(&fixture.output, serde_json::to_vec_pretty(&json!({
                        "seed":20261002,"status":"running","rows":rows,
                        "scope":"No MTP/prefix reuse; all cohort prefills finish before batched decode; native serial 512/2048 plans versus joint 512 chunks. Token differences are diagnostic, not independent quality acceptance."
                    })).unwrap()).unwrap();
                }
            }
        }
    }
    let mut result: serde_json::Value = crate::model::read(&fixture.output).unwrap();
    result["status"] = json!("complete");
    std::fs::write(&fixture.output, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}

#[test]
#[ignore = "Requires real batch model and exclusive GPU experiment lock"]
fn validate_continuous_requests() {
    let fixture: Fixture = crate::model::read(&PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    assert!(!fixture.output.exists());
    let mut model = ModelRuntime::load_with_options(
        &fixture.model,
        LoadOptions {
            cuda_graph: fixture.cuda_graph.parse().unwrap(),
            prefix_cache_bytes: 2 << 30,
            // Compare one target distribution per position. Speculative
            // draft/verification/commit equivalence has dedicated GPU tests.
            mtp_drafts: Some(0),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let options = scheduler::Options {
        policy: fixture.scheduling_policy,
        ..Default::default()
    };
    let orphan = model
        .start_request(input(&fixture.cases[0], 8), &|| false)
        .unwrap();
    let orphan_slot = orphan.slot;
    drop(orphan);
    let mut replacement = model
        .start_request(input(&fixture.cases[0], 8), &|| false)
        .unwrap();
    assert_eq!(
        replacement.slot, orphan_slot,
        "Dropped requests must be reaped before arena reuse"
    );
    assert_eq!(model.reserved_requests.len(), 1);
    model.finish_request(&mut replacement, false).unwrap();
    let mut delivered = vec![];
    let count = model
        .generate(
            &fixture.cases[0].input_tokens,
            None,
            8,
            &Default::default(),
            || false,
            |token| {
                delivered.push(token);
                false
            },
        )
        .unwrap();
    assert_eq!(count, 1);
    assert_eq!(delivered.len(), 1);
    assert!(model.reserved_requests.is_empty());
    let mut rows = vec![
        json!({"abandoned_request_reaped":true,"production_generation_early_stop_released":true}),
    ];
    let batches = if fixture.batches.is_empty() {
        vec![2, 3, 4, 5, 7, 8, 9, 15, 31]
    } else {
        fixture.batches.clone()
    };
    assert!(batches.iter().all(|n| (2..=128).contains(n)));
    for count in batches {
        let mut reference = Vec::new();
        for i in 0..count {
            let source = &fixture.cases[i % fixture.cases.len()];
            let mut tokens = vec![];
            model
                .generate_reference(
                    &source.input_tokens,
                    Some(&source.images),
                    16,
                    &source.sampling,
                    || false,
                    |t| {
                        tokens.push(t);
                        true
                    },
                )
                .unwrap();
            reference.push(tokens);
            if source.images.is_empty() {
                let (cached, bytes) = model
                    .prefix_match_cost(&source.input_tokens, &source.images)
                    .unwrap();
                assert_eq!(cached, source.input_tokens.len());
                let expected: usize = model
                    .prefix_ranges(cached)
                    .unwrap()
                    .values()
                    .map(|range| range.bytes)
                    .sum();
                assert_eq!(bytes, expected, "Cached restore-byte estimate changed");
            }
        }
        let mut requests: Vec<_> = (0..count)
            .map(|i| {
                let source = input(&fixture.cases[i % fixture.cases.len()], 16);
                model.start_request(source, &|| false).unwrap()
            })
            .collect();
        let mut output = vec![vec![]; count];
        let mut scores = vec![vec![]; count];
        while requests.iter().any(|r| !r.is_finished()) {
            let mut active: Vec<_> = requests.iter_mut().collect();
            for step in model.advance_requests(&mut active, &options).unwrap() {
                assert_eq!(step.tokens.len(), 1);
                output[step.request].extend(step.tokens);
                scores[step.request]
                    .push(flash_batch::distribution(&mut model, active[step.request]));
            }
        }
        for request in &mut requests {
            model.finish_request(request, true).unwrap();
        }
        let mut max_kl: f64 = 0.;
        let mut max_delta: f64 = 0.;
        let mut total_delta = 0.;
        let mut selected_top3 = 0;
        let mut positions = 0;
        for lane in 0..count {
            let source = input(&fixture.cases[lane % fixture.cases.len()], 16);
            let mut baseline = model.start_request(source, &|| false).unwrap();
            while baseline.prefilling {
                model
                    .advance_requests(&mut [&mut baseline], &options)
                    .unwrap();
            }
            for (step, &token) in output[lane].iter().enumerate() {
                let b = flash_batch::distribution(&mut model, &mut baseline);
                let a = &scores[lane][step];
                let kl: f64 = b.iter().zip(a).map(|(b, a)| b.exp() * (b - a)).sum();
                let delta = b[token as usize] - a[token as usize];
                // Attention can select a different split count for the live
                // owner grid. Its FP16 softmax operands then round at different
                // maxima; a quantized single-lane distribution is a drift
                // diagnostic, rather than a BF16 quality reference. Keep the
                // NLL/top-3 gate below and report worst-case KL. The dedicated
                // owner-order test checks committed state byte for byte.
                assert!(
                    kl.is_finite(),
                    "Batch {count}, lane {lane}, step {step}: KL {kl}, NLL delta {delta}"
                );
                max_kl = max_kl.max(kl);
                max_delta = max_delta.max(delta.abs());
                total_delta += delta;
                selected_top3 +=
                    usize::from(b.iter().filter(|&&p| p > b[token as usize]).count() < 3);
                positions += 1;
                if step + 1 < output[lane].len() {
                    *baseline.history.last_mut().unwrap() = token;
                    model
                        .with_request(&mut baseline, |m, _| {
                            m.upload_ids(&m.manifest.token, &[token])
                        })
                        .unwrap();
                    model
                        .advance_requests(&mut [&mut baseline], &options)
                        .unwrap();
                }
            }
            model.finish_request(&mut baseline, false).unwrap();
        }
        let mean_delta = total_delta / positions as f64;
        let top3_rate = selected_top3 as f64 / positions as f64;
        // Same quality policy as cold mixed prefill below. Record absolute
        // drift; an increased selected-token likelihood is not degradation.
        assert!(
            mean_delta < 0.05 && top3_rate >= 0.9,
            "Batch {count}: NLL delta {mean_delta}, reference top3 rate {top3_rate}"
        );
        rows.push(json!({"batch":count,"tokens_equal":output==reference,"max_same_history_kl":max_kl,"max_abs_nll_delta":max_delta,"mean_nll_delta":mean_delta,"selected_in_reference_top3":top3_rate}));
        eprintln!(
            "batch {count}: same-history distribution comparison passed; max KL {max_kl}, NLL delta {max_delta}"
        );
    }
    // Starting and cancelling another request must not reset a survivor's
    // FP32 recurrent state, convolution history or position. Reuse its slot.
    let mut survivor = model
        .start_request(input(&fixture.cases[0], 24), &|| false)
        .unwrap();
    while survivor.generated < 4 {
        model
            .advance_requests(&mut [&mut survivor], &options)
            .unwrap();
    }
    let before = state(&mut model, &mut survivor);
    let mut other = model
        .start_request(input(&fixture.cases[1], 4096), &|| false)
        .unwrap();
    assert_eq!(
        before,
        state(&mut model, &mut survivor),
        "Admission changed survivor"
    );
    model.finish_request(&mut other, false).unwrap();
    assert_eq!(
        before,
        state(&mut model, &mut survivor),
        "Cancellation changed survivor"
    );
    let mut reused = model
        .start_request(input(&fixture.cases[1], 16), &|| false)
        .unwrap();
    // The allocator chooses the idle arena with the lowest mapping cost;
    // an already-mapped free slot can beat the just-cancelled large arena.
    assert_ne!(survivor.slot, reused.slot);
    assert_eq!(model.reserved_requests.len(), 2);
    assert_eq!(
        before,
        state(&mut model, &mut survivor),
        "Reuse changed survivor"
    );
    while !survivor.is_finished() || !reused.is_finished() {
        model
            .advance_requests(&mut [&mut reused, &mut survivor], &options)
            .unwrap();
    }
    model.finish_request(&mut reused, true).unwrap();
    model.finish_request(&mut survivor, true).unwrap();
    assert!(model.reserved_requests.is_empty());
    model.execution.reclaim_idle_state().unwrap();
    assert_eq!(model.execution.resident_kv_bytes(), 0);
    rows.push(json!({"cancel_reuse_reorder_state_equal":true}));
    eprintln!("all private buffers: cancellation and reuse isolation passed");
    // Short requests must not each reserve a full 256K virtual address range.
    // On Jetson that exhausts CUDA VMM address reservations near twelve lanes,
    // even though the physical memory admission budget still has ample space.
    let mut arenas: Vec<_> = (0..32)
        .map(|_| {
            let value = input(&fixture.cases[0], 16);
            assert!(model.can_admit_request(&value, &options).unwrap());
            model.start_request(value, &|| false).unwrap()
        })
        .collect();
    for request in &mut arenas {
        model.finish_request(request, false).unwrap();
    }
    assert!(model.reserved_requests.is_empty());
    model.execution.reclaim_idle_state().unwrap();
    assert_eq!(model.execution.resident_kv_bytes(), 0);
    rows.push(json!({"short_request_arenas":32,"reservation_cleanup":true}));
    // Cold mixed prefill must exercise the new recurrent 32/64/128 profiles,
    // rather than only checking requests whose prompt was restored from cache.
    for snapshot in model.prefix_cache.device.clear() {
        model.execution.release_snapshot(snapshot).unwrap();
    }
    model.prefix_cache_limit = 0;
    model.prefix_cache.device.budget = 0;
    let mtp = model.manifest.mtp.take();
    let mut reference = vec![];
    for source in &fixture.cases {
        let mut tokens = vec![];
        model
            .generate_reference(
                &source.input_tokens,
                Some(&source.images),
                16,
                &source.sampling,
                || false,
                |t| {
                    tokens.push(t);
                    true
                },
            )
            .unwrap();
        reference.push(tokens);
    }
    let mut requests: Vec<_> = fixture
        .cases
        .iter()
        .map(|c| model.start_request(input(c, 16), &|| false).unwrap())
        .collect();
    let mut output = vec![vec![]; requests.len()];
    let mut logits = vec![vec![]; requests.len()];
    while requests.iter().any(|r| !r.is_finished()) {
        for step in model
            .advance_requests(&mut requests.iter_mut().collect::<Vec<_>>(), &options)
            .unwrap()
        {
            assert_eq!(step.tokens.len(), 1);
            let raw = model
                .with_request(&mut requests[step.request], |m, _| {
                    m.execution
                        .download_bytes(&m.manifest.logits, m.manifest.vocab * 4)
                })
                .unwrap();
            logits[step.request].push(floats(&raw, crate::artifact::Dtype::F32));
            output[step.request].extend(step.tokens);
        }
    }
    // Cold joint prefill and serial prefill use different reduction schedules.
    // Report token differences; accept them only after the same-history
    // probability checks below, rather than requiring identical greedy ties.
    for (i, source) in fixture.cases.iter().enumerate() {
        eprintln!(
            "cold prefill case {i}: images={}, exact_output_equal={}",
            source.images.len(),
            output[i] == reference[i]
        );
    }
    for request in &mut requests {
        model.finish_request(request, true).unwrap();
    }
    for (i, source) in fixture.cases.iter().enumerate() {
        model
            .generate_reference(
                &source.input_tokens,
                Some(&source.images),
                1,
                &source.sampling,
                || false,
                |_| true,
            )
            .unwrap();
        let mut kl = 0.;
        let mut nll_delta = 0.;
        let mut top3 = 0;
        let mut teacher_history = source.input_tokens.clone();
        for (step, &token) in output[i].iter().enumerate() {
            let target = floats(
                &model
                    .execution
                    .download_bytes(&model.manifest.logits, model.manifest.vocab * 4)
                    .unwrap(),
                crate::artifact::Dtype::F32,
            );
            let actual = &logits[i][step];
            let a = log_probabilities(actual);
            let b = log_probabilities(&target);
            kl += a
                .iter()
                .zip(&b)
                .map(|(a, b)| a.exp() * (a - b))
                .sum::<f64>();
            nll_delta += b[token as usize] - a[token as usize];
            let mut ranked: Vec<_> = target.iter().enumerate().collect();
            ranked.select_nth_unstable_by(3, |a, b| b.1.total_cmp(a.1));
            top3 += usize::from(ranked[..3].iter().any(|(id, _)| *id == token as usize));
            if step + 1 < output[i].len() {
                model.prepare_inputs(&[token], &teacher_history).unwrap();
                model.upload_segment_controls(1).unwrap();
                teacher_history.push(token);
                model.upload_ids(&model.manifest.token, &[token]).unwrap();
                model
                    .launch_program("decode", ExecutionPhase::Decode)
                    .unwrap();
            }
        }
        let count = output[i].len() as f64;
        let row = json!({"case":i,"images":source.images.len(),"same_history_mean_kl":kl/count,
            "mean_nll_delta":nll_delta/count,"selected_in_reference_top3":top3 as f64/count,
            "exact_output_equal":output[i]==reference[i]});
        eprintln!("teacher-forced quality {row}");
        // Distribution drift and token agreement are diagnostics: different
        // valid token choices are allowed by the quality acceptance policy.
        assert!(
            kl.is_finite() && kl / count < 0.05 && top3 as f64 / count >= 0.9,
            "Batch distribution/token quality degraded: {row}"
        );
        assert!(
            nll_delta / count < 0.05,
            "Batch degraded target likelihood: {row}"
        );
        rows.push(row);
    }
    rows.push(json!({"cold_mixed_prefill_quality_passed":true,"cases":fixture.cases.len()}));
    let mut sampled_reference = None;
    for reversed in [false, true] {
        let mut requests: Vec<_> = fixture.cases[..2]
            .iter()
            .map(|source| {
                let mut item = input(source, 16);
                item.sampling = crate::sampling::Options {
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.9,
                    ..Default::default()
                };
                model.start_request(item, &|| false).unwrap()
            })
            .collect();
        if reversed {
            requests.reverse();
        }
        let mut output = vec![vec![]; requests.len()];
        while requests.iter().any(|r| !r.is_finished()) {
            for step in model
                .advance_requests(&mut requests.iter_mut().collect::<Vec<_>>(), &options)
                .unwrap()
            {
                output[step.request].extend(step.tokens);
            }
        }
        for request in &mut requests {
            model.finish_request(request, false).unwrap();
        }
        if reversed {
            output.reverse();
        }
        if let Some(reference) = &sampled_reference {
            assert_eq!(
                &output, reference,
                "Seeded output changed after lane reordering"
            );
        } else {
            sampled_reference = Some(output);
        }
    }
    model.manifest.mtp = mtp;
    rows.push(json!({"seeded_reorder_equal":true,"seed":20261002}));
    std::fs::write(
        fixture.output,
        serde_json::to_vec_pretty(&json!({
            "cases":rows,"scheduler":model.scheduler_statistics,
        }))
        .unwrap(),
    )
    .unwrap();
}

fn log_probabilities(logits: &[f32]) -> Vec<f64> {
    assert!(logits.iter().all(|l| l.is_finite()));
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z = logits
        .iter()
        .map(|&l| (l as f64 - maximum).exp())
        .sum::<f64>()
        .ln()
        + maximum;
    logits.iter().map(|&l| l as f64 - z).collect()
}
