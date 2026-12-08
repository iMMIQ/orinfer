use super::*;

#[test]
#[ignore = "Requires native Flash batch package and exclusive GPU experiment lock"]
fn validate_flash_decode_batches() {
    let fixture: Fixture = crate::model::read(&PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    assert!(!fixture.output.exists());
    assert!((4..=64).contains(&fixture.numerical_tokens));
    let mut model = ModelRuntime::load_with_options(
        &fixture.model,
        LoadOptions {
            cuda_graph: fixture.cuda_graph.parse().unwrap(),
            // Compare identical cold prompt execution. A partial prefix hit
            // changes prompt chunk boundaries and tests a different path.
            prefix_cache_bytes: 0,
            mtp_drafts: fixture.mtp_drafts,

            ..Default::default()
        },
    )
    .unwrap();
    assert!(!model.manifest.batch_profiles.is_empty());
    let spec = model.manifest.mtp.take();
    let options = scheduler::Options {
        // Exercise the fixture's actual batch range, rather than silently
        // deferring every >32-row case at the service's default active limit.
        max_active: fixture.batches.iter().copied().max().unwrap_or(32).min(128),
        memory_reserve_bytes: 256 << 20,
        ..Default::default()
    };
    // After real batched target steps, speculative execution must be able to
    // rebuild the draft from each request's captured hidden/state history.
    model.manifest.mtp = spec;
    let mtp_tested = model.manifest.mtp.is_some();
    if model.manifest.mtp.is_some() {
        let mut requests = vec![];
        for i in 0..8 {
            let item = input(&fixture.cases[i % fixture.cases.len()], 12);
            // Released GPU/host arenas can take a moment to appear in the
            // admission counters. Match the serving worker's retry behavior.
            let began = Instant::now();
            let admitted = loop {
                if model.can_admit_request(&item, &options).unwrap() {
                    break true;
                }
                if began.elapsed() >= std::time::Duration::from_secs(2) {
                    break false;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            if !admitted {
                let context = model.validate_generation(&item).unwrap();
                let limits = model.request_limits(&item, context).unwrap();
                eprintln!(
                    "MTP admission deferred after {} requests: free {}, fixed {}, KV {}, workspace {} bytes",
                    requests.len(),
                    model.admission_free_bytes().unwrap(),
                    model.execution.additional_state_bytes(&limits).unwrap(),
                    model
                        .execution
                        .additional_kv_bytes(context, &limits)
                        .unwrap(),
                    model
                        .pending_workspace(
                            context,
                            item.sampling.temperature > 0.,
                            &["decode", "prefill", "head"]
                        )
                        .unwrap()
                );
                break;
            }
            requests.push(model.start_request(item, &|| false).unwrap());
        }
        assert!(
            requests.len() >= 2,
            "Need two admitted requests for batch-to-MTP regression"
        );
        for request in &mut requests {
            eprintln!(
                "MTP prefill: slot {}, {} tokens",
                request.slot,
                request.input.len()
            );
            while request.prefilling {
                model.advance_requests(&mut [request], &options).unwrap();
            }
        }
        while requests.iter().any(|r| !r.is_finished() && r.generated < 3) {
            model
                .advance_requests(&mut requests.iter_mut().collect::<Vec<_>>(), &options)
                .unwrap();
        }
        assert!(
            requests
                .iter()
                .all(|r| r.generated >= 3 && r.failure().is_none())
        );
        for r in &mut requests[1..] {
            model.finish_request(r, false).unwrap();
        }
        let speculative_before = model.scheduler_statistics.speculative_iterations;
        while !requests[0].is_finished() {
            model
                .advance_requests(&mut [&mut requests[0]], &options)
                .unwrap();
        }
        assert!(requests[0].failure().is_none());
        assert!(model.scheduler_statistics.speculative_iterations > speculative_before);
        model.finish_request(&mut requests[0], true).unwrap();
    }
    let mtp_statistics = serde_json::to_value(model.scheduling_statistics()).unwrap();
    // Draft/verification working memory can reduce admission after its first
    // use. Validate ordinary batches with the real --mtp-drafts 0 deployment,
    // rather than silently skipping their numerical coverage under pressure.
    let mut model = if mtp_tested {
        eprintln!("Batch-to-MTP phase complete; reloading target-only model");
        drop(model);
        ModelRuntime::load_with_options(
            &fixture.model,
            LoadOptions {
                cuda_graph: fixture.cuda_graph.parse().unwrap(),
                prefix_cache_bytes: 0,
                mtp_drafts: Some(0),

                ..Default::default()
            },
        )
        .unwrap()
    } else {
        model
    };
    let mut rows = vec![];
    let batches = if fixture.batches.is_empty() {
        vec![2, 3, 4, 5, 7, 8, 9, 11, 16, 32]
    } else {
        fixture.batches.clone()
    };
    assert!(batches.contains(&8) && batches.iter().all(|n| (2..=128).contains(n)));
    for &count in &batches {
        eprintln!("Numerical batch {count}: admitting and prefilling");
        let mut requests = vec![];
        for i in 0..count {
            let item = input(
                &fixture.cases[i % fixture.cases.len()],
                fixture.numerical_tokens,
            );
            if !model.can_admit_request(&item, &options).unwrap() {
                break;
            }
            requests.push(model.start_request(item, &|| false).unwrap());
        }
        if requests.len() != count {
            let row =
                json!({"requested_batch":count,"admitted":requests.len(),"memory_deferred":true});
            eprintln!("{row}");
            rows.push(row);
            for request in &mut requests {
                model.finish_request(request, false).unwrap();
            }
            continue;
        }
        let mut outputs = vec![vec![]; count];
        let mut scores = vec![vec![]; count];
        // Complete every prompt before measuring decode. Otherwise a short
        // request can finish while its peers are still prefilling, and an
        // admitted cohort does not prove that the batch kernel actually ran.
        for i in 0..count {
            while requests[i].prefilling {
                // Freeze prompt chunking as well as token history. Adaptive
                // scheduler feedback must not change the reference's initial state.
                let (_, tokens) = model
                    .with_request(&mut requests[i], |m, r| {
                        let remaining = ModelRuntime::prefill_boundary(r) - r.offset;
                        let chunk = m
                            .manifest
                            .prefill_plans
                            .iter()
                            .filter_map(|p| {
                                let n = p.chunk_tokens.min(remaining);
                                p.accepts(n).then_some(n)
                            })
                            .max()
                            .unwrap_or(1);
                        m.advance_prefill(r, chunk, false)
                    })
                    .unwrap();
                if !tokens.is_empty() {
                    assert_eq!(tokens.len(), 1);
                    outputs[i].extend(tokens);
                    scores[i].push(distribution(&mut model, &mut requests[i]));
                }
            }
            assert!(!requests[i].is_finished());
        }
        let batches_before = model
            .scheduler_statistics
            .batch_histogram
            .get(&count)
            .copied()
            .unwrap_or(0);
        while requests.iter().any(|r| !r.is_finished()) {
            let mut active: Vec<_> = requests.iter_mut().collect();
            for step in model.advance_requests(&mut active, &options).unwrap() {
                assert_eq!(step.tokens.len(), 1);
                outputs[step.request].extend(step.tokens);
                scores[step.request].push(distribution(&mut model, &mut requests[step.request]));
            }
        }
        assert!(
            model.scheduler_statistics.batch_histogram[&count] > batches_before,
            "The admitted cohort must execute a real decode batch of {count}"
        );
        for request in &mut requests {
            model.finish_request(request, true).unwrap();
        }
        for i in 0..count {
            let mut baseline = model
                .start_request(
                    input(
                        &fixture.cases[i % fixture.cases.len()],
                        fixture.numerical_tokens,
                    ),
                    &|| false,
                )
                .unwrap();
            while baseline.prefilling {
                model
                    .with_request(&mut baseline, |m, r| {
                        let remaining = ModelRuntime::prefill_boundary(r) - r.offset;
                        let chunk = m
                            .manifest
                            .prefill_plans
                            .iter()
                            .filter_map(|p| {
                                let n = p.chunk_tokens.min(remaining);
                                p.accepts(n).then_some(n)
                            })
                            .max()
                            .unwrap_or(1);
                        m.advance_prefill(r, chunk, false)
                    })
                    .unwrap();
            }
            let mut kl = 0.;
            let mut nll_delta = 0.;
            let mut top3 = 0;
            let mut max_kl: f64 = 0.;
            let mut max_nll_delta: f64 = 0.;
            for (step, &token) in outputs[i].iter().enumerate() {
                let b = distribution(&mut model, &mut baseline);
                let a = &scores[i][step];
                let step_kl = b.iter().zip(a).map(|(b, a)| b.exp() * (b - a)).sum::<f64>();
                let step_delta = b[token as usize] - a[token as usize];
                kl += step_kl;
                nll_delta += step_delta;
                max_kl = max_kl.max(step_kl);
                max_nll_delta = max_nll_delta.max(step_delta.abs());
                let mut ranked: Vec<_> = b.iter().enumerate().collect();
                ranked.select_nth_unstable_by(3, |a, b| b.1.total_cmp(a.1));
                top3 += usize::from(ranked[..3].iter().any(|(id, _)| *id == token as usize));
                if step + 1 < outputs[i].len() {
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
            let n = outputs[i].len() as f64;
            let row = json!({"batch":count,"lane":i,"case":i % fixture.cases.len(),"same_history_mean_kl":kl/n,"mean_nll_delta":nll_delta/n,"max_kl":max_kl,"max_abs_nll_delta":max_nll_delta,"selected_in_reference_top3":top3 as f64/n,"tokens":outputs[i]});
            eprintln!("{row}");
            assert!(
                max_kl.is_finite() && max_kl < 0.05 && max_nll_delta < 0.1,
                "Batch changed target distribution: {row}"
            );
            rows.push(row);
        }
    }
    assert!(
        rows.iter().any(|r| r["batch"] == 8),
        "A real batch 8 numerical comparison is required"
    );
    if !model.manifest.dynamic_batch_kernels.is_empty() {
        for count in [3, 5, 7, 9] {
            if !batches.contains(&count) {
                continue;
            }
            assert!(
                rows.iter().any(|r| r["batch"] == count),
                "A real dynamic batch {count} numerical comparison is required"
            );
        }
        if rows
            .iter()
            .any(|r| r["batch"].as_u64().is_some_and(|n| !n.is_power_of_two()))
        {
            let statistics = model.scheduling_statistics().batch_execution;
            if fixture.cuda_graph == "off" {
                assert!(statistics.dynamic_direct_iterations > 0);
            } else {
                assert!(statistics.dynamic_graph_captures > 0);
                assert!(statistics.graph_hits > 0);
            }
        }
    }
    let mut survivor = model
        .start_request(input(&fixture.cases[0], 8), &|| false)
        .unwrap();
    while survivor.generated < 2 {
        model
            .advance_requests(&mut [&mut survivor], &options)
            .unwrap();
    }
    let before = state(&mut model, &mut survivor);
    let mut other = model
        .start_request(input(&fixture.cases[1], 8), &|| false)
        .unwrap();
    assert_eq!(before, state(&mut model, &mut survivor));
    model.finish_request(&mut other, false).unwrap();
    model.execution.reclaim_idle_state().unwrap();
    assert_eq!(before, state(&mut model, &mut survivor));
    let replacement_input = input(&fixture.cases[1], 8);
    let context = model.validate_generation(&replacement_input).unwrap();
    let limits = model.request_limits(&replacement_input, context).unwrap();
    assert_eq!(
        model.execution.additional_state_bytes(&limits).unwrap(),
        0,
        "Choose the retained warm arena, not an earlier reclaimed arena"
    );
    let mut replacement = model
        .start_request(input(&fixture.cases[1], 8), &|| false)
        .unwrap();
    assert_ne!(replacement.slot, survivor.slot);
    assert_eq!(before, state(&mut model, &mut survivor));
    while !survivor.is_finished() || !replacement.is_finished() {
        model
            .advance_requests(&mut [&mut replacement, &mut survivor], &options)
            .unwrap();
    }
    model.finish_request(&mut survivor, true).unwrap();
    model.finish_request(&mut replacement, true).unwrap();
    drop(before);
    model.execution.reclaim_idle_graphs().unwrap();
    model.execution.reclaim_idle_state().unwrap();
    assert!(model.reserved_requests.is_empty());
    assert_eq!(model.execution.active_kv_bytes(), 0);
    model.execution.reclaim_idle_state().unwrap();
    assert_eq!(model.execution.resident_kv_bytes(), 0);
    std::fs::write(fixture.output,serde_json::to_vec_pretty(&json!({"cases":rows,"cancel_reuse_state_equal":true,"batch_to_mtp":mtp_tested,"mtp_scheduler":mtp_statistics,"scheduler":model.scheduling_statistics()})).unwrap()).unwrap();
}

pub(super) fn distribution(model: &mut ModelRuntime, request: &mut RequestState) -> Vec<f64> {
    let raw = model
        .with_request(request, |m, _| {
            m.execution
                .download_bytes(&m.manifest.logits, m.manifest.vocab * 4)
        })
        .unwrap();
    log_probabilities(&floats(&raw, crate::artifact::Dtype::F32))
}

#[test]
#[ignore = "Requires native Flash package, a long prompt and exclusive GPU experiment lock"]
fn validate_flash_heterogeneous_scheduling() {
    let fixture: Fixture = crate::model::read(&PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    assert!(!fixture.output.exists());
    assert!(fixture.cases.len() >= 2 && fixture.cases[0].input_tokens.len() >= 4096);
    let mut model = ModelRuntime::load_with_options(
        &fixture.model,
        LoadOptions {
            cuda_graph: fixture.cuda_graph.parse().unwrap(),
            prefix_cache_bytes: 0,
            mtp_drafts: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let options = scheduler::Options {
        prefill_budget_ms: 350.,
        ..Default::default()
    };
    let mut rows = vec![];
    for live_decoder in [false, true] {
        let mut long = model
            .start_request(input(&fixture.cases[0], 4), &|| false)
            .unwrap();
        let mut short = model
            .start_request(input(&fixture.cases[1], 24), &|| false)
            .unwrap();
        if live_decoder {
            while short.prefilling {
                model.advance_requests(&mut [&mut short], &options).unwrap();
            }
        }
        let mut output = vec![];
        let mut scores = vec![];
        let mut chunks = vec![];
        let before = model.scheduler_statistics.clone();
        while !long.is_finished() || !short.is_finished() {
            let offset = long.offset;
            let decoder = !short.prefilling && !short.is_finished();
            for step in model
                .advance_requests(&mut [&mut long, &mut short], &options)
                .unwrap()
            {
                if step.request == 0 {
                    output.extend(step.tokens);
                    scores.push(distribution(&mut model, &mut long));
                }
            }
            if long.offset > offset {
                chunks.push((long.offset - offset, decoder));
            }
        }
        assert!(
            chunks.iter().any(|&(n, decoder)| n >= 2048 && !decoder),
            "Native large path lost: {chunks:?}"
        );
        assert!(
            chunks
                .iter()
                .filter(|(_, decoder)| *decoder)
                .all(|(n, _)| *n <= 512)
        );
        if live_decoder {
            assert!(
                model.scheduler_statistics.decode_burst_iterations > before.decode_burst_iterations
            );
        }
        for r in [&mut long, &mut short] {
            model.finish_request(r, false).unwrap();
        }
        let mut baseline = model
            .start_request(input(&fixture.cases[0], 4), &|| false)
            .unwrap();
        while baseline.prefilling {
            model
                .advance_requests(&mut [&mut baseline], &options)
                .unwrap();
        }
        let native_distribution = distribution(&mut model, &mut baseline);
        let cross_partition_kl: f64 = native_distribution
            .iter()
            .zip(&scores[0])
            .map(|(b, a)| b.exp() * (b - a))
            .sum();
        eprintln!("heterogeneous cross-partition first-token KL {cross_partition_kl}");
        assert!(
            cross_partition_kl.is_finite() && cross_partition_kl < 0.05,
            "Interrupted prefill changed the distribution: {cross_partition_kl}, chunks={chunks:?}"
        );
        model.finish_request(&mut baseline, false).unwrap();
        // Match numerical chunk boundaries to isolate request interleaving.
        // The cross-partition check above and this interleaving check cover
        // different failure modes; neither is a BF16 quantization reference.
        let mut baseline = model
            .start_request(input(&fixture.cases[0], 4), &|| false)
            .unwrap();
        for &(chunk, _) in &chunks {
            model
                .with_request(&mut baseline, |m, r| m.advance_prefill(r, chunk, false))
                .unwrap();
        }
        let (mut max_kl, mut delta, mut top3) = (0.0f64, 0., 0);
        for (step, &token) in output.iter().enumerate() {
            let b = distribution(&mut model, &mut baseline);
            let a = &scores[step];
            let kl: f64 = b.iter().zip(a).map(|(b, a)| b.exp() * (b - a)).sum();
            eprintln!(
                "heterogeneous position: live_decoder={live_decoder}, step={step}, token={token}, KL={kl}, NLL_delta={}",
                b[token as usize] - a[token as usize]
            );
            assert!(
                kl.is_finite() && kl < 0.05,
                "Heterogeneous distribution changed: live_decoder={live_decoder}, step={step}, KL={kl}, chunks={chunks:?}"
            );
            max_kl = max_kl.max(kl);
            delta += b[token as usize] - a[token as usize];
            top3 += usize::from(b.iter().filter(|&&p| p > b[token as usize]).count() < 3);
            if step + 1 < output.len() {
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
        assert!(delta / (output.len() as f64) < 0.1 && top3 as f64 / output.len() as f64 >= 0.9);
        let row = json!({"live_decoder":live_decoder,"long_chunks":chunks,"cross_partition_first_token_kl":cross_partition_kl,"max_same_history_kl":max_kl,"mean_nll_delta":delta/output.len() as f64,"selected_in_reference_top3":top3 as f64/output.len() as f64});
        eprintln!("heterogeneous scheduling {row}");
        rows.push(row);
    }
    std::fs::write(
        fixture.output,
        serde_json::to_vec_pretty(&json!({"cases":rows,"scheduler":model.scheduling_statistics()}))
            .unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "Requires native Flash package, 16K decode stress and exclusive GPU lock"]
fn validate_flash_long_generation_reuse() {
    let fixture: Fixture = crate::model::read(&PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    assert!(!fixture.output.exists());
    assert!(fixture.cases.len() >= 2);
    let mut model = ModelRuntime::load_with_options(
        &fixture.model,
        LoadOptions {
            cuda_graph: fixture.cuda_graph.parse().unwrap(),
            prefix_cache_bytes: 2 << 30,
            mtp_drafts: Some(3),
            ..Default::default()
        },
    )
    .unwrap();
    let options = scheduler::Options::default();
    let endpoint = |m: &mut ModelRuntime, source: &GenerationInput| {
        let mut request = m.start_request(input(source, 16384), &|| false).unwrap();
        let mut chunks = vec![];
        while request.prefilling {
            let offset = request.offset;
            m.advance_requests(&mut [&mut request], &options).unwrap();
            if request.offset > offset {
                chunks.push(request.offset - offset);
            }
        }
        let scores = distribution(m, &mut request);
        let ranges = m.prefix_ranges(request.input.len()).unwrap();
        let state = m
            .with_request(&mut request, |m, _| {
                ranges
                    .iter()
                    .map(|(name, range)| {
                        let raw = m
                            .execution
                            .download_bytes(name, range.offset + range.bytes)?;
                        Ok((name.clone(), raw[range.offset..].to_vec()))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()
            })
            .unwrap();
        (request, chunks, scores, state)
    };
    let (mut reference, expected_chunks, expected_scores, expected_state) =
        endpoint(&mut model, &fixture.cases[1]);
    assert!(expected_chunks.contains(&4096));
    model.finish_request(&mut reference, false).unwrap();
    for snapshot in model.prefix_cache.device.clear() {
        model.execution.release_snapshot(snapshot).unwrap();
    }
    let mut stress = model
        .start_request(input(&fixture.cases[0], 16384), &|| false)
        .unwrap();
    // The engine has no transport EOS policy: continuing through EOS is
    // deliberate here so a successful answer still exercises all 16K steps.
    while !stress.is_finished() {
        model
            .advance_requests(&mut [&mut stress], &options)
            .unwrap();
        if stress.generated / 2048 != (stress.generated.saturating_sub(4)) / 2048 {
            eprintln!("long reuse stress: {} committed tokens", stress.generated);
        }
    }
    assert_eq!(stress.generated, 16384);
    assert!(stress.failure().is_none());
    let rounds = stress.mtp.rounds;
    assert!(rounds > 0);
    model.finish_request(&mut stress, true).unwrap();
    let mut rows = vec![];
    for cached in [false, true] {
        let (mut request, chunks, scores, actual_state) = endpoint(&mut model, &fixture.cases[1]);
        if cached {
            assert_eq!(request.prefix.statistics.cached_tokens, request.input.len());
        } else {
            assert_eq!(request.prefix.statistics.cached_tokens, 0);
            assert_eq!(chunks, expected_chunks);
        }
        let kl: f64 = expected_scores
            .iter()
            .zip(&scores)
            .map(|(a, b)| a.exp() * (a - b))
            .sum();
        let changed: Vec<_> = expected_state
            .iter()
            .filter(|(name, bytes)| actual_state.get(*name) != Some(*bytes))
            .map(|(name, _)| name.clone())
            .collect();
        let row = json!({"cached":cached,"chunks":chunks,"kl":kl,"changed_state":changed});
        eprintln!("long generation reuse {row}");
        assert!(
            kl.is_finite() && kl.abs() < 1e-8,
            "Reuse changed target law: {row}"
        );
        assert!(changed.is_empty(), "Reuse changed committed state: {row}");
        rows.push(row);
        model.finish_request(&mut request, true).unwrap();
    }
    for snapshot in model.prefix_cache.device.clear() {
        model.execution.release_snapshot(snapshot).unwrap();
    }
    model.execution.reclaim_idle_graphs().unwrap();
    model.execution.reclaim_idle_state().unwrap();
    assert!(model.reserved_requests.is_empty());
    std::fs::write(
        fixture.output,
        serde_json::to_vec_pretty(&json!({"stress_tokens":16384,"mtp_rounds":rounds,
            "cases":rows,"committed_state_equal":true,"cleanup_passed":true}))
        .unwrap(),
    )
    .unwrap();
}
