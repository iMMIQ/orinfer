use super::*;

#[test]
fn rejection_rows_keep_owner_bonus_and_fresh_draw_identities() {
    use crate::backend::ascend::sampling::{Draw, RejectionProposal};
    use orinfer_model_sdk::architecture::BatchSegment;
    let draw = Draw {
        seed: 20261002,
        step: 17,
        temperature: 1.,
    };
    let readout = Readout {
        draws: [(7, draw.clone()), (2, draw.clone())].into(),
        rejection: [(
            7,
            vec![RejectionProposal {
                row: 112,
                token: 33,
                log_uniform: -0.3,
            }],
        )]
        .into(),
        ..Default::default()
    };
    let layout = Layout::verification(
        vec![
            BatchSegment { slot: 7, tokens: 2 },
            BatchSegment { slot: 2, tokens: 1 },
        ],
        2048,
        32,
    )
    .unwrap();
    let (controls, proposals) = readout.rejection_rows(&layout).unwrap();
    let mut correction = draw.clone();
    correction.seed ^= crate::mtp::CORRECTION_STREAM;
    assert_eq!(
        controls,
        vec![
            correction.control(0).unwrap(),
            draw.control(1).unwrap(),
            draw.control(0).unwrap()
        ]
    );
    assert_eq!(proposals[0].unwrap().row, 112);
    assert_eq!(proposals[0].unwrap().token, 33);
    assert!(proposals[1..].iter().all(Option::is_none));
}

#[test]
fn packet_statistics_distinguish_capture_replay_and_shared_execution() {
    let mut statistics = crate::scheduler::BatchExecutionStatistics::default();
    for timing in [
        Timing {
            seconds: 0.2,
            invalidated: true,
            ..Default::default()
        },
        Timing {
            seconds: 0.1,
            preparation: 0.3,
            replay: true,
            captured: true,
            ..Default::default()
        },
        Timing {
            seconds: 0.1,
            replay: true,
            ..Default::default()
        },
        Timing {
            seconds: 0.15,
            preparation: 0.04,
            shared: true,
            shared_setup: 0.02,
            ..Default::default()
        },
        Timing {
            seconds: 0.14,
            shared: true,
            ..Default::default()
        },
    ] {
        timing.record(&mut statistics);
    }
    assert_eq!(statistics.graph_hits, 1);
    assert_eq!(statistics.graph_misses, 4);
    assert_eq!(statistics.graph_invalidations, 1);
    assert_eq!(statistics.dynamic_graph_captures, 1);
    assert_eq!(statistics.direct_iterations, 3);
    assert_eq!(statistics.shared_graph_hits, 2);
    assert_eq!(statistics.shared_graph_captures, 1);
    assert!((statistics.capture_s - 0.32).abs() < 1e-12);
    assert!((statistics.replay_s - 0.2).abs() < 1e-12);
    assert!((statistics.direct_s - 0.49).abs() < 1e-12);
}

#[test]
fn sampling_rows_keep_owner_positions_and_select_only_raw_outputs() {
    use orinfer_model_sdk::architecture::BatchSegment;
    let draw = crate::backend::ascend::sampling::Draw {
        seed: 20261002,
        step: 4097,
        temperature: 1.0,
    };
    let readout = Readout {
        full: true,
        draws: [(17, draw.clone())].into(),
        full_owners: Some([7].into()),
        ..Default::default()
    };
    let layout = Layout::verification(
        vec![
            BatchSegment {
                slot: 17,
                tokens: 3,
            },
            BatchSegment { slot: 7, tokens: 2 },
        ],
        8,
        32,
    )
    .unwrap();
    let controls = readout.controls(&layout).unwrap();
    let draft_controls = draw.controls(7 * 16160, 3).unwrap();
    for (position, bytes) in draft_controls.as_chunks::<16>().0.iter().enumerate() {
        let actual: [i32; 4] = std::array::from_fn(|i| {
            i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let key = draw.control(position).unwrap();
        assert_eq!(actual, [key[0], key[1], 7 * 16160, key[2]]);
    }
    assert_eq!(
        controls[..3],
        [
            draw.control(0).unwrap(),
            draw.control(1).unwrap(),
            draw.control(2).unwrap()
        ]
    );
    assert_eq!(controls[3..], [[0; 3]; 2]);
    let owners = [(0, 17), (1, 17), (2, 17), (3, 7), (4, 7)];
    assert_eq!(readout.logit_ranges(owners.into_iter()), vec![3..5]);
    assert_eq!(
        Readout::from(true).logit_ranges(owners.into_iter()),
        vec![0..5]
    );
    let reversed = Layout::verification(
        vec![
            BatchSegment { slot: 7, tokens: 2 },
            BatchSegment {
                slot: 17,
                tokens: 3,
            },
        ],
        8,
        32,
    )
    .unwrap();
    assert_eq!(&readout.controls(&reversed).unwrap()[2..], &controls[..3]);
    let invalid = Readout {
        full_owners: None,
        ..readout
    };
    assert!(invalid.controls(&layout).is_err());
}
fn direct(uses: u8) -> CacheState {
    CacheState::Direct {
        uses,
        consecutive: uses,
    }
}
#[test]
fn promotion_waits_for_successful_uses_on_every_rank() {
    assert!(preparation(&[], false).is_err());
    for decode in [false, true] {
        assert_eq!(
            preparation(&[CacheState::Missing, CacheState::Graph], decode).unwrap(),
            (true, false)
        );
        assert_eq!(
            preparation(&[CacheState::Graph, direct(0)], decode).unwrap(),
            (true, true)
        );
        assert_eq!(
            preparation(&[CacheState::Graph; 2], decode).unwrap(),
            (false, true)
        );
    }
    assert_eq!(
        preparation(&[direct(0), direct(1)], true).unwrap(),
        (false, false)
    );
    assert_eq!(preparation(&[direct(1); 2], true).unwrap(), (false, false));
    assert_eq!(
        preparation(&[direct(1), direct(2)], true).unwrap(),
        (false, false)
    );
    assert_eq!(preparation(&[direct(2); 2], true).unwrap(), (false, true));
    let alternating = |uses| CacheState::Direct {
        uses,
        consecutive: 0,
    };
    assert_eq!(
        preparation(&[alternating(1), alternating(2)], true).unwrap(),
        (false, false)
    );
    assert_eq!(
        preparation(&[alternating(2); 2], true).unwrap(),
        (false, true)
    );
    assert_eq!(
        preparation(&[direct(7), direct(8)], false).unwrap(),
        (false, false)
    );
    assert_eq!(
        preparation(&[direct(8), direct(9)], false).unwrap(),
        (false, true)
    );
}
#[test]
fn collective_capture_is_coordinated_after_an_asymmetric_cache_eviction() {
    for statuses in [
        [CacheState::Graph, CacheState::Graph],
        [direct(1), direct(1)],
        [direct(2), direct(2)],
        [direct(7), direct(8)],
        [direct(8), direct(9)],
        [CacheState::Graph, CacheState::Missing],
        [direct(1), CacheState::Graph],
        [CacheState::Missing, CacheState::Missing],
    ]
    .into_iter()
    .flat_map(|states| [(states, false), (states, true)])
    .flat_map(|(states, repeated)| {
        [None, Some(5.), Some(64.)].map(|uses| {
            let budget = uses.map(|uses| CaptureBudget {
                uses,
                max_uses: None,
                direct_s: Some(0.105),
                replay_s: Some(0.070),
                capture_s: Some(0.294),
                slack_s: 1.,
                trace: false,
            });
            (states, repeated, budget)
        })
    })
    .flat_map(|(states, repeated, budget)| {
        [false, true].map(|graphs_enabled| (states, repeated, budget, graphs_enabled))
    }) {
        let (statuses, repeated, budget, graphs_enabled) = statuses;
        std::thread::scope(|scope| {
            let mut peers = Transport::new(Duration::from_secs(5));
            let mut maintained = vec![];
            let plan = if graphs_enabled {
                preparation::plan(&statuses, repeated, budget)
            } else {
                preparation::direct_plan(&statuses)
            }
            .unwrap();
            let action = part_action(&plan);
            let (recapture, prepare_mode) = (action.invalidate, action.prepare);
            for hit in statuses {
                let (send, commands) = mpsc::channel();
                let (reply, receive) = reply_channel();
                let (maintenance, completed) = mpsc::channel();
                maintained.push(maintenance);
                peers.push(Peer { send, receive });
                scope.spawn(move || {
                    assert!(matches!(
                        commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                        Command::GrowCached(_, None)
                    ));
                    reply
                        .send(Ok(Reply::SplitCached(
                            SplitStates::monolithic(hit),
                            true,
                            true,
                        )))
                        .unwrap();
                    if recapture {
                        assert!(matches!(
                            commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                            Command::InvalidateParts(_, true, false, false)
                        ));
                        reply.send(Ok(Reply::Ready)).unwrap();
                    }
                    if let Some(mode) = prepare_mode {
                        assert!(matches!(
                            commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                            Command::PrepareParts(_, sp) if sp.trunk.prepare == Some(mode)
                        ));
                        reply.send(Ok(Reply::Ready)).unwrap();
                    }
                    assert!(matches!(
                        commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                        Command::Forward(_, _, Readout { full: false, .. }, _)
                    ));
                    // Workers cannot complete until host maintenance has run.
                    completed.recv_timeout(Duration::from_secs(5)).unwrap();
                    reply.send(Ok(Reply::Outputs(vec![], false, None))).unwrap();
                });
            }
            let layout = Layout::new(
                vec![orinfer_model_sdk::architecture::BatchSegment {
                    slot: 17,
                    tokens: if repeated { 1 } else { 2 },
                }],
                vec![],
                repeated,
                8,
                2,
            )
            .unwrap();
            assert!(
                forward_with(
                    &peers,
                    layout,
                    vec![vec![0; if repeated { 1 } else { 2 }]],
                    false.into(),
                    budget,
                    || {
                        for maintenance in maintained {
                            maintenance.send(()).unwrap();
                        }
                    },
                    if graphs_enabled {
                        crate::execution::CudaGraphMode::Full
                    } else {
                        crate::execution::CudaGraphMode::Off
                    },
                )
                .unwrap()
                .0
                .is_empty()
            );
        });
    }
}

#[test]
fn split_packet_reuses_trunk_graph_while_building_tail_and_head_direct_without_invalidation() {
    std::thread::scope(|scope| {
        let mut peers = Transport::new(Duration::from_secs(5));
        let split_state = SplitStates {
            trunk: CacheState::Graph,
            tail: Some(CacheState::Missing),
            head: Some(CacheState::Missing),
        };
        for _ in 0..2 {
            let (send, commands) = mpsc::channel();
            let (reply, receive) = reply_channel();
            peers.push(Peer { send, receive });
            scope.spawn(move || {
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::GrowCached(_, None)
                ));
                reply
                    .send(Ok(Reply::SplitCached(split_state, true, true)))
                    .unwrap();
                // Trunk is Graph and Tail/Head are all-Missing -> NO InvalidateParts!
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::PrepareParts(_, sp)
                        if !sp.any_invalidate()
                            && sp.trunk.prepare.is_none()
                            && sp.tail.is_some_and(|a| a.prepare == Some(false))
                            && sp.head.is_some_and(|a| a.prepare == Some(false))
                ));
                reply.send(Ok(Reply::Ready)).unwrap();
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::Forward(_, _, _, _)
                ));
                reply.send(Ok(Reply::Outputs(vec![], false, None))).unwrap();
            });
        }
        let layout = Layout::new(
            vec![
                orinfer_model_sdk::architecture::BatchSegment {
                    slot: 0,
                    tokens: 512,
                },
                orinfer_model_sdk::architecture::BatchSegment { slot: 1, tokens: 1 },
            ],
            vec![0, 1],
            false,
            2048,
            8,
        )
        .unwrap();
        let (_, timing) = forward_with(
            &peers,
            layout,
            vec![vec![0; 512], vec![0; 1]],
            false.into(),
            None,
            || {},
            crate::execution::CudaGraphMode::Full,
        )
        .unwrap();
        assert!(!timing.invalidated);
        assert!(!timing.replay);
        assert!(timing.shared);
    });
}

#[test]
fn asymmetric_save_skipped_rolls_back_owner_lineage_on_all_ranks() {
    std::thread::scope(|scope| {
        let mut peers = Transport::new(Duration::from_secs(5));
        for _ in 0..2 {
            let (send, commands) = mpsc::channel();
            let (reply, receive) = reply_channel();
            peers.push(Peer { send, receive });
            scope.spawn(move || {
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::RollbackSave {
                        owner: 7,
                        snapshot: 42
                    }
                ));
                reply.send(Ok(Reply::Ready)).unwrap();
            });
        }
        let replies = vec![
            Reply::Allocations(BTreeMap::from([(100, 4096)])),
            Reply::SaveSkipped("Insufficient A2 memory".into()),
        ];
        assert!(
            try_combine_allocations_with(&peers, replies, 7, 42)
                .unwrap()
                .is_none()
        );
    });
}

#[test]
fn fused_small_target_routes_decode_target_layouts_onto_verification_family() {
    let fused_domains = [
        (true, 1, 32),
        (false, 1, 12),
        (false, 13, 127),
        (false, 128, 6144),
    ];
    assert!(has_fused_small_target_domain(&fused_domains));
    let legacy_domains = [(true, 1, 32), (false, 1, 31), (false, 32, 4096)];
    assert!(!has_fused_small_target_domain(&legacy_domains));

    let seg = vec![orinfer_model_sdk::architecture::BatchSegment { slot: 7, tokens: 1 }];
    let decode = Layout::new(seg.clone(), vec![0], true, 6144, 32).unwrap();
    let verify = Layout::verification(seg, 6144, 32).unwrap();

    let normalized = normalize_target_layout(decode.clone(), true, 6144);
    assert!(!normalized.decode);
    assert_eq!(normalized.role, verify.role);
    assert_eq!(normalized.segments, verify.segments);
    assert_eq!(normalized.outputs, verify.outputs);
    assert_eq!(normalized.output_positions, verify.output_positions);
    assert_eq!(normalized.decoder_roles, verify.decoder_roles);

    let legacy = normalize_target_layout(decode.clone(), false, 4096);
    assert!(legacy.decode);

    let mut draft = decode;
    draft.role = super::super::PacketRole::Draft;
    assert!(normalize_target_layout(draft, true, 6144).decode);
}

#[test]
fn prewarm_invalidates_all_ranks_when_any_rank_misses_a_graph() {
    let direct = CacheState::Direct {
        uses: 1,
        consecutive: 1,
    };
    let miss_trunk = [
        SplitStates {
            trunk: CacheState::Missing,
            tail: Some(CacheState::Graph),
            head: Some(CacheState::Graph),
        },
        SplitStates {
            trunk: CacheState::Graph,
            tail: Some(CacheState::Graph),
            head: Some(CacheState::Graph),
        },
    ];
    let plan = plan_prewarm_parts(&miss_trunk).unwrap();
    assert!(plan.trunk.invalidate);
    assert_eq!(plan.trunk.prepare, Some(true));
    assert!(!plan.tail.unwrap().invalidate);
    assert_eq!(plan.tail.unwrap().prepare, None);
    assert!(!plan.head.unwrap().invalidate);
    assert_eq!(plan.head.unwrap().prepare, None);

    let mixed_direct_graph = [
        SplitStates::monolithic(direct),
        SplitStates::monolithic(CacheState::Graph),
    ];
    let plan = plan_prewarm_parts(&mixed_direct_graph).unwrap();
    assert!(plan.trunk.invalidate);
    assert_eq!(plan.trunk.prepare, Some(true));

    let mixed_missing_direct = [
        SplitStates::monolithic(CacheState::Missing),
        SplitStates::monolithic(direct),
    ];
    let plan = plan_prewarm_parts(&mixed_missing_direct).unwrap();
    assert!(plan.trunk.invalidate);
    assert_eq!(plan.trunk.prepare, Some(true));

    let all_missing = [SplitStates::monolithic(CacheState::Missing); 2];
    let plan = plan_prewarm_parts(&all_missing).unwrap();
    assert!(!plan.trunk.invalidate);
    assert_eq!(plan.trunk.prepare, Some(true));

    let all_direct = [SplitStates::monolithic(direct); 2];
    let plan = plan_prewarm_parts(&all_direct).unwrap();
    assert!(!plan.trunk.invalidate);
    assert_eq!(plan.trunk.prepare, Some(true));

    // Verify full IPC ordering: GrowCached -> InvalidateParts(trunk only) -> PrepareParts.
    std::thread::scope(|scope| {
        let mut peers = Transport::new(Duration::from_secs(5));
        for state in miss_trunk {
            let (send, commands) = mpsc::channel();
            let (reply, receive) = reply_channel();
            peers.push(Peer { send, receive });
            scope.spawn(move || {
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::GrowCached(..)
                ));
                reply
                    .send(Ok(Reply::SplitCached(state, true, true)))
                    .unwrap();
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::InvalidateParts(_, true, false, false)
                ));
                reply.send(Ok(Reply::Ready)).unwrap();
                assert!(matches!(
                    commands.recv_timeout(Duration::from_secs(5)).unwrap(),
                    Command::PrepareParts(_, sp)
                        if sp.trunk.invalidate
                            && sp.trunk.prepare == Some(true)
                            && sp.tail.is_some_and(|a| !a.invalidate && a.prepare.is_none())
                            && sp.head.is_some_and(|a| !a.invalidate && a.prepare.is_none())
                ));
                reply.send(Ok(Reply::Ready)).unwrap();
            });
        }
        let layout = Layout::new(
            vec![orinfer_model_sdk::architecture::BatchSegment {
                slot: 0,
                tokens: 6144,
            }],
            vec![],
            false,
            6144,
            8,
        )
        .unwrap();
        assert!(capture_prewarm_layout(&peers, &layout).unwrap());
    });
}

#[test]
fn decode_only_graph_mode_keeps_prefill_and_mixed_direct_while_allowing_decode_and_draft() {
    use crate::execution::{CudaGraphMode, ExecutionPhase};
    use orinfer_model_sdk::architecture::BatchSegment;

    let prefill = Layout::new(
        vec![BatchSegment {
            slot: 0,
            tokens: 2439,
        }],
        vec![0],
        false,
        6144,
        8,
    )
    .unwrap();
    assert_eq!(prefill.execution_phase(), ExecutionPhase::Prefill);

    let mut mixed = Layout::new(
        vec![
            BatchSegment {
                slot: 0,
                tokens: 512,
            },
            BatchSegment { slot: 1, tokens: 1 },
        ],
        vec![0, 1],
        false,
        2048,
        8,
    )
    .unwrap();
    mixed.decoder_roles[1] = super::super::replay::Role::Continue;
    assert_eq!(mixed.execution_phase(), ExecutionPhase::Prefill);

    let decode = Layout::new(
        vec![BatchSegment { slot: 0, tokens: 1 }],
        vec![0],
        true,
        8,
        8,
    )
    .unwrap();
    assert_eq!(decode.execution_phase(), ExecutionPhase::Decode);
    let fused_decode = normalize_target_layout(decode.clone(), true, 6144);
    assert!(!fused_decode.decode);
    assert_eq!(fused_decode.execution_phase(), ExecutionPhase::Decode);

    let verify = Layout::verification(vec![BatchSegment { slot: 0, tokens: 6 }], 6144, 8).unwrap();
    assert_eq!(verify.execution_phase(), ExecutionPhase::Decode);

    let mut draft = Layout::new(
        vec![BatchSegment { slot: 0, tokens: 4 }],
        vec![0],
        false,
        64,
        8,
    )
    .unwrap();
    draft.role = super::super::PacketRole::Draft;
    assert_eq!(draft.execution_phase(), ExecutionPhase::Decode);

    let hot = CacheState::Direct {
        uses: 16,
        consecutive: 16,
    };
    let hot_states = [SplitStates::monolithic(hot); 2];
    let prefill_plan =
        plan_split_execution(&prefill, &hot_states, None, CudaGraphMode::DecodeOnly).unwrap();
    assert!(!prefill_plan.capture);
    assert!(!prefill_plan.any_captured);
    assert_eq!(prefill_plan.trunk_plan.reason, "graph_disabled");

    let mixed_plan =
        plan_split_execution(&mixed, &hot_states, None, CudaGraphMode::DecodeOnly).unwrap();
    assert!(!mixed_plan.capture);
    assert!(!mixed_plan.any_captured);
    assert_eq!(mixed_plan.trunk_plan.reason, "graph_disabled");

    let decode_plan =
        plan_split_execution(&fused_decode, &hot_states, None, CudaGraphMode::DecodeOnly).unwrap();
    assert!(decode_plan.capture);
    assert!(decode_plan.any_captured);

    let draft_plan =
        plan_split_execution(&draft, &hot_states, None, CudaGraphMode::DecodeOnly).unwrap();
    assert!(draft_plan.capture);
    assert!(draft_plan.any_captured);
}
