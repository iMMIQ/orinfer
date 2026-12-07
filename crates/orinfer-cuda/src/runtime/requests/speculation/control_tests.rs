use super::*;

fn key(batch: usize) -> Key {
    Key {
        batch,
        context: 8,
        sampling: false,
        prefill: 0,
        shared_work: false,
    }
}
fn candidate(width: usize, expected_tokens: f64, prior_seconds: f64) -> Candidate {
    Candidate {
        width,
        expected_tokens,
        prior_seconds,
        startup_s: 0.,
        remaining_tokens: 4096,
        warm_ready: true,
        review_acceptance: false,
    }
}
fn hot(c: &mut Controller, k: Key, width: usize, seconds: f64, tokens: usize) {
    c.observe(
        k,
        width,
        Measurement {
            seconds,
            tokens,
            preparation_s: 0.,
            warm_ready: true,
        },
    );
}
fn normal(c: &mut Controller, k: Key) {
    for _ in 0..4 {
        hot(c, k, 1, 0.03, k.batch);
    }
}

#[test]
fn acceptance_preserves_conditional_sampling_and_request_identity() {
    let mut a = Acceptance::default();
    a.observe(3, 1);
    assert_eq!(&a.sample_counts()[..7], &[1, 1, 0, 0, 0, 0, 0]);
    assert!(a.expected(2) > 1. && a.expected(2) < 3.);
    a.observe(1, 1);
    assert_eq!(a.sample_counts()[1], 1);
    assert_eq!(Acceptance::default().sample_counts(), &[0; 31]);
}

#[test]
fn successful_acceptance_observations_never_lower_their_own_estimate() {
    let mut a = Acceptance::default();
    a.observe(1, 0);
    for _ in 0..32 {
        let before = a.expected(1);
        a.observe(1, 1);
        assert!(a.expected(1) >= before);
    }
    let before = a.expected(1);
    a.observe(1, 0);
    assert!(a.expected(1) < before);
    assert_eq!(a.sample_counts()[1..], [0; 30]);
}

#[test]
fn cold_shapes_finish_in_width_order_without_mode_readiness_states() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    let plans = [candidate(2, 7., 0.04), candidate(3, 9., 0.05)];
    for _ in 0..4 {
        assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
        hot(&mut c, k, 2, 0.04, 8);
    }
    for _ in 0..4 {
        assert_eq!(c.choose(k, &plans, 0.4), Some((3, true)));
        hot(&mut c, k, 3, 0.05, 12);
    }
    assert_eq!(c.choose(k, &plans, 0.4), Some((3, false)));
}

#[test]
fn global_minimum_is_not_hidden_by_compounding_per_depth_margins() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
        hot(&mut c, k, 3, 0.05, 12);
    }
    let plans = [candidate(2, 6., 0.04), candidate(3, 7.6, 0.05)];
    // Both beat ordinary decoding by more than 2%. The deeper plan is the
    // global minimum even though its incremental improvement is below 2%.
    assert_eq!(c.choose(k, &plans, 0.4), Some((3, false)));
    assert_eq!(c.choose(k, &[plans[1], plans[0]], 0.4), Some((3, false)));
}

#[test]
fn profitable_calibration_does_not_require_a_full_round_of_credit() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    // Priming paid its actual loss from startup. Exhaust the startup pool to
    // exercise continuation using only this workload's marginal savings.
    hot(&mut c, k, 2, 0.04, 4);
    c.budget.startup_spent = c.budget.limit();
    let plans = [candidate(2, 7., 0.04)];
    assert_eq!(c.budget.available(), 0.);
    for _ in 0..3 {
        assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
        hot(&mut c, k, 2, 0.04, 8);
    }
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, false)));
    assert_eq!(c.budget.startup_spent, c.budget.limit());
    // Predicted profit is no grant: one unexpected loss blocks further probes.
    hot(&mut c, k, 3, 0.1, 0);
    assert!(c.budget.balance < 0.);
    assert_eq!(c.choose(k, &[candidate(3, 10., 0.05)], 0.4), None);
}

#[test]
fn draft_lag_needs_full_deadline_and_credit_but_can_pay_back_over_hot_rounds() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
    }
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.1,
            tokens: 8,
            preparation_s: 0.02,
            warm_ready: false,
        },
    );
    let plan = candidate(2, 7., 0.04);
    let cold = Candidate {
        warm_ready: false,
        ..plan
    };
    assert_eq!(c.choose(k, &[plan], 0.05), Some((2, false)));
    assert_eq!(c.choose(k, &[cold], 0.05), None);
    assert_eq!(c.choose(k, &[cold], 0.4), Some((2, false)));
    c.budget.startup_spent = c.budget.limit();
    hot(&mut c, k, 3, 0.1, 0);
    assert!(c.budget.balance < 0.);
    assert_eq!(c.choose(k, &[cold], 0.4), None);
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 3);
    assert!((c.costs.profiles[&k].arms[&2].time.mean() - 0.04).abs() < 1e-12);
    // Clearing the physical lag permits the measured hot path immediately;
    // no controller-owned cooldown or readiness flag needs resetting.
    assert_eq!(c.choose(k, &[plan], 0.4), Some((2, false)));
}

#[test]
fn first_cold_sample_prices_retry_but_allows_consecutive_hot_calibration() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.1,
            tokens: 8,
            preparation_s: 0.02,
            warm_ready: false,
        },
    );
    c.budget.startup_spent = c.budget.limit();
    let plan = candidate(2, 7., 0.04);
    assert_eq!(c.choose(k, &[plan], 0.4), Some((2, true)));
    assert_eq!(
        c.choose(
            k,
            &[Candidate {
                warm_ready: false,
                ..plan
            }],
            0.4
        ),
        None
    );
}

#[test]
fn ordinary_graph_recovery_cannot_mint_exploration_credit() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    let before = c.budget.balance - c.budget.startup_spent;
    c.observe(
        k,
        1,
        Measurement {
            seconds: 0.13,
            tokens: 4,
            preparation_s: 0.2, // Nested timers may overlap; wall time is paid once.
            warm_ready: true,
        },
    );
    let after = c.budget.balance - c.budget.startup_spent;
    assert!((after - before - 0.13 * 0.02 + 0.1).abs() < 1e-12);
    let mut cold = Controller::default();
    cold.observe(
        k,
        1,
        Measurement {
            seconds: 1.,
            tokens: 4,
            preparation_s: 0.9,
            warm_ready: true,
        },
    );
    assert_eq!(cold.budget.startup_spent, 0.);
    assert_eq!(cold.budget.balance, 0.02);
}

#[test]
fn ordinary_latency_allowance_cannot_make_a_lossy_shape_look_profitable() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    hot(&mut c, k, 1, 0.05, 4);
    for _ in 0..3 {
        hot(&mut c, k, 1, 0.03, 4);
    }
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.05, 6);
    }
    let base = c.costs.normal(k).unwrap();
    assert!(base.upper() > 0.05);
    assert!(base.mean() * 6. / 4. < 0.05);
    // The old decision used the larger deadline allowance as its savings
    // baseline, even though actual settlement charged a loss against the mean.
    assert_eq!(c.choose(k, &[candidate(2, 6., 0.05)], 0.4), None);
}

#[test]
fn ordinary_recovery_cannot_inflate_the_speculation_savings_baseline() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.045, 6);
    }
    c.observe(
        k,
        1,
        Measurement {
            seconds: 0.13,
            tokens: 4,
            preparation_s: 0.1,
            warm_ready: true,
        },
    );
    assert!(c.costs.normal(k).unwrap().mean() > 0.04);
    assert_eq!(c.choose(k, &[candidate(2, 6., 0.045)], 0.4), None);
}

#[test]
fn stale_acceptance_gets_a_funded_shallow_review_without_invented_profit() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 4);
        hot(&mut c, k, 3, 0.06, 4);
    }
    let mut shallow = candidate(2, 4.4, 0.04);
    shallow.warm_ready = false;
    let mut deep = candidate(3, 5., 0.06);
    deep.warm_ready = false;
    assert_eq!(c.choose(k, &[shallow, deep], 0.4), None);
    shallow.review_acceptance = true;
    deep.review_acceptance = true;
    // Unused startup subsidy is reserved for cost calibration, not reviews.
    assert_eq!(c.choose(k, &[deep, shallow], 0.4), None);
    for _ in 0..32 {
        hot(&mut c, k, 1, 0.03, 4);
    }
    assert_eq!(c.choose(k, &[deep, shallow], 0.4), Some((2, true)));
    hot(&mut c, k, 4, 0.1, 0);
    c.budget.startup_spent = c.budget.limit();
    // Even an optimistic yield cannot fund a review without enough cash for
    // the excess cost of a single guaranteed ordinary step.
    shallow.expected_tokens = 8.;
    assert_eq!(c.budget.balance, 0.);
    assert_eq!(c.choose(k, &[shallow], 0.4), None);
}

#[test]
fn acceptance_review_skips_shapes_that_cannot_win_at_perfect_acceptance() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.08, 4);
    }
    for _ in 0..100 {
        hot(&mut c, k, 1, 0.03, 4);
    }
    let mut plan = candidate(2, 4.4, 0.08);
    plan.warm_ready = false;
    plan.review_acceptance = true;
    assert!(c.budget.balance > 0.05);
    assert_eq!(c.choose(k, &[plan], 0.4), None);
}

#[test]
fn calibrated_losses_preserve_debt_without_spending_unused_startup_subsidy() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 4);
    }
    let spent = c.budget.startup_spent;
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.1,
            tokens: 4,
            preparation_s: 0.06,
            warm_ready: false,
        },
    );
    assert!(c.budget.balance < -0.06);
    assert_eq!(c.budget.startup_spent, spent);
    assert!(c.budget.available() > 0.);
    let cold = Candidate {
        warm_ready: false,
        ..candidate(2, 8., 0.04)
    };
    assert_eq!(c.choose(k, &[cold], 0.4), None);
    // Unknown arithmetic may still use the bounded calibration pool.
    assert_eq!(
        c.choose(k, &[candidate(3, 10., 0.05)], 0.4),
        Some((3, true))
    );
    assert_eq!(c.budget.startup_spent, spent);
}
#[test]
fn preparation_is_charged_once_and_never_counted_as_hot_arithmetic() {
    let mut c = Controller::default();
    let k = key(1);
    normal(&mut c, k);
    let plans = [candidate(2, 1.8, 0.04)];
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
    let before = c.budget.balance - c.budget.startup_spent;
    assert_eq!(
        c.observe(
            k,
            2,
            Measurement {
                seconds: 0.08,
                preparation_s: 0.04,
                tokens: 2,
                warm_ready: false
            }
        ),
        None
    );
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 0);
    let after = c.budget.balance - c.budget.startup_spent;
    assert!((after - before - 0.06 + 0.08).abs() < 1e-12);
    for _ in 0..4 {
        assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
        hot(&mut c, k, 2, 0.04, 2);
    }
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, false)));
}

#[test]
fn zero_yield_is_real_loss_without_a_timing_or_acceptance_sample() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    let before = c.budget.balance - c.budget.startup_spent;
    assert_eq!(
        c.observe(
            k,
            2,
            Measurement {
                seconds: 0.05,
                tokens: 0,
                preparation_s: 0.,
                warm_ready: true
            }
        ),
        None
    );
    let after = c.budget.balance - c.budget.startup_spent;
    assert!((after - before + 0.05).abs() < 1e-12);
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 0);
}

#[test]
fn context_and_membership_changes_cannot_reset_budget_or_debt() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    let plans = [candidate(2, 7., 0.04)];
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.6,
            preparation_s: 0.2,
            tokens: 0,
            warm_ready: false,
        },
    );
    let spent = c.budget.startup_spent;
    assert_eq!(spent, 0.4);
    for context in 9..15 {
        let other = Key { context, ..k };
        normal(&mut c, other);
        assert_eq!(c.choose(other, &plans, 0.4), None);
        assert_eq!(c.budget.startup_spent, spent);
    }
}

#[test]
fn concurrent_sampling_prefers_ordinary_only_after_calibrated_rejection() {
    let mut c = Controller::default();
    let k = Key {
        sampling: true,
        shared_work: true,
        ..key(4)
    };
    normal(&mut c, k);
    assert!(!c.concurrent_sampling_prefers_ordinary());
    // Calibrate width=2 as slower than ordinary for the realized yield.
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.06, 5);
    }
    let lossy = [candidate(2, 5.0, 0.06)];
    for _ in 0..7 {
        assert_eq!(c.choose(k, &lossy, 0.4), None);
        assert!(!c.concurrent_sampling_prefers_ordinary());
    }
    assert_eq!(c.choose(k, &lossy, 0.4), None);
    assert!(c.concurrent_sampling_prefers_ordinary());
    // A genuinely profitable concurrent sampled selection resets the preference.
    let profitable = [candidate(2, 9.0, 0.06)];
    assert_eq!(c.choose(k, &profitable, 0.4), Some((2, false)));
    assert!(!c.concurrent_sampling_prefers_ordinary());
}

#[test]
fn amortized_startup_cost_rejects_short_unprofitable_concurrent_mtp() {
    let mut c = Controller::default();
    let k = Key {
        sampling: true,
        shared_work: true,
        ..key(4)
    };
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 3, 0.058, 8);
    }
    // Marginally faster steady state (0.058/8.2 = 0.00707 < 0.00735) is rejected
    // once amortized prefill MTP warm cost (+0.006s/round) is included.
    let short_output = [Candidate {
        startup_s: 0.006,
        ..candidate(3, 8.2, 0.058)
    }];
    for _ in 0..8 {
        assert_eq!(c.choose(k, &short_output, 0.4), None);
    }
    assert!(c.concurrent_sampling_prefers_ordinary());
    // Long outputs amortize the same prefill warm cost to near zero and keep MTP active.
    let long_output = [Candidate {
        startup_s: 0.0002,
        ..candidate(3, 8.2, 0.058)
    }];
    assert_eq!(c.choose(k, &long_output, 0.4), Some((3, false)));
    assert!(!c.concurrent_sampling_prefers_ordinary());
}

#[test]
fn earned_model_credit_funds_new_shapes_without_copying_timings() {
    let mut c = Controller::default();
    let one = key(1);
    normal(&mut c, one);
    for _ in 0..100 {
        hot(&mut c, one, 2, 0.01, 2);
    }
    c.budget.startup_spent = c.budget.limit();
    let many = key(4);
    normal(&mut c, many);
    assert!(!c.costs.profiles[&many].arms.contains_key(&2));
    assert_eq!(
        c.choose(many, &[candidate(2, 7., 0.09)], 0.4),
        Some((2, true))
    );
    hot(&mut c, many, 2, 0.6, 0);
    assert!(c.budget.balance < 0.);
    let shared = Key {
        shared_work: true,
        ..one
    };
    normal(&mut c, shared);
    assert!(!c.costs.profiles[&shared].arms.contains_key(&2));
    assert_eq!(c.choose(shared, &[candidate(2, 1.8, 0.04)], 0.4), None);
}

#[test]
fn startup_is_one_bounded_model_lifetime_pool() {
    let mut c = Controller::default();
    for batch in 1..20 {
        let k = key(batch);
        normal(&mut c, k);
        // Selection itself does not allocate or consume money.
        let before = c.budget.startup_spent;
        let _ = c.choose(k, &[candidate(2, batch as f64 * 1.8, 0.04)], 0.4);
        assert_eq!(c.budget.startup_spent, before);
        hot(&mut c, k, 2, 0.05, 0);
        assert!(c.budget.startup_spent <= c.budget.limit());
    }
    assert_eq!(c.budget.startup_spent, 0.4);
}

#[test]
fn profile_eviction_preserves_workload_debt_and_startup_history() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    hot(&mut c, k, 2, 0.8, 0);
    let balance = c.budget.balance;
    for context in 10..270 {
        hot(&mut c, Key { context, ..k }, 1, 0.03, 4);
    }
    assert_eq!(c.costs.profiles.len(), 256);
    assert!(!c.costs.profiles.contains_key(&k));
    assert!(c.budget.balance < 0.);
    assert!((c.budget.balance - balance - 260. * 0.03 * 0.02).abs() < 1e-12);
    normal(&mut c, k);
    assert_eq!(c.choose(k, &[candidate(2, 7., 0.04)], 0.4), None);
    assert_eq!(c.budget.startup_spent, 0.4);
}

#[test]
fn timing_samples_survive_transient_execution_cost_changes() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
    }
    let before = c.costs.profiles[&k].arms[&2].time.samples();
    hot(&mut c, k, 2, 0.045, 7);
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), before + 1);
    assert_eq!(
        c.choose(k, &[candidate(2, 7., 0.04)], 0.4),
        Some((2, false))
    );
}
#[test]
fn measured_goodput_uses_current_request_yield_instead_of_training_yield() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 4);
        hot(&mut c, k, 3, 0.06, 4);
    }
    assert_eq!(
        c.choose(k, &[candidate(2, 7., 0.04), candidate(3, 8., 0.06)], 0.4),
        Some((2, false))
    );
    assert_eq!(
        c.choose(k, &[candidate(2, 4.1, 0.04), candidate(3, 11., 0.06)], 0.4),
        Some((3, false))
    );
    assert_eq!(
        c.choose(k, &[candidate(2, 4.1, 0.04), candidate(3, 4.2, 0.06)], 0.4),
        None
    );
}
#[test]
fn stale_probe_refreshes_once_without_resetting_samples() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
    }
    for _ in 0..REFRESH_AFTER {
        hot(&mut c, k, 1, 0.03, 4);
    }
    let plans = [candidate(2, 7., 0.04)];
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
    hot(&mut c, k, 2, 0.04, 8);
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 4);
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, false)));
}
#[test]
fn latency_and_short_tails_gate_probes_and_measured_choices() {
    let mut c = Controller::default();
    let k = key(1);
    normal(&mut c, k);
    let mut plan = candidate(2, 1.8, 0.04);
    assert_eq!(c.choose(k, &[plan], 0.01), None);
    assert_eq!(c.choose(k, &[plan], f64::NAN), None);
    plan.remaining_tokens = 2;
    assert_eq!(c.choose(k, &[plan], 0.4), None);
    plan.remaining_tokens = 100;
    assert_eq!(c.choose(k, &[plan], 0.4), Some((2, true)));
}
#[test]
fn invalid_feedback_cannot_poison_costs_or_budget() {
    let mut c = Controller::default();
    let k = key(1);
    for seconds in [0., -0.1, f64::NAN, f64::INFINITY] {
        c.observe(
            k,
            2,
            Measurement {
                seconds,
                preparation_s: 0.,
                tokens: 2,
                warm_ready: true,
            },
        );
    }
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.03,
            preparation_s: f64::NAN,
            tokens: 2,
            warm_ready: false,
        },
    );
    assert!(c.costs.profiles.is_empty());
    assert_eq!(c.budget.balance, 0.);
}
#[test]
fn graph_metadata_is_not_a_timing_reset_or_a_preparation_charge() {
    use crate::scheduler::BatchExecutionStatistics;
    let before = BatchExecutionStatistics::default();
    let mut after = BatchExecutionStatistics {
        graph_capture_deferrals: 1,
        graph_evictions: 1,
        graph_invalidations: 2,
        direct_iterations: 1,
        graph_hits: 1,
        ..Default::default()
    };
    assert_eq!(after.preparation_s_since(before), 0.);
    after.capture_s = 0.01;
    after.kernel_load_s = 0.02;
    after.workspace_mapping_s = 0.03;
    assert!((after.preparation_s_since(before) - 0.06).abs() < 1e-12);
    assert_eq!(after.preparation_s_since(after), 0.);
}

#[test]
fn default_runtime_prior_can_bootstrap_without_cold_debt_state() {
    let mut c = Controller::default();
    let k = key(1);
    for _ in 0..4 {
        hot(&mut c, k, 1, 0.012, 1);
    }
    let plans = [
        candidate(2, 1.7, 0.012 + 0.055),
        candidate(3, 2.19, 0.012 + 2. * 0.055),
    ];
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
    assert_eq!(c.budget.startup_spent, 0.);
    // Unexpected materialization cost is paid from the common pool as it
    // occurs; unused startup money remains available to other workloads.
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.22,
            preparation_s: 0.20,
            tokens: 2,
            warm_ready: false,
        },
    );
    let spent = c.budget.startup_spent;
    assert!(spent > 0.19 && spent < 0.2);
    for _ in 0..4 {
        assert_eq!(c.choose(k, &plans, 0.4), Some((2, true)));
        hot(&mut c, k, 2, 0.015, 2);
        assert_eq!(c.budget.startup_spent, spent);
    }
}

#[test]
fn many_new_shapes_cannot_reset_global_credit_or_debt() {
    let mut c = Controller::default();
    let one = key(1);
    normal(&mut c, one);
    hot(&mut c, one, 2, 2., 0);
    assert_eq!(c.budget.startup_spent, c.budget.limit());
    for batch in 1..=300 {
        let k = key(batch);
        normal(&mut c, k);
        assert_eq!(
            c.choose(k, &[candidate(2, batch as f64 * 1.8, 0.04)], 0.4),
            None
        );
    }
    assert!(c.budget.balance < 0.);
    assert_eq!(c.budget.startup_spent, c.budget.limit());
    assert_eq!(c.costs.profiles.len(), 256);
}
#[test]
fn fixed_diagnostic_policy_obeys_legal_shapes_and_slack() {
    let mut c = Controller {
        single_policy: SinglePolicy::Fixed(4),
        ..Default::default()
    };
    let plans = [candidate(2, 1.5, 0.03), candidate(3, 2., 0.04)];
    assert_eq!(c.choose(key(1), &plans, 0.4), Some((3, false)));
    assert_eq!(c.choose(key(1), &plans, 0.01), None);
    assert_eq!(c.choose(key(2), &plans, 0.4), None);
}

#[test]
fn unprepared_execution_is_billed_without_poisoning_steady_costs() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..4 {
        c.observe(
            k,
            2,
            Measurement {
                seconds: 0.08,
                tokens: 7,
                preparation_s: 0.,
                warm_ready: false,
            },
        );
    }
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 0);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
    }
    let before = c.costs.profiles[&k].arms[&2].time.mean();
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.09,
            tokens: 6,
            preparation_s: 0.,
            warm_ready: false,
        },
    );
    let cost = &c.costs.profiles[&k].arms[&2];
    assert_eq!(cost.time.samples(), 3);
    assert_eq!(cost.time.mean(), before);
    assert_eq!(cost.mean(), cost.time.mean());
    assert!(cost.transition_s > 0.);
    assert_eq!(
        c.choose(k, &[candidate(2, 7., 0.04)], 0.4),
        Some((2, false))
    );
}

#[test]
fn catchup_at_a_context_boundary_does_not_poison_the_cheaper_width() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    c.observe(
        k,
        2,
        Measurement {
            seconds: 0.062,
            tokens: 8,
            preparation_s: 0.,
            warm_ready: false,
        },
    );
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.039, 8);
        hot(&mut c, k, 3, 0.057, 12);
    }
    assert_eq!(c.costs.profiles[&k].arms[&2].time.samples(), 3);
    assert!((c.costs.profiles[&k].arms[&2].time.mean() - 0.039).abs() < 1e-12);
    assert_eq!(
        c.choose(k, &[candidate(2, 7.6, 0.05), candidate(3, 9.6, 0.06)], 0.4),
        Some((2, false))
    );
}

#[test]
fn one_cold_execution_cannot_inflate_the_ordinary_baseline() {
    let mut c = Controller::default();
    let k = key(4);
    hot(&mut c, k, 1, 0.105, 4);
    assert_eq!(c.costs.normal(k).unwrap().time.samples(), 0);
    for _ in 0..3 {
        hot(&mut c, k, 1, 0.042, 4);
    }
    assert_eq!(c.costs.normal(k).unwrap().time.samples(), 3);
    assert!((c.costs.normal(k).unwrap().mean() - 0.042).abs() < 1e-12);
}
#[test]
fn ordinary_baseline_is_refreshed_without_discarding_speculative_samples() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    for _ in 0..REFRESH_AFTER {
        hot(&mut c, k, 2, 0.04, 8);
    }
    let plans = [candidate(2, 7., 0.04)];
    assert_eq!(c.choose(k, &plans, 0.4), None);
    hot(&mut c, k, 1, 0.03, 4);
    assert_eq!(c.choose(k, &plans, 0.4), Some((2, false)));
    assert_eq!(
        c.costs.profiles[&k].arms[&2].time.samples(),
        REFRESH_AFTER - 1
    );
}

#[test]
fn aggregate_progress_is_optimized_within_the_decode_deadline() {
    let mut c = Controller::default();
    let k = key(4);
    for _ in 0..4 {
        hot(&mut c, k, 1, 0.04, 4);
        hot(&mut c, k, 2, 0.05, 8);
    }
    assert_eq!(
        // One owner's 1.1-token expectation does not replace the whole
        // cohort's total 7.1-token progress. Its actual deadline still binds.
        c.choose(k, &[candidate(2, 7.1, 0.05)], 0.4),
        Some((2, false))
    );
    assert_eq!(c.choose(k, &[candidate(2, 7.1, 0.05)], 0.04), None);
}

#[test]
fn latency_utility_averages_request_tpot_without_a_worst_owner_veto() {
    let near_uniform = [1.546, 1.969, 1.943, 1.969];
    assert!(progress(near_uniform.into_iter(), 4, true) > 7.3);
    assert_eq!(progress([2.; 4].into_iter(), 4, true), 8.);
    assert_eq!(progress([2.].into_iter(), 1, true), 2.);
    let skewed = [1.1, 3., 3., 3.];
    let latency = progress(skewed.into_iter(), 4, true);
    let throughput = progress(skewed.into_iter(), 4, false);
    let mut c = Controller::default();
    let k = key(4);
    for _ in 0..4 {
        hot(&mut c, k, 1, 0.04, 4);
        hot(&mut c, k, 4, 0.09, 10);
    }
    assert_eq!(
        c.choose(k, &[candidate(4, throughput, 0.09)], 0.4),
        Some((4, false))
    );
    assert_eq!(c.choose(k, &[candidate(4, latency, 0.09)], 0.4), None);
}

#[test]
fn prefill_calibration_shares_model_budget_and_retains_actual_debt() {
    let mut c = Controller::default();
    c.set_calibration_limit(0.4);
    c.settle_action(0.7, 0.2, true, true);
    assert!((c.budget.startup_spent - 0.4).abs() < 1e-12);
    assert!((c.exploration_credit(true) + 0.1).abs() < 1e-12);
    // A new shape cannot reset the one model-lifetime pool.
    c.settle_action(0.3, 0.2, true, true);
    assert!((c.exploration_credit(true) + 0.2).abs() < 1e-12);
    c.earn_ordinary(5., 0.);
    assert!((c.exploration_credit(true) + 0.1).abs() < 1e-12);
}

#[test]
fn unmeasured_prefill_baseline_never_funds_other_probes() {
    let mut c = Controller::default();
    c.settle_action(0.1, 1., false, true);
    assert_eq!(c.budget.balance, 0.);
    assert_eq!(c.budget.startup_spent, 0.);
}

#[test]
fn mixed_prefill_and_speculation_settle_the_complete_action_once() {
    let mut c = Controller::default();
    let alternative = super::super::super::cost::Alternative {
        prefill_s: 1.,
        decode_s: 0.04,
        decoders: 4,
        measured: true,
        calibrating: false,
        probing: false,
    };
    c.observe_with_alternative(
        key(4),
        2,
        Measurement {
            seconds: 1.1,
            tokens: 12,
            preparation_s: 0.,
            warm_ready: true,
        },
        Some(alternative),
    );
    // Prompt work is paid once, decode work uses actual accepted tokens.
    assert!((c.budget.balance - 0.02).abs() < 1e-12);
    assert_eq!(c.budget.startup_spent, 0.);
    c.observe_with_alternative(
        key(4),
        2,
        Measurement {
            seconds: 0.3,
            tokens: 0,
            preparation_s: 0.,
            warm_ready: true,
        },
        Some(super::super::super::cost::Alternative {
            prefill_s: 0.1,
            ..alternative
        }),
    );
    assert!((c.budget.balance - c.budget.startup_spent + 0.18).abs() < 1e-12);
}

#[test]
fn ordinary_preparation_does_not_earn_hot_execution_credit() {
    let mut c = Controller::default();
    c.earn_ordinary(2., 2.);
    assert_eq!(c.budget.balance, 0.);
    c.earn_ordinary(2., 1.);
    assert!((c.budget.balance - 0.02).abs() < 1e-12);
}

#[test]
fn waiting_prefill_defers_new_mtp_probes_but_keeps_profitable_execution() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    c.calibrate_prefill((3, 663, 262144, 771), Some(0.));
    let shallow = candidate(2, 8., 0.04);
    assert_eq!(c.choose(k, &[shallow], 0.4), None);
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 8);
    }
    let deep = candidate(3, 12., 0.05);
    // A mature price for another geometry cannot release the waiting action.
    c.calibrate_prefill((2, 442, 131072, 514), None);
    assert_eq!(c.choose(k, &[shallow, deep], 0.4), Some((2, false)));
    let review = Candidate {
        review_acceptance: true,
        ..shallow
    };
    assert_eq!(c.choose(k, &[review], 0.4), None);
    c.calibrate_prefill((3, 663, 262144, 771), None);
    assert_eq!(c.choose(k, &[shallow, deep], 0.4), Some((3, true)));
}

#[test]
fn prefill_calibration_priority_expires_without_resetting_the_ledger() {
    let mut c = Controller::default();
    let k = key(4);
    normal(&mut c, k);
    c.calibrate_prefill((3, 663, 262144, 771), Some(0.));
    let before = c.budget.startup_spent;
    for _ in 0..REFRESH_AFTER {
        hot(&mut c, k, 1, 0.03, 4);
    }
    assert_eq!(c.choose(k, &[candidate(2, 8., 0.04)], 0.4), Some((2, true)));
    assert_eq!(c.budget.startup_spent, before);
}

#[test]
fn mixed_mtp_does_not_multiply_prompt_work_into_its_savings() {
    for (seconds, expected) in [(1.2, None), (1.06, Some((2, false)))] {
        let mut c = Controller::default();
        let decoder = key(4);
        let mixed = Key {
            prefill: 221,
            ..decoder
        };
        for _ in 0..4 {
            hot(&mut c, decoder, 1, 0.04, 4);
        }
        for _ in 0..4 {
            hot(&mut c, mixed, 1, 1.04, 4);
        }
        for _ in 0..4 {
            hot(&mut c, mixed, 2, seconds, 8);
        }
        // The alternative is 1.04 + 0.04, never 1.04 * 2.
        assert_eq!(c.choose(mixed, &[candidate(2, 8., seconds)], 2.), expected);
        if expected.is_none() {
            assert!(c.budget.balance - c.budget.startup_spent < 0.);
        }
    }
}

#[test]
fn mixed_mtp_waits_for_a_standalone_decode_baseline() {
    let mut c = Controller::default();
    let decoder = key(4);
    let mixed = Key {
        prefill: 221,
        ..decoder
    };
    for _ in 0..4 {
        hot(&mut c, mixed, 1, 1.04, 4);
    }
    for _ in 0..4 {
        hot(&mut c, mixed, 2, 1.06, 8);
    }
    assert_eq!(c.choose(mixed, &[candidate(2, 8., 1.06)], 2.), None);
    for _ in 0..4 {
        hot(&mut c, decoder, 1, 0.04, 4);
    }
    assert_eq!(
        c.choose(mixed, &[candidate(2, 8., 1.06)], 2.),
        Some((2, false))
    );
}

#[test]
fn unwarmed_ordinary_fallback_does_not_trip_concurrent_sampling_streak() {
    let mut c = Controller::default();
    let k = Key {
        sampling: true,
        ..key(4)
    };
    for _ in 0..4 {
        hot(&mut c, k, 1, 0.03, 4);
    }
    for _ in 0..4 {
        hot(&mut c, k, 2, 0.04, 6);
    }
    let unwarmed = Candidate {
        warm_ready: false,
        ..candidate(2, 4.5, 0.04)
    };
    for _ in 0..12 {
        assert_eq!(c.choose(k, &[unwarmed], 2.), None);
    }
    assert!(!c.concurrent_sampling_prefers_ordinary());

    let warmed_slow = Candidate {
        warm_ready: true,
        ..candidate(2, 4.5, 0.04)
    };
    for _ in 0..8 {
        assert_eq!(c.choose(k, &[warmed_slow], 2.), None);
    }
    assert!(c.concurrent_sampling_prefers_ordinary());
}
