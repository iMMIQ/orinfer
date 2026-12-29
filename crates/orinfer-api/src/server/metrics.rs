//! Request wall phases and runtime counters for bounded serving diagnostics.
use super::*;
use std::fmt::Write;
const LIMITS: [f64; 16] = [
    0.001,
    0.01,
    0.1,
    0.5,
    1.,
    2.,
    5.,
    10.,
    20.,
    30.,
    60.,
    120.,
    300.,
    600.,
    1800.,
    f64::INFINITY,
];
#[derive(Clone, Default)]
struct Histogram {
    count: u64,
    sum: f64,
    buckets: [u64; 16],
}
impl Histogram {
    fn observe(&mut self, value: f64) {
        debug_assert!(value.is_finite() && value >= 0.);
        self.count += 1;
        self.sum += value;
        for (limit, bucket) in LIMITS.iter().zip(&mut self.buckets) {
            if value <= *limit {
                *bucket += 1;
            }
        }
    }
    fn render(&self, out: &mut String, name: &str, label: &str) {
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (limit, count) in LIMITS.iter().zip(self.buckets) {
            let bound = if limit.is_infinite() {
                "+Inf".into()
            } else {
                limit.to_string()
            };
            let _ = writeln!(out, "{name}_bucket{{{label},le=\"{bound}\"}} {count}");
        }
        let _ = writeln!(
            out,
            "{name}_sum{{{label}}} {}\n{name}_count{{{label}}} {}",
            self.sum, self.count
        );
    }
}
#[derive(Clone, Default)]
pub(super) struct Measurements {
    histograms: [Histogram; 8],
    prompt_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
}
pub(super) struct Completed {
    pub queue_s: f64,
    pub first_s: f64,
    pub last_s: f64,
    pub complete_s: f64,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
}
impl Measurements {
    pub fn observe(&mut self, timing: Completed, prefix: &orinfer_engine::prefix::Statistics) {
        let values = [
            timing.queue_s,
            (timing.first_s - timing.queue_s).max(0.),
            (timing.last_s - timing.first_s).max(0.),
            (timing.complete_s - timing.last_s).max(0.),
            timing.first_s,
            timing.complete_s,
            prefix.restore_s,
            prefix.store_s,
        ];
        for (histogram, value) in self.histograms.iter_mut().zip(values) {
            histogram.observe(value);
        }
        self.prompt_tokens += timing.prompt_tokens as u64;
        self.cached_tokens += prefix.cached_tokens as u64;
        self.output_tokens += timing.output_tokens as u64;
    }
    pub fn snapshot(&self) -> Value {
        let avg_ms = |idx: usize| -> f64 {
            let h = &self.histograms[idx];
            if h.count == 0 {
                0.0
            } else {
                (h.sum / h.count as f64) * 1000.0
            }
        };
        let hit_ratio = if self.prompt_tokens == 0 {
            0.0
        } else {
            self.cached_tokens as f64 / self.prompt_tokens as f64
        };
        json!({
            "completed_requests": self.histograms[5].count,
            "prompt_tokens_total": self.prompt_tokens,
            "cached_prompt_tokens_total": self.cached_tokens,
            "generated_tokens_total": self.output_tokens,
            "prefix_cache_hit_ratio": hit_ratio,
            "queue_avg_ms": avg_ms(0),
            "prefill_avg_ms": avg_ms(1),
            "decode_avg_ms": avg_ms(2),
            "ttft_avg_ms": avg_ms(4),
            "latency_avg_ms": avg_ms(5),
        })
    }
    fn render(
        &self,
        model: &str,
        active: usize,
        queued: usize,
        statistics: &orinfer_engine::scheduler::Statistics,
    ) -> String {
        let escaped = crate::http::escape_prometheus_label(model);
        let label = format!("model=\"{escaped}\"");
        let mut out = String::with_capacity(4096);
        for (histogram, name) in self.histograms.iter().zip([
            "queue",
            "prefill",
            "decode",
            "finalize",
            "time_to_first_token",
            "latency",
            "prefix_restore",
            "prefix_store",
        ]) {
            histogram.render(&mut out, &format!("orinfer_request_{name}_seconds"), &label);
        }
        for (name, value) in [
            ("orinfer_prompt_tokens_total", self.prompt_tokens),
            ("orinfer_cached_prompt_tokens_total", self.cached_tokens),
            ("orinfer_generated_tokens_total", self.output_tokens),
            (
                "orinfer_prefill_tokens_total",
                statistics.prefill_tokens as u64,
            ),
            (
                "orinfer_decode_tokens_total",
                statistics.decode_tokens as u64,
            ),
            (
                "orinfer_admission_deferrals_total",
                statistics.admission_deferrals as u64,
            ),
        ] {
            let _ = writeln!(out, "# TYPE {name} counter\n{name}{{{label}}} {value}");
        }
        for (name, value) in [
            ("orinfer_requests_running", active),
            ("orinfer_requests_waiting", queued),
        ] {
            let _ = writeln!(out, "# TYPE {name} gauge\n{name}{{{label}}} {value}");
        }
        for (name, value) in [
            ("orinfer_compute_seconds_total", statistics.compute_s),
            ("orinfer_batch_plan_seconds_total", statistics.batch_plan_s),
            (
                "orinfer_admission_seconds_total",
                statistics.request_start_s,
            ),
            (
                "orinfer_prefix_restore_seconds_total",
                statistics.prefix_restore_s,
            ),
        ] {
            let _ = writeln!(out, "# TYPE {name} counter\n{name}{{{label}}} {value}");
        }
        if let Some(health) = &statistics.backend_health {
            if let Some(ratio) = health.kv_cache_usage_ratio
                && ratio.is_finite()
            {
                let clamped = ratio.clamp(0.0, 1.0);
                let _ = writeln!(
                    out,
                    "# TYPE orinfer_kv_cache_usage_ratio gauge\norinfer_kv_cache_usage_ratio{{{label}}} {clamped}"
                );
            }
            for (name, value) in [
                (
                    "orinfer_device_rank_free_bytes_min",
                    health.min_rank_free_bytes,
                ),
                (
                    "orinfer_device_rank_free_bytes_max",
                    health.max_rank_free_bytes,
                ),
                (
                    "orinfer_prefix_cache_device_entries",
                    health.device_prefix_entries,
                ),
                (
                    "orinfer_prefix_cache_device_bytes",
                    health.device_prefix_bytes,
                ),
                (
                    "orinfer_prefix_cache_host_entries",
                    health.host_prefix_entries,
                ),
                ("orinfer_prefix_cache_host_bytes", health.host_prefix_bytes),
                ("orinfer_dspark_cost_cells", health.dspark_cost_cells),
            ] {
                let _ = writeln!(out, "# TYPE {name} gauge\n{name}{{{label}}} {value}");
            }
            for (name, value) in [
                (
                    "orinfer_prefix_cache_host_evict_max_seconds",
                    health.host_evict_max_s,
                ),
                (
                    "orinfer_dspark_budget_balance_seconds",
                    health.dspark_budget_balance_s,
                ),
            ] {
                let _ = writeln!(out, "# TYPE {name} gauge\n{name}{{{label}}} {value}");
            }
            for (name, value) in [
                (
                    "orinfer_prefix_cache_evictions_total",
                    health.prefix_evictions,
                ),
                (
                    "orinfer_prefix_cache_host_evictions_total",
                    health.host_prefix_evictions,
                ),
                (
                    "orinfer_prefix_cache_save_skips_total",
                    health.prefix_save_skips,
                ),
                ("orinfer_program_reclaims_total", health.program_reclaims),
                (
                    "orinfer_sampling_request_failures_total",
                    health.sampling_request_failures,
                ),
            ] {
                let _ = writeln!(out, "# TYPE {name} counter\n{name}{{{label}}} {value}");
            }
        }
        out
    }
}
pub(super) async fn endpoint(State(state): State<Service>, headers: HeaderMap) -> Response {
    if !authorized(&state, &headers) {
        state
            .activity
            .http_counters
            .observe_status(StatusCode::UNAUTHORIZED);
        return error(StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    let measurements = match state.activity.measurements.lock() {
        Ok(value) => value.clone(),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "Metrics unavailable"),
    };
    let statistics = state
        .activity
        .statistics
        .lock()
        .map(|value| value.clone())
        .unwrap_or_default();
    let escaped = crate::http::escape_prometheus_label(&state.model);
    let label = format!("model=\"{escaped}\"");
    let mut body = measurements.render(
        &state.model,
        state.activity.active.load(Ordering::Relaxed),
        state.activity.queued.load(Ordering::Relaxed),
        &statistics,
    );
    state.activity.http_counters.render(&mut body, &label);
    let prep = state.preparation.snapshot();
    for (name, value) in [
        ("orinfer_preparation_requests_total", prep.requests as u64),
        ("orinfer_preparation_failures_total", prep.failures as u64),
    ] {
        let _ = writeln!(body, "# TYPE {name} counter\n{name}{{{label}}} {value}");
    }
    for (name, value) in [
        (
            "orinfer_preparation_memory_wait_seconds_total",
            prep.timing.memory_wait_s,
        ),
        (
            "orinfer_preparation_worker_wait_seconds_total",
            prep.timing.worker_wait_s,
        ),
        (
            "orinfer_preparation_normalize_seconds_total",
            prep.timing.normalize_s,
        ),
        (
            "orinfer_preparation_render_seconds_total",
            prep.timing.render_s,
        ),
        (
            "orinfer_preparation_tokenize_seconds_total",
            prep.timing.tokenize_s,
        ),
        (
            "orinfer_preparation_total_seconds_total",
            prep.timing.prepare_s,
        ),
    ] {
        let _ = writeln!(body, "# TYPE {name} counter\n{name}{{{label}}} {value}");
    }
    let img = state.preparation.images.snapshot();
    for (name, value) in [
        ("orinfer_image_cache_resident_bytes", img.resident_bytes),
        ("orinfer_image_cache_entries", img.entries),
    ] {
        let _ = writeln!(body, "# TYPE {name} gauge\n{name}{{{label}}} {value}");
    }
    for (name, value) in [
        ("orinfer_image_cache_hits_total", img.hits),
        ("orinfer_image_cache_misses_total", img.misses),
        (
            "orinfer_image_cache_reference_hits_total",
            img.reference_hits,
        ),
        ("orinfer_image_cache_evictions_total", img.evictions),
    ] {
        let _ = writeln!(body, "# TYPE {name} counter\n{name}{{{label}}} {value}");
    }
    if let Some(tok) = state.codec.tokenization_cache_snapshot() {
        for (name, value) in [
            ("orinfer_token_cache_resident_bytes", tok.resident_bytes),
            ("orinfer_token_cache_entries", tok.entries),
        ] {
            let _ = writeln!(body, "# TYPE {name} gauge\n{name}{{{label}}} {value}");
        }
        for (name, value) in [
            ("orinfer_token_cache_hits_total", tok.hits),
            ("orinfer_token_cache_misses_total", tok.misses),
            ("orinfer_token_cache_reused_tokens_total", tok.reused_tokens),
            ("orinfer_token_cache_evictions_total", tok.evictions),
        ] {
            let _ = writeln!(body, "# TYPE {name} counter\n{name}{{{label}}} {value}");
        }
    }
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cumulative_buckets_and_nonoverlapping_wall_phases_keep_their_scope() {
        let mut metrics = Measurements::default();
        metrics.observe(
            Completed {
                queue_s: 0.25,
                first_s: 1.,
                last_s: 3.,
                complete_s: 3.5,
                prompt_tokens: 100,
                output_tokens: 8,
            },
            &orinfer_engine::prefix::Statistics {
                cached_tokens: 75,
                restore_s: 0.1,
                store_s: 0.2,
                ..Default::default()
            },
        );
        metrics.observe(
            Completed {
                queue_s: 0.1,
                first_s: 0.2,
                last_s: 0.2,
                complete_s: 0.5,
                prompt_tokens: 50,
                output_tokens: 1,
            },
            &Default::default(),
        );
        assert!((metrics.histograms[..4].iter().map(|h| h.sum).sum::<f64>() - 4.).abs() < 1e-12);
        let text = metrics.render("test\"model", 2, 3, &Default::default());
        assert!(text.contains("orinfer_request_latency_seconds_count{model=\"test\\\"model\"} 2"));
        assert!(text.contains(
            "orinfer_request_latency_seconds_bucket{model=\"test\\\"model\",le=\"+Inf\"} 2"
        ));
        assert!(text.contains("orinfer_cached_prompt_tokens_total{model=\"test\\\"model\"} 75"));
        let stats = orinfer_engine::scheduler::Statistics {
            prefill_tokens: 1234,
            decode_tokens: 567,
            admission_deferrals: 3,
            backend_health: Some(orinfer_engine::scheduler::BackendHealthStatistics {
                min_rank_free_bytes: 10 << 30,
                max_rank_free_bytes: 12 << 30,
                device_prefix_entries: 4,
                device_prefix_bytes: 1 << 30,
                host_prefix_entries: 100,
                host_prefix_bytes: 32 << 30,
                prefix_evictions: 7,
                host_prefix_evictions: 11,
                host_evict_max_s: 0.015,
                prefix_save_skips: 2,
                program_reclaims: 3,
                sampling_request_failures: 1,
                dspark_cost_cells: 512,
                dspark_budget_balance_s: -0.25,
                kv_cache_usage_ratio: Some(0.42),
            }),
            ..Default::default()
        };
        let rendered = metrics.render("dsv41", 4, 2, &stats);
        for metric in [
            "orinfer_prefill_tokens_total{model=\"dsv41\"} 1234",
            "orinfer_decode_tokens_total{model=\"dsv41\"} 567",
            "orinfer_admission_deferrals_total{model=\"dsv41\"} 3",
            "orinfer_kv_cache_usage_ratio{model=\"dsv41\"} 0.42",
            "orinfer_device_rank_free_bytes_min{model=\"dsv41\"}",
            "orinfer_prefix_cache_host_evict_max_seconds{model=\"dsv41\"} 0.015",
            "orinfer_prefix_cache_save_skips_total{model=\"dsv41\"} 2",
            "orinfer_sampling_request_failures_total{model=\"dsv41\"} 1",
            "orinfer_dspark_budget_balance_seconds{model=\"dsv41\"} -0.25",
        ] {
            assert!(rendered.contains(metric), "missing {metric}");
        }
    }
}
