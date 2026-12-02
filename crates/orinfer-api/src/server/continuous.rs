//! Continuous worker and bounded, nonblocking per-client output mailboxes.
use super::*;
use orinfer_engine::{
    logging::log_async,
    model::{AdmissionInput, GenerationInput, RequestState},
    scheduler,
};
use std::{collections::VecDeque, sync::atomic::AtomicUsize, time::Duration};

const MAX_COMPLETED_MAILBOXES: usize = 512;

fn push_completed(completed: &mut VecDeque<Mailbox>, mut mailbox: Mailbox) {
    // Inference is complete; release the GPU admission slot immediately so slow
    // SSE consumers cannot starve healthy incoming requests with 429s.
    mailbox.job._slot = None;
    if completed.len() >= MAX_COMPLETED_MAILBOXES {
        let mut dropped = completed.pop_front().expect("nonempty completed queue");
        dropped.pending.clear();
        dropped.bytes = 0;
        dropped.failed = true;
        let _ = dropped
            .job
            .events
            .try_send(ModelEvent::Deadline(deadline::Deadline::Output));
    }
    completed.push_back(mailbox);
}

fn finish_mailbox(
    completed: &mut VecDeque<Mailbox>,
    mut mailbox: Mailbox,
    activity: &Arc<Activity>,
    runtime: Option<&tokio::runtime::Handle>,
) {
    mailbox.job._slot = None;
    if mailbox.pending.is_empty() || mailbox.job.events.is_closed() {
        return;
    }
    if let Some(handle) = runtime {
        let activity = Arc::clone(activity);
        handle.spawn(async move {
            let _ = postprocess::drain_mailbox_async(&mut mailbox, &activity).await;
        });
    } else {
        push_completed(completed, mailbox);
    }
}

mod pipeline;
mod postprocess;

#[derive(Default)]
pub(super) struct Activity {
    pub lifecycle: Arc<lifecycle::Lifecycle>,
    pub active: AtomicUsize,
    pub queued: AtomicUsize,
    pub statistics: std::sync::Mutex<scheduler::Statistics>,
    pub admission: std::sync::Mutex<AdmissionStatistics>,
    pub output_pipeline: std::sync::Mutex<pipeline::Statistics>,
    pub measurements: std::sync::Mutex<super::metrics::Measurements>,
    pub http_counters: crate::http::HttpCounters,
}

/// Wall time in admission includes policy, memory checks and request startup.
#[derive(Default, Clone, serde::Serialize)]
pub(super) struct AdmissionStatistics {
    rounds: usize,
    requests: usize,
    cached_text_requests: usize,
    wall_s: f64,
    max_round_s: f64,
    histogram: std::collections::BTreeMap<usize, usize>,
    cold_deferrals: usize,
    prefix_waits: usize,
    memory_drain_rounds: usize,
    deadline_yields: usize,
}

type Decoder<'a> = tokenizers::tokenizer::DecodeStream<
    'a,
    tokenizers::models::ModelWrapper,
    tokenizers::normalizers::NormalizerWrapper,
    tokenizers::pre_tokenizers::PreTokenizerWrapper,
    tokenizers::processors::PostProcessorWrapper,
    tokenizers::decoders::DecoderWrapper,
>;

struct Mailbox {
    job: Job,
    pending: VecDeque<(ModelEvent, usize)>,
    bytes: usize,
    failed: bool,
    progress: Instant,
}
impl Mailbox {
    fn new(job: Job) -> Self {
        Self {
            job,
            pending: VecDeque::new(),
            bytes: 0,
            failed: false,
            progress: Instant::now(),
        }
    }
    fn flush(&mut self) -> bool {
        if !self.pending.is_empty()
            && self.progress.elapsed().as_millis() >= self.job.limits.output_ms as u128
        {
            self.failed = true;
            self.pending.clear();
            self.bytes = 0;
            let _ = self
                .job
                .events
                .try_send(ModelEvent::Deadline(deadline::Deadline::Output));
            return false;
        }
        while let Some((event, size)) = self.pending.pop_front() {
            match self.job.events.try_send(event) {
                Ok(()) => {
                    self.bytes -= size;
                    self.progress = Instant::now();
                }
                Err(mpsc::error::TrySendError::Full(event)) => {
                    self.pending.push_front((event, size));
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.pending.clear();
                    self.bytes = 0;
                    return false;
                }
            }
        }
        !self.job.events.is_closed()
    }
    fn send(&mut self, event: ModelEvent) -> bool {
        if self.failed || !self.flush() {
            return false;
        }
        let size = match &event {
            ModelEvent::Chunk(s) => s.len(),
            ModelEvent::Complete(bytes) => bytes.len(),
            ModelEvent::Failed(s) | ModelEvent::Unavailable(s) => s.len(),
            ModelEvent::Deadline(deadline) => deadline.message().len(),
        };
        let ceiling = match &event {
            ModelEvent::Complete(_) if self.job.prepared.sampling.top_logprobs.is_some() => self
                .job
                .prepared
                .max_tokens
                .saturating_mul(self.job.prepared.sampling.top_logprobs.unwrap() + 1)
                .saturating_mul(1024)
                .saturating_add(512 * 1024),
            _ => 512 * 1024,
        };
        if self.bytes.saturating_add(size) > ceiling || self.pending.len() >= 1024 {
            self.pending.clear();
            self.bytes = 0;
            self.failed = true;
            self.pending
                .push_back((ModelEvent::Failed("Client output buffer is full".into()), 0));
            return false;
        }
        if self.pending.is_empty() {
            self.progress = Instant::now();
        }
        self.pending.push_back((event, size));
        self.bytes += size;
        self.flush()
    }
    fn role(&mut self, model: &str) -> bool {
        if !self.job.prepared.stream {
            return !self.job.events.is_closed();
        }
        let payload = postprocess::role_chunk(
            &self.job.id,
            self.job.created,
            model,
            self.job.prepared.include_usage,
        );
        self.send(ModelEvent::Chunk(payload))
    }
    fn delta_typed(
        &mut self,
        model: &str,
        delta: &output::OutputDelta,
        logprobs: Option<&[postprocess::EmittedScore]>,
    ) -> bool {
        if !self.job.prepared.stream {
            return !self.job.events.is_closed();
        }
        let payload = postprocess::delta_chunk(
            &self.job.id,
            self.job.created,
            model,
            self.job.prepared.include_usage,
            delta,
            logprobs,
        );
        self.send(ModelEvent::Chunk(payload))
    }
}
enum Ending {
    Eos,
    Stop,
    Cancelled,
    Failed(String),
}
impl Ending {
    fn cacheable(&self) -> bool {
        matches!(self, Self::Eos | Self::Stop)
    }
}
struct AsyncHandle {
    _slot: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    memory: Option<Arc<preparation::Lease>>,
    raw_tx: mpsc::Sender<postprocess::RawEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    ignore_eos: bool,
    has_audios: bool,
    count: usize,
    ending: Option<Ending>,
}
enum Delivery<'a> {
    Inline(Box<Response<'a>>),
    Async(AsyncHandle),
}
struct Active<'a> {
    retain_image_memory: bool,
    request: RequestState,
    delivery: Delivery<'a>,
}
struct Response<'a> {
    pending: Option<pipeline::Tokens>,
    mailbox: Mailbox,
    parser: output::Output,
    decoder: Decoder<'a>,
    prompt_tokens: usize,
    count: usize,
    ending: Option<Ending>,
    started: Instant,
    queue_s: f64,
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    reasoning_tokens: usize,
    raw_bytes: usize,
    pending_scores: VecDeque<(std::ops::Range<usize>, postprocess::PendingScore)>,
    content_scores: Vec<postprocess::EmittedScore>,
}
pub(super) struct WorkerContext {
    pub codec: Arc<ChatCodec>,
    pub model_id: Arc<str>,
    pub activity: Arc<Activity>,
    pub runtime: Option<tokio::runtime::Handle>,
}

struct RequestMeta {
    prompt_tokens: usize,
    has_images: bool,
    has_audios: bool,
}

struct PostRefs<'b> {
    codec: &'b Arc<ChatCodec>,
    model_id: &'b Arc<str>,
    activity: &'b Arc<Activity>,
}

impl<'a> Active<'a> {
    fn inline(
        request: RequestState,
        job: Job,
        codec: &'a ChatCodec,
        prompt_tokens: usize,
        has_images: bool,
    ) -> Self {
        Self {
            retain_image_memory: has_images,
            request,
            delivery: Delivery::Inline(Box::new(Response::new_with_prompt_tokens(
                job,
                codec,
                prompt_tokens,
            ))),
        }
    }
    fn async_post(
        request: RequestState,
        mut job: Job,
        refs: PostRefs<'_>,
        runtime: &tokio::runtime::Handle,
        meta: RequestMeta,
    ) -> Self {
        let slot = job._slot.take();
        let memory = job._memory.clone();
        let max_tokens = job.prepared.max_tokens;
        let ignore_eos = job.prepared.ignore_eos;
        let (raw_tx, raw_rx) = mpsc::channel(256);
        runtime.spawn(postprocess::run_async_postprocessor(
            Arc::clone(refs.codec),
            Arc::clone(refs.model_id),
            job,
            meta.prompt_tokens,
            Arc::clone(refs.activity),
            raw_rx,
        ));
        Self {
            retain_image_memory: meta.has_images,
            request,
            delivery: Delivery::Async(AsyncHandle {
                _slot: slot,
                memory,
                raw_tx,
                prompt_tokens: meta.prompt_tokens,
                max_tokens,
                ignore_eos,
                has_audios: meta.has_audios,
                count: 0,
                ending: None,
            }),
        }
    }
    fn finished(&self) -> bool {
        self.request.is_finished() || self.ending().is_some()
    }
    fn ending(&self) -> Option<&Ending> {
        match &self.delivery {
            Delivery::Inline(r) => r.ending.as_ref(),
            Delivery::Async(h) => h.ending.as_ref(),
        }
    }
    fn prompt_tokens(&self) -> usize {
        match &self.delivery {
            Delivery::Inline(r) => r.prompt_tokens,
            Delivery::Async(h) => h.prompt_tokens,
        }
    }
    fn max_tokens(&self) -> usize {
        match &self.delivery {
            Delivery::Inline(r) => r.mailbox.job.prepared.max_tokens,
            Delivery::Async(h) => h.max_tokens,
        }
    }
    fn count(&self) -> usize {
        match &self.delivery {
            Delivery::Inline(r) => r.count,
            Delivery::Async(h) => h.count,
        }
    }
    fn has_audios(&self) -> bool {
        match &self.delivery {
            Delivery::Inline(r) => !r.mailbox.job.prepared.audios.is_empty(),
            Delivery::Async(h) => h.has_audios,
        }
    }
    fn release_images_if_encoded(&mut self) {
        if self.retain_image_memory && !self.request.has_pending_host_images() {
            let memory = match &self.delivery {
                Delivery::Inline(r) => r.mailbox.job._memory.as_ref(),
                Delivery::Async(h) => h.memory.as_ref(),
            };
            if let Some(memory) = memory {
                memory.release_images();
            }
            self.retain_image_memory = false;
        }
    }
}
impl<'a> Response<'a> {
    #[cfg(test)]
    fn new(job: Job, codec: &'a ChatCodec) -> Self {
        let prompt_tokens = job.prepared.input.len();
        Self::new_with_prompt_tokens(job, codec, prompt_tokens)
    }
    fn new_with_prompt_tokens(job: Job, codec: &'a ChatCodec, prompt_tokens: usize) -> Self {
        let mut parser = output::Output::new(
            job.prepared.thinking,
            job.prepared.tools.clone(),
            job.prepared.stops.clone(),
            &job.id,
        );
        if let Some(schemas) = &job.prepared.tool_schemas {
            parser.precompiled_schemas(Arc::clone(schemas));
        }
        parser.tool_format(job.prepared.tool_format);
        parser.structured_json(job.prepared.structured);
        parser.constrained_tools(job.prepared.constrained_tools);
        if codec.boundary.is_some() {
            parser.token_boundaries();
        }
        let queue_s = job.queued.elapsed().as_secs_f64();
        Self {
            pending: None,
            mailbox: Mailbox::new(job),
            parser,
            decoder: codec.tokenizer.decode_stream(false),
            prompt_tokens,
            count: 0,
            ending: None,
            started: Instant::now(),
            queue_s,
            first_token_s: None,
            last_token_s: None,
            reasoning_tokens: 0,
            raw_bytes: 0,
            pending_scores: VecDeque::new(),
            content_scores: vec![],
        }
    }
    fn consume(&mut self, packet: pipeline::Tokens, codec: &ChatCodec, model: &str) {
        let pipeline::Tokens { tokens, scores } = packet;
        if !tokens.is_empty() && self.first_token_s.is_none() {
            self.first_token_s = Some(self.mailbox.job.queued.elapsed().as_secs_f64());
        }
        if !tokens.is_empty() {
            self.last_token_s = Some(self.mailbox.job.queued.elapsed().as_secs_f64());
        }
        let mut score_iter = scores.into_iter();
        for &token in &tokens {
            if self.mailbox.job.events.is_closed() || self.mailbox.failed {
                self.ending = Some(Ending::Cancelled);
                break;
            }
            self.count += 1;
            let score = score_iter.next();
            if codec.eos.contains(&token) && !self.mailbox.job.prepared.ignore_eos {
                self.ending = Some(Ending::Eos);
                break;
            }
            if let Some(score) = score {
                let bytes = match codec.grammar.token_bytes_slice(token) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        self.ending = Some(Ending::Failed(error));
                        break;
                    }
                };
                let span = self.raw_bytes..self.raw_bytes + bytes.len();
                self.raw_bytes = span.end;
                self.pending_scores.push_back((
                    span,
                    postprocess::PendingScore {
                        bytes: bytes.to_vec(),
                        logprob: score.logprob,
                        top: score.top,
                    },
                ));
            }
            let was_reasoning = self.parser.is_reasoning();
            let parsed = self
                .decoder
                .step(token)
                .map_err(|e| e.to_string())
                .and_then(|text| {
                    self.parser.push_token_typed(
                        text.as_deref().unwrap_or(""),
                        codec
                            .boundary
                            .as_ref()
                            .and_then(|b| b.output_control(token)),
                    )
                });
            match parsed {
                Ok(deltas) => {
                    if (was_reasoning && codec.think_end_id != Some(token))
                        || deltas
                            .iter()
                            .any(|d| matches!(d, output::OutputDelta::Reasoning(_)))
                    {
                        self.reasoning_tokens += 1;
                    }
                    for delta in deltas {
                        let logprobs = self.delta_scores_typed(&delta, codec);
                        if !self.mailbox.delta_typed(model, &delta, logprobs.as_deref()) {
                            self.ending = Some(Ending::Cancelled);
                            break;
                        }
                    }
                }
                Err(error) => {
                    self.ending = Some(Ending::Failed(error));
                    break;
                }
            }
            while self
                .pending_scores
                .front()
                .is_some_and(|(span, _)| span.end <= self.parser.processed_bytes())
            {
                self.pending_scores.pop_front();
            }
            if self.ending.is_some() {
                break;
            }
            if self.parser.stopped {
                self.ending = Some(Ending::Stop);
                break;
            }
        }
    }
    fn delta_scores_typed(
        &mut self,
        delta: &output::OutputDelta,
        codec: &ChatCodec,
    ) -> Option<Vec<postprocess::EmittedScore>> {
        if !matches!(delta, output::OutputDelta::Content(_)) {
            return None;
        }
        // Output spans are consumed in content-delta order, including text
        // withheld across UTF-8, XML markers and stop-string boundaries.
        let spans = self.parser.take_content_span();
        let want_logprobs = self.mailbox.job.prepared.sampling.top_logprobs.is_some();
        let mut content = Vec::new();
        if let Some(span) = spans {
            while self
                .pending_scores
                .front()
                .is_some_and(|(s, _)| s.end <= span.start)
            {
                self.pending_scores.pop_front();
            }
            while self
                .pending_scores
                .front()
                .is_some_and(|(s, _)| s.start < span.end)
            {
                let (range, mut score) = self.pending_scores.pop_front().unwrap();
                let start = span.start.saturating_sub(range.start);
                let end = (span.end - range.start).min(score.bytes.len());
                if want_logprobs {
                    let visible = &score.bytes[start..end];
                    content.push(score.materialize(visible, codec));
                }
                if range.end > span.end {
                    score.bytes.drain(..end);
                    self.pending_scores.push_front((span.end..range.end, score));
                    break;
                }
            }
        }
        if !want_logprobs {
            return None;
        }
        if !self.mailbox.job.prepared.stream {
            self.content_scores.extend(content);
            return None;
        }
        Some(content)
    }
    fn finish(&mut self, request: &RequestState, codec: &ChatCodec, model: &str) -> Result<()> {
        debug_assert!(self.pending.is_none());
        if let Some(error) = request.failure() {
            return Err(error.into());
        }
        let exhausted = self.ending.is_none()
            && self.count == self.mailbox.job.prepared.max_tokens
            && !request.constraint_finished();
        self.finish_with_stats(
            exhausted,
            request.prefix_statistics(),
            request.speculation_statistics(),
            codec,
            model,
        )
    }
    fn finish_with_stats(
        &mut self,
        exhausted: bool,
        prefix: &orinfer_engine::prefix::Statistics,
        speculation: &orinfer_engine::mtp::Statistics,
        codec: &ChatCodec,
        model: &str,
    ) -> Result<()> {
        match &self.ending {
            Some(Ending::Cancelled) => return Ok(()),
            Some(Ending::Failed(error)) => return Err(error.clone()),
            _ => {}
        }
        for delta in self.parser.finish_typed(
            exhausted,
            &self.mailbox.job.prepared.tool_choice,
            self.mailbox.job.prepared.parallel,
        )? {
            let logprobs = self.delta_scores_typed(&delta, codec);
            if !self.mailbox.delta_typed(model, &delta, logprobs.as_deref()) {
                return Ok(());
            }
        }
        let reason = self.parser.finish_reason(exhausted);
        let job = &self.mailbox.job;
        let usage = postprocess::UsagePayload {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.count,
            total_tokens: self.prompt_tokens + self.count,
            completion_tokens_details: postprocess::CompletionTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            prompt_tokens_details: postprocess::PromptTokensDetails {
                cached_tokens: prefix.cached_tokens,
            },
        };
        let response = if job.prepared.stream {
            // SSE has already delivered content and scores. Complete is only
            // its terminal signal; do not retain a second full response.
            axum::body::Bytes::new()
        } else {
            let logprobs = job
                .prepared
                .sampling
                .top_logprobs
                .map(|_| self.content_scores.as_slice());
            postprocess::complete_bytes(
                &job.id,
                job.created,
                model,
                self.parser.message(),
                reason,
                logprobs,
                usage,
            )
        };
        if job.prepared.stream {
            let ending = postprocess::finish_chunk(
                &job.id,
                job.created,
                model,
                job.prepared.include_usage,
                reason,
            );
            let usage_str = job
                .prepared
                .include_usage
                .then(|| postprocess::usage_chunk(&job.id, job.created, model, usage));
            self.mailbox.send(ModelEvent::Chunk(ending));
            if let Some(usage) = usage_str {
                self.mailbox.send(ModelEvent::Chunk(usage));
            }
        }
        self.mailbox.send(ModelEvent::Complete(response));
        log_async(format!(
            "{}: {} prompt, {} completion, queue {:.3}s, generation {:.3}s, first_token {:.3}s, {} reasoning, finish {reason}",
            self.mailbox.job.id,
            self.prompt_tokens,
            self.count,
            self.queue_s,
            self.started.elapsed().as_secs_f64(),
            self.first_token_s.unwrap_or(0.),
            self.reasoning_tokens
        ));
        log_async(format!(
            "{}: prefix {}; MTP {}",
            self.mailbox.job.id,
            serde_json::to_string(prefix).map_err(|e| e.to_string())?,
            serde_json::to_string(speculation).map_err(|e| e.to_string())?
        ));
        Ok(())
    }
}

pub(super) fn worker(
    model: &mut Model,
    mut jobs: mpsc::Receiver<Job>,
    ctx: WorkerContext,
    shutdown: &AtomicBool,
    options: scheduler::Options,
) {
    let WorkerContext {
        codec,
        model_id,
        activity,
        runtime,
    } = ctx;
    let lifecycle = &activity.lifecycle;
    let mut waiting: Vec<Job> = vec![];
    let mut active: Vec<Active<'_>> = vec![];
    let mut completed: VecDeque<Mailbox> = VecDeque::new();
    let mut memory_guard: Option<String> = None;
    let latency = options.policy == scheduler::Policy::Latency;
    let mut output_lengths = scheduler::OutputLengths::default();
    let defer_output = std::env::var("ORINFER_ASYNC_OUTPUT").as_deref() != Ok("0");
    let mut output_pipeline = pipeline::Statistics::default();
    let mut admission_stats = AdmissionStatistics::default();
    let mut admission_dirty = false;
    let mut scratch_costs: Vec<scheduler::Waiting> = Vec::new();
    let mut last_stats_publish = Instant::now();
    let mut last_published_active = 0usize;
    let mut cold_defer_skip: Option<(usize, usize, usize, u64)> = None;
    loop {
        if shutdown.load(Ordering::Relaxed) || !lifecycle.is_ready() {
            break;
        }
        completed.retain_mut(|box_| box_.flush() && !box_.pending.is_empty());
        receive_waiting(&mut waiting, &mut jobs, Some(&activity));
        // Do not force synchronous output drains on every iteration solely
        // because deferred cold prompts sit in `waiting`; only drain ahead of
        // actual admission (inside the admission loop) or for finished/media
        // requests so steady-state token decoding stays overlapped in maintenance.
        let media_barrier = active.iter().any(|a| {
            a.finished()
                || a.request.has_pending_host_images()
                || (a.request.is_prefilling() && a.has_audios())
        });
        for a in &mut active {
            let is_shutdown = shutdown.load(Ordering::Relaxed);
            let a_finished = a.finished();
            match &mut a.delivery {
                Delivery::Inline(output) => {
                    if !output.mailbox.flush() || output.mailbox.failed || is_shutdown {
                        output.ending = Some(Ending::Cancelled);
                    }
                    if media_barrier || a_finished {
                        output.drain(false, &codec, &model_id, &mut output_pipeline);
                    }
                }
                Delivery::Async(handle) => {
                    if handle.raw_tx.is_closed() || is_shutdown {
                        handle.ending = Some(Ending::Cancelled);
                    }
                }
            }
        }
        let mut index = 0;
        while index < active.len() {
            if active[index].finished() {
                let mut a = active.remove(index);
                let prompt_tokens = a.prompt_tokens();
                let count = a.count();
                if !latency && a.ending().is_some_and(Ending::cacheable) {
                    output_lengths.observe(prompt_tokens, count);
                }
                let cache = a.ending().is_none_or(Ending::cacheable)
                    && count == a.request.generated_tokens()
                    && a.request.failure().is_none();
                let mut finish_error = None;
                if lifecycle.is_ready()
                    && let Err(error) = model.finish_request(&mut a.request, cache)
                {
                    let failure = orinfer_engine::error::EngineError::take(error.clone(), true);
                    lifecycle.fail(failure);
                    finish_error = Some(error);
                }
                match a.delivery {
                    Delivery::Inline(mut output) => {
                        if let Some(error) = finish_error {
                            output.ending = Some(Ending::Failed(error));
                        }
                        if let Err(error) = output.finish(&a.request, &codec, &model_id) {
                            activity
                                .http_counters
                                .failed
                                .fetch_add(1, Ordering::Relaxed);
                            output.mailbox.send(ModelEvent::Failed(error));
                        } else if matches!(output.ending, Some(Ending::Cancelled)) {
                            activity
                                .http_counters
                                .cancelled
                                .fetch_add(1, Ordering::Relaxed);
                        } else if matches!(output.ending, Some(Ending::Failed(_))) {
                            activity
                                .http_counters
                                .failed
                                .fetch_add(1, Ordering::Relaxed);
                        } else {
                            activity
                                .http_counters
                                .completed
                                .fetch_add(1, Ordering::Relaxed);
                            if let Some(first_s) = output.first_token_s
                                && let Ok(mut measurements) = activity.measurements.lock()
                            {
                                measurements.observe(
                                    super::metrics::Completed {
                                        queue_s: output.queue_s,
                                        first_s,
                                        last_s: output.last_token_s.unwrap_or(first_s),
                                        complete_s: output
                                            .mailbox
                                            .job
                                            .queued
                                            .elapsed()
                                            .as_secs_f64(),
                                        prompt_tokens: output.prompt_tokens,
                                        output_tokens: output.count,
                                    },
                                    a.request.prefix_statistics(),
                                );
                            }
                        }
                        finish_mailbox(&mut completed, output.mailbox, &activity, runtime.as_ref());
                    }
                    Delivery::Async(handle) => {
                        // Drop the GPU admission slot immediately upon inference completion.
                        drop(handle._slot);
                        let event = if let Some(error) = finish_error {
                            Some(postprocess::RawEvent::Failed(error))
                        } else if let Some(error) = a.request.failure() {
                            Some(postprocess::RawEvent::Failed(error.into()))
                        } else if let Some(Ending::Failed(error)) = handle.ending {
                            Some(postprocess::RawEvent::Failed(error))
                        } else if matches!(handle.ending, Some(Ending::Cancelled)) {
                            None
                        } else {
                            let exhausted = handle.ending.is_none()
                                && handle.count == handle.max_tokens
                                && !a.request.constraint_finished();
                            Some(postprocess::RawEvent::Finish {
                                exhausted,
                                prefix: a.request.prefix_statistics().clone(),
                                speculation: a.request.speculation_statistics().clone(),
                            })
                        };
                        if let Some(event) = event {
                            match handle.raw_tx.try_send(event) {
                                Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
                                Err(mpsc::error::TrySendError::Full(event)) => {
                                    if let Some(rt) = &runtime {
                                        let tx = handle.raw_tx;
                                        rt.spawn(async move {
                                            let _ = tx.send(event).await;
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                index += 1;
            }
        }
        if shutdown.load(Ordering::Relaxed) || !lifecycle.is_ready() {
            break;
        }
        let admission = Instant::now();
        let has_decoders = active.iter().any(|a| !a.request.is_prefilling());
        if memory_guard
            .as_ref()
            .is_some_and(|id| !waiting.iter().any(|job| &job.id == id))
        {
            memory_guard = None;
        }
        let mut prefix_waits = 0;
        let mut deadline_yields = 0;
        let mut admitted_count = 0;
        let mut cached_count = 0;
        let mut cold_deferrals = 0;
        let mut drained_for_admission = media_barrier;
        let cold_prompt_capacity = if latency {
            model.latency_prefill_capacity()
        } else {
            model.prefill_packet_capacity()
        };
        let active_prefilling = active.iter().filter(|a| a.request.is_prefilling()).count();
        let oldest_wait_bucket = waiting
            .iter()
            .map(|job| (job.queued.elapsed().as_millis() / 500) as u64)
            .max()
            .unwrap_or(0);
        let skip_key = (
            waiting.len(),
            active.len(),
            active_prefilling,
            oldest_wait_bucket,
        );
        let skip_admission = memory_guard.is_none() && cold_defer_skip == Some(skip_key);
        if !skip_admission {
            cold_defer_skip = None;
        }
        while !skip_admission
            && lifecycle.is_ready()
            && active.len() < options.max_active
            && !waiting.is_empty()
        {
            let pending_prefill: usize = active
                .iter()
                .filter(|a| a.request.is_prefilling())
                .map(|a| a.request.remaining_prefill_tokens())
                .sum();
            let slack = active
                .iter()
                .filter_map(|a| a.request.decode_slack_s(options.target_tpot_ms))
                .fold(f64::INFINITY, f64::min);
            if latency
                && has_decoders
                && (slack <= 0.
                    || admission.elapsed().as_secs_f64()
                        >= (options.target_tpot_ms / 1000. * 0.25).min(0.1))
            {
                deadline_yields += 1;
                break;
            }
            let costs: Vec<_> = waiting
                .iter_mut()
                .map(|job| {
                    if job.hint.is_none() {
                        job.hint = model
                            .request_hint(
                                &job.prepared.input,
                                &job.prepared.images,
                                &job.prepared.audios,
                            )
                            .ok();
                    }
                    let mut cost = job
                        .hint
                        .as_ref()
                        .and_then(|hint| model.estimated_hint_cost(hint).ok())
                        .unwrap_or(scheduler::Waiting {
                            age_s: 0.,
                            remaining_s: f64::MAX,
                            restore_s: 0.,
                            startup_s: 0.,
                            remaining_tokens: 0,
                        });
                    cost.age_s = job.queued.elapsed().as_secs_f64();
                    cost
                })
                .collect();
            let mut admitted = false;
            let mut cached_text = false;
            let mut deferred_images = 0;
            let mut untried: Vec<_> = if latency {
                (0..waiting.len()).collect()
            } else {
                let mut remaining: Vec<_> = active
                    .iter()
                    .map(|a| {
                        (output_lengths.estimate(a.prompt_tokens(), a.max_tokens())
                            - a.count() as f64)
                            .max(1.)
                    })
                    .collect();
                remaining.sort_unstable_by(f64::total_cmp);
                let cohort = remaining.get(remaining.len() / 2).copied();
                let expected: Vec<_> = waiting
                    .iter()
                    .map(|job| {
                        output_lengths.estimate(job.prepared.input.len(), job.prepared.max_tokens)
                    })
                    .collect();
                // Pop the highest priority candidate without rescanning and
                // allocating a new cost vector for every rejected admission.
                let mut order = scheduler::rank_throughput_waiting(&costs, &expected, cohort);
                order.reverse();
                order
            };
            untried.retain(|&i| {
                memory_guard.as_ref().is_none_or(|id| {
                    id == &waiting[i].id
                        || (latency && costs[i].remaining_tokens <= cold_prompt_capacity)
                })
            });
            while !untried.is_empty() {
                let i = if latency {
                    scratch_costs.clear();
                    scratch_costs.extend(untried.iter().map(|&idx| costs[idx]));
                    let relative =
                        scheduler::select_waiting(&scratch_costs).expect("nonempty candidates");
                    untried.remove(relative)
                } else {
                    untried.pop().expect("nonempty candidates")
                };
                // Keep cold residency aligned with one executable packet.
                // Later requests stay in the CPU queue while this packet is
                // prepared, rather than paying allocation/media startup first.
                // Cached requests can still join the active decode cohort.
                if !latency
                    && costs[i].remaining_tokens > 0
                    && pending_prefill >= cold_prompt_capacity
                {
                    cold_deferrals += 1;
                    continue;
                }
                // Large cold prompts need bounded residency so giant prompts do
                // not exhaust HBM with future_bytes reservations or head-of-line
                // block short continuations. Short prompts (<= 4x packet capacity)
                // always admit immediately; among large prompts, strictly shorter
                // prompts may preempt up to 4 active large prefills.
                let large_prompt_threshold = cold_prompt_capacity.saturating_mul(4);
                if latency && costs[i].remaining_tokens > large_prompt_threshold {
                    let mut active_large = 0usize;
                    let mut active_decoders = 0usize;
                    let mut min_active_large = usize::MAX;
                    for a in &active {
                        if a.request.is_prefilling() {
                            let rem = a.request.remaining_prefill_tokens();
                            if rem > large_prompt_threshold {
                                active_large += 1;
                                min_active_large = min_active_large.min(rem);
                            }
                        } else {
                            active_decoders += 1;
                        }
                    }
                    // When the active decode cohort is under-populated, allow
                    // more concurrent large prefills (still strictly bounded by
                    // HBM admission checks below) so decode concurrency does
                    // not collapse while requests wait in the queue.
                    let base_large_cap = if active_decoders < 10 { 5 } else { 3 };
                    let preempt_large_cap = if active_decoders < 10 { 7 } else { 5 };
                    let allow = if costs[i].age_s >= 30. {
                        true
                    } else if costs[i].age_s >= 12. {
                        active_large < preempt_large_cap
                    } else {
                        active_large < base_large_cap
                            || (active_large < preempt_large_cap
                                && costs[i].remaining_tokens < min_active_large)
                    };
                    if !allow {
                        cold_deferrals += 1;
                        continue;
                    }
                }
                if costs[i].age_s < 30.
                    && costs[i].remaining_tokens > 0
                    && model.prefix_cache_enabled()
                    && let Some(hint) = &waiting[i].hint
                {
                    let mut shared = false;
                    for a in &mut active {
                        if model
                            .share_prefill_checkpoint(&mut a.request, hint)
                            .unwrap_or(false)
                        {
                            shared = true;
                            break;
                        }
                    }
                    if shared {
                        prefix_waits += 1;
                        continue;
                    }
                }
                if latency && has_decoders && costs[i].age_s < 30. {
                    if costs[i].startup_s + costs[i].restore_s > slack {
                        deadline_yields += 1;
                        continue;
                    }
                    let active_refs: Vec<_> = active.iter().map(|a| &a.request).collect();
                    if !model.decode_admission_allowed(
                        &active_refs,
                        waiting[i].prepared.input.len(),
                        &options,
                    ) {
                        cold_deferrals += 1;
                        continue;
                    }
                }
                let probe = AdmissionInput {
                    input_tokens: &waiting[i].prepared.input,
                    images: &waiting[i].prepared.images,
                    audios: &waiting[i].prepared.audios,
                    max_new_tokens: waiting[i].prepared.max_tokens,
                    sampling: &waiting[i].prepared.sampling,
                    hint: waiting[i].hint.as_ref(),
                };
                match model.can_admit_borrowed(&probe, &options) {
                    Ok(true) => {
                        // Drain any deferred output deltas once before the first
                        // actual prefix restore/owner startup in this round.
                        if !drained_for_admission {
                            for a in &mut active {
                                if let Delivery::Inline(output) = &mut a.delivery {
                                    output.drain(false, &codec, &model_id, &mut output_pipeline);
                                }
                            }
                            drained_for_admission = true;
                        }
                        let mut job = waiting.remove(i);
                        if memory_guard.as_ref() == Some(&job.id) {
                            memory_guard = None;
                        }
                        let prompt_tokens = job.prepared.input.len();
                        let input = GenerationInput {
                            input_tokens: std::mem::take(&mut job.prepared.input),
                            images: std::mem::take(&mut job.prepared.images),
                            audios: std::mem::take(&mut job.prepared.audios),
                            max_new_tokens: job.prepared.max_tokens,
                            sampling: job.prepared.sampling.clone(),
                            prefix_hints: std::mem::take(&mut job.prepared.prefix_hints),
                        };
                        let has_images = !input.images.is_empty();
                        let has_audios = !input.audios.is_empty();
                        let text_only = !has_images && !has_audios;
                        match model.start_request(input, || {
                            job.events.is_closed() || shutdown.load(Ordering::Relaxed)
                        }) {
                            Ok(mut request) => {
                                deferred_images = if has_images {
                                    model.deferred_image_capacity(&costs[i])
                                } else {
                                    0
                                };
                                if has_images
                                    && !request.has_pending_host_images()
                                    && let Some(memory) = &job._memory
                                {
                                    memory.release_images();
                                }
                                if let Some(shared) = job.shared_prefix {
                                    request.retain_shared_prefixes_only(shared >= prompt_tokens);
                                }
                                if let Some(constraint) = job.prepared.constraint.take() {
                                    request
                                        .set_constraint(constraint)
                                        .expect("Request has not generated tokens");
                                }
                                cached_text = text_only
                                    && request.prefix_statistics().cached_tokens == prompt_tokens;
                                let use_async = defer_output
                                    && job.prepared.stops.is_empty()
                                    && runtime.is_some();
                                let a = if let (true, Some(rt)) = (use_async, runtime.as_ref()) {
                                    Active::async_post(
                                        request,
                                        job,
                                        PostRefs {
                                            codec: &codec,
                                            model_id: &model_id,
                                            activity: &activity,
                                        },
                                        rt,
                                        RequestMeta {
                                            prompt_tokens,
                                            has_images,
                                            has_audios,
                                        },
                                    )
                                } else {
                                    let mut a = Active::inline(
                                        request,
                                        job,
                                        &codec,
                                        prompt_tokens,
                                        has_images,
                                    );
                                    if let Delivery::Inline(output) = &mut a.delivery {
                                        output.mailbox.role(&model_id);
                                    }
                                    a
                                };
                                active.push(a);
                            }
                            Err(error) => {
                                let failure =
                                    orinfer_engine::error::EngineError::take(error.clone(), false);
                                let unavailable = failure.is_fatal()
                                    || failure.kind == orinfer_engine::error::ErrorKind::Capacity;
                                if failure.is_fatal() {
                                    lifecycle.fail(failure);
                                }
                                let mut mailbox = Mailbox::new(job);
                                mailbox.send(if unavailable {
                                    ModelEvent::Unavailable(error)
                                } else {
                                    ModelEvent::Failed(error)
                                });
                                finish_mailbox(
                                    &mut completed,
                                    mailbox,
                                    &activity,
                                    runtime.as_ref(),
                                );
                            }
                        }
                        admitted = true;
                        break;
                    }
                    Err(error) => {
                        let failure =
                            orinfer_engine::error::EngineError::take(error.clone(), false);
                        let unavailable = failure.is_fatal()
                            || failure.kind == orinfer_engine::error::ErrorKind::Capacity;
                        if failure.is_fatal() {
                            lifecycle.fail(failure);
                        }
                        let job = waiting.remove(i);
                        if memory_guard.as_ref() == Some(&job.id) {
                            memory_guard = None;
                        }
                        let mut mailbox = Mailbox::new(job);
                        mailbox.send(if unavailable {
                            ModelEvent::Unavailable(error)
                        } else {
                            ModelEvent::Failed(error)
                        });
                        finish_mailbox(&mut completed, mailbox, &activity, runtime.as_ref());
                        admitted = true;
                        break;
                    }
                    Ok(false) => {
                        if active.is_empty() {
                            // Even on a completely idle device after cache reclamation,
                            // this request cannot fit. Fail it immediately instead of
                            // wedging the queue under memory_guard (especially with queue_ms=0).
                            let job = waiting.remove(i);
                            if memory_guard.as_ref() == Some(&job.id) {
                                memory_guard = None;
                            }
                            let mut mailbox = Mailbox::new(job);
                            mailbox.send(ModelEvent::Unavailable(
                                "Request exceeds available device memory".into(),
                            ));
                            finish_mailbox(&mut completed, mailbox, &activity, runtime.as_ref());
                            admitted = true;
                            break;
                        }
                        if costs[i].age_s >= 30. {
                            memory_guard.get_or_insert_with(|| waiting[i].id.clone());
                            if latency {
                                untried
                                    .retain(|&j| costs[j].remaining_tokens <= cold_prompt_capacity);
                                continue;
                            }
                            break;
                        }
                    }
                }
            }
            if admitted {
                admitted_count += 1;
                cached_count += usize::from(cached_text);
                // HTTP arrivals continue while CUDA restores a prefix. Include
                // already-arrived work in the cohort without a batching timer.
                if !latency || cached_text || !has_decoders {
                    receive_waiting(&mut waiting, &mut jobs, Some(&activity));
                }
            }
            if !admitted
                || (deferred_images > 0 && admitted_count >= deferred_images)
                || (latency
                    && scheduler::admission_should_yield(
                        has_decoders,
                        admitted_count,
                        admission.elapsed().as_secs_f64(),
                        // Encoding runs after admission across the rank team.
                        // A 10 ms host slice otherwise admits just one image
                        // owner after its arena/prefix setup. The surrounding
                        // loop still bounds admission by actual decode slack.
                        cached_text || deferred_images > 0,
                    ))
            {
                break;
            }
        }
        if !skip_admission
            && admitted_count == 0
            && cold_deferrals > 0
            && prefix_waits == 0
            && deadline_yields == 0
            && memory_guard.is_none()
            && !waiting.is_empty()
        {
            cold_defer_skip = Some(skip_key);
        }
        if admitted_count > 0 {
            let seconds = admission.elapsed().as_secs_f64();
            admission_stats.rounds += 1;
            admission_stats.requests += admitted_count;
            admission_stats.cached_text_requests += cached_count;
            admission_stats.wall_s += seconds;
            admission_stats.max_round_s = admission_stats.max_round_s.max(seconds);
            *admission_stats.histogram.entry(admitted_count).or_default() += 1;
            admission_dirty = true;
        }
        if cold_deferrals > 0 || prefix_waits > 0 || deadline_yields > 0 || memory_guard.is_some() {
            admission_stats.cold_deferrals += cold_deferrals;
            admission_stats.prefix_waits += prefix_waits;
            admission_stats.deadline_yields += deadline_yields;
            admission_stats.memory_drain_rounds += usize::from(memory_guard.is_some());
            admission_dirty = true;
        }
        activity.active.store(active.len(), Ordering::Relaxed);
        activity
            .queued
            .store(waiting.len() + jobs.len(), Ordering::Relaxed);
        if !lifecycle.is_ready() {
            break;
        }
        if !active.is_empty() {
            let (mut requests, mut deliveries): (Vec<_>, Vec<_>) = active
                .iter_mut()
                .map(|a| (&mut a.request, &mut a.delivery))
                .unzip();
            // Engine state is already committed. Only the preceding packet's
            // response work is delayed; the next forward consumes the exact
            // accepted token/history and retains the usual device lifetimes.
            let result = model.advance_requests_with(&mut requests, &options, || {
                completed.retain_mut(|box_| box_.flush() && !box_.pending.is_empty());
                receive_waiting(&mut waiting, &mut jobs, Some(&activity));
                for delivery in &mut deliveries {
                    if let Delivery::Inline(response) = delivery {
                        response.drain(true, &codec, &model_id, &mut output_pipeline);
                        response.mailbox.flush();
                    }
                }
            });
            drop(requests);
            // Empty/cached packets and failures before submission need not run
            // maintenance. Drain once here as well, before publishing new data.
            for delivery in &mut deliveries {
                if let Delivery::Inline(response) = delivery {
                    response.drain(false, &codec, &model_id, &mut output_pipeline);
                }
            }
            drop(deliveries);
            match result {
                Ok(outputs) => {
                    for a in &mut active {
                        a.release_images_if_encoded();
                    }
                    for output in outputs {
                        let a = &mut active[output.request];
                        let packet = pipeline::Tokens {
                            tokens: output.tokens,
                            scores: a.request.take_logprobs(),
                        };
                        match &mut a.delivery {
                            Delivery::Inline(response) => {
                                response.deliver(
                                    packet,
                                    defer_output && !a.request.is_finished(),
                                    &codec,
                                    &model_id,
                                    &mut output_pipeline,
                                );
                            }
                            Delivery::Async(handle) => {
                                if handle.ending.is_some() {
                                    continue;
                                }
                                let mut hit_eos = false;
                                for &token in &packet.tokens {
                                    handle.count += 1;
                                    if codec.eos.contains(&token) && !handle.ignore_eos {
                                        hit_eos = true;
                                        break;
                                    }
                                }
                                if hit_eos {
                                    handle.ending = Some(Ending::Eos);
                                }
                                match handle
                                    .raw_tx
                                    .try_send(postprocess::RawEvent::Tokens(packet))
                                {
                                    Ok(()) => {}
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        handle.ending = Some(Ending::Cancelled);
                                    }
                                    Err(mpsc::error::TrySendError::Full(_)) => {
                                        handle.ending = Some(Ending::Failed(
                                            "Client output buffer is full".into(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                Err(error) => {
                    lifecycle.fail(orinfer_engine::error::EngineError::take(
                        error.clone(),
                        true,
                    ));
                    for a in &mut active {
                        match &mut a.delivery {
                            Delivery::Inline(r) => r.ending = Some(Ending::Failed(error.clone())),
                            Delivery::Async(h) => h.ending = Some(Ending::Failed(error.clone())),
                        }
                    }
                }
            }
            if active.len() != last_published_active
                || last_stats_publish.elapsed() >= Duration::from_millis(100)
            {
                let after = model.scheduler_statistics();
                if let Ok(mut statistics) = activity.statistics.lock() {
                    *statistics = after;
                }
                if let Ok(mut statistics) = activity.output_pipeline.lock() {
                    *statistics = output_pipeline.clone();
                }
                if admission_dirty && let Ok(mut statistics) = activity.admission.lock() {
                    *statistics = admission_stats.clone();
                    admission_dirty = false;
                }
                last_stats_publish = Instant::now();
                last_published_active = active.len();
            }
        } else if waiting.is_empty() && completed.is_empty() {
            let after = model.scheduler_statistics();
            if let Ok(mut statistics) = activity.statistics.lock() {
                *statistics = after;
            }
            if let Ok(mut statistics) = activity.output_pipeline.lock() {
                *statistics = output_pipeline.clone();
            }
            if admission_dirty && let Ok(mut statistics) = activity.admission.lock() {
                *statistics = admission_stats.clone();
                admission_dirty = false;
            }
            last_stats_publish = Instant::now();
            last_published_active = 0;
            let Some(job) = jobs.blocking_recv() else {
                break;
            };
            waiting.push(job);
        } else {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    jobs.close();
    for job in waiting
        .drain(..)
        .chain(std::iter::from_fn(|| jobs.try_recv().ok()))
    {
        let _ = job
            .events
            .try_send(ModelEvent::Unavailable("GPU worker stopped".into()));
    }
    for mut a in active.drain(..) {
        if lifecycle.name() != "failed"
            && let Err(error) = model.finish_request(&mut a.request, false)
        {
            lifecycle.fail(orinfer_engine::error::EngineError::take(error, true));
        }
        match a.delivery {
            Delivery::Inline(mut output) => {
                // Shutdown discards outstanding presentation work; no pending packet
                // may keep an owner alive or emit after its terminal error.
                output.pending = None;
                let _ = output
                    .mailbox
                    .job
                    .events
                    .try_send(ModelEvent::Unavailable("GPU worker stopped".into()));
            }
            Delivery::Async(handle) => {
                let _ = handle.raw_tx.try_send(postprocess::RawEvent::Unavailable(
                    "GPU worker stopped".into(),
                ));
            }
        }
    }
    for mailbox in &mut completed {
        mailbox.flush();
    }
    activity.active.store(0, Ordering::Relaxed);
    activity.queued.store(0, Ordering::Relaxed);
    if let Ok(stats) = serde_json::to_string(&model.scheduler_statistics()) {
        eprintln!("SCHEDULER {stats}");
    }
    if let Ok(stats) = serde_json::to_string(&output_pipeline) {
        eprintln!("OUTPUT_PIPELINE {stats}");
    }
}

fn receive_waiting(
    waiting: &mut Vec<Job>,
    jobs: &mut mpsc::Receiver<Job>,
    activity: Option<&Activity>,
) {
    while waiting.len() < 128 {
        match jobs.try_recv() {
            Ok(job) => waiting.push(job),
            Err(_) => break,
        }
    }
    waiting.retain(|job| {
        if job.limits.queue_ms != 0
            && job.queued.elapsed().as_millis() >= job.limits.queue_ms as u128
        {
            if let Some(activity) = activity {
                activity
                    .http_counters
                    .queue_timeouts
                    .fetch_add(1, Ordering::Relaxed);
            }
            let _ = job
                .events
                .try_send(ModelEvent::Deadline(deadline::Deadline::Queue));
            return false;
        }
        !job.events.is_closed()
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn mailbox() -> (Mailbox, mpsc::Receiver<ModelEvent>) {
        let (events, receiver) = mpsc::channel(1);
        let job = Job {
            _slot: Some(Arc::new(
                Arc::new(tokio::sync::Semaphore::new(1))
                    .try_acquire_owned()
                    .unwrap(),
            )),
            _memory: None,
            limits: Limits::default(),
            prepared: Prepared {
                tool_format: output::ToolFormat::Qwen,
                audios: vec![],
                input: vec![1],
                images: vec![],
                max_tokens: 16,
                ignore_eos: false,
                sampling: Default::default(),
                tools: vec![],
                tool_schemas: None,
                tool_choice: json!("auto"),
                parallel: false,
                stops: vec![],
                thinking: false,
                structured: false,
                constrained_tools: false,
                stream: true,
                include_usage: false,
                constraint: None,
                prefix_hints: vec![],
            },
            events,
            id: "test".into(),
            created: 0,
            queued: Instant::now(),
            hint: None,
            shared_prefix: None,
        };
        (Mailbox::new(job), receiver)
    }

    #[test]
    fn complete_responses_skip_stream_chunks_but_keep_disconnect_detection() {
        let (mut mailbox, receiver) = mailbox();
        mailbox.job.prepared.stream = false;
        let delta = output::OutputDelta::Content("译文".into());
        for _ in 0..100 {
            assert!(mailbox.delta_typed("test", &delta, None));
        }
        assert!(mailbox.pending.is_empty());
        assert!(receiver.is_empty());
        drop(receiver);
        assert!(!mailbox.delta_typed("test", &delta, None));
    }
    #[test]
    fn long_prefill_does_not_start_the_slow_reader_deadline_early() {
        let (mut mailbox, _receiver) = mailbox();
        mailbox.progress = Instant::now() - std::time::Duration::from_secs(120);
        assert!(mailbox.send(ModelEvent::Chunk(json!(1).to_string())));
        assert!(!mailbox.failed);
        assert!(mailbox.send(ModelEvent::Chunk(json!(2).to_string())));
        mailbox.progress = Instant::now() - std::time::Duration::from_secs(120);
        assert!(!mailbox.flush());
        assert!(mailbox.failed);
    }
    #[test]
    fn admission_collects_arrivals_and_discards_disconnected_waiters() {
        let (sender, mut jobs) = mpsc::channel(4);
        let (first, first_receiver) = mailbox();
        let (cancelled, cancelled_receiver) = mailbox();
        sender.try_send(first.job).unwrap();
        sender.try_send(cancelled.job).unwrap();
        drop(cancelled_receiver);
        let mut waiting = Vec::new();
        receive_waiting(&mut waiting, &mut jobs, None);
        assert_eq!(waiting.len(), 1);
        let (arrival, arrival_receiver) = mailbox();
        sender.try_send(arrival.job).unwrap();
        receive_waiting(&mut waiting, &mut jobs, None);
        assert_eq!(waiting.len(), 2);
        drop((first_receiver, arrival_receiver));
        receive_waiting(&mut waiting, &mut jobs, None);
        assert!(waiting.is_empty());
    }

    #[test]
    fn queue_deadline_releases_the_waiter_and_keeps_later_requests_usable() {
        let (sender, mut jobs) = mpsc::channel(4);
        let (mut expired, mut expired_receiver) = mailbox();
        expired.job.limits.queue_ms = 1;
        expired.job.queued = Instant::now() - std::time::Duration::from_secs(1);
        sender.try_send(expired.job).unwrap();
        let (live, mut live_receiver) = mailbox();
        sender.try_send(live.job).unwrap();
        let mut waiting = Vec::new();
        receive_waiting(&mut waiting, &mut jobs, None);
        assert_eq!(waiting.len(), 1);
        assert!(matches!(
            expired_receiver.try_recv().unwrap(),
            ModelEvent::Deadline(deadline::Deadline::Queue)
        ));
        assert!(expired_receiver.is_closed());
        assert!(live_receiver.try_recv().is_err());
        waiting[0]
            .events
            .try_send(ModelEvent::Chunk(json!(1).to_string()))
            .unwrap();
        assert!(matches!(
            live_receiver.try_recv().unwrap(),
            ModelEvent::Chunk(_)
        ));
    }

    #[test]
    fn full_transport_retains_event_order_without_blocking_worker() {
        let (mut mailbox, mut receiver) = mailbox();
        for id in 0..3 {
            assert!(mailbox.send(ModelEvent::Chunk(json!(id).to_string())));
        }
        assert_eq!(mailbox.pending.len(), 2);
        for id in 0..3 {
            let expected = json!(id).to_string();
            assert!(matches!(receiver.try_recv().unwrap(), ModelEvent::Chunk(v) if v == expected));
            assert!(mailbox.flush());
        }
        assert!(mailbox.pending.is_empty());
        assert_eq!(mailbox.bytes, 0);
    }

    #[test]
    fn slow_or_disconnected_client_has_bounded_retained_output() {
        let (mut mailbox, receiver) = mailbox();
        assert!(mailbox.send(ModelEvent::Chunk(json!(0).to_string())));
        assert!(!mailbox.send(ModelEvent::Chunk(json!("x".repeat(512 * 1024)).to_string())));
        assert!(mailbox.failed);
        assert_eq!(mailbox.pending.len(), 1);
        assert!(!mailbox.send(ModelEvent::Complete(axum::body::Bytes::new())));
        drop(receiver);
        assert!(!mailbox.flush());
        assert!(mailbox.pending.is_empty());
    }
    #[test]
    fn large_probability_completion_uses_reserved_budget_without_unbounding_chunks() {
        let (mut mailbox, _receiver) = mailbox();
        mailbox.job.prepared.sampling.top_logprobs = Some(20);
        mailbox.job.prepared.max_tokens = 1024;
        assert!(mailbox.send(ModelEvent::Chunk(json!(0).to_string())));
        assert!(mailbox.send(ModelEvent::Complete(axum::body::Bytes::from(
            "x".repeat(640 * 1024)
        ))));
        assert_eq!(mailbox.pending.len(), 1);
        assert!(!mailbox.failed);
        let (mut mailbox, _receiver) = self::mailbox();
        mailbox.job.prepared.sampling.top_logprobs = Some(20);
        assert!(mailbox.send(ModelEvent::Chunk(json!(0).to_string())));
        assert!(!mailbox.send(ModelEvent::Chunk(json!("x".repeat(640 * 1024)).to_string())));
    }
    #[test]
    fn completed_mailbox_releases_admission_slot_immediately() {
        let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let (events, _receiver) = mpsc::channel(1);
        let mut job = mailbox().0.job;
        job.events = events;
        job._slot = Some(Arc::new(
            Arc::clone(&semaphore).try_acquire_owned().unwrap(),
        ));
        assert_eq!(semaphore.available_permits(), 0);
        let mut completed = VecDeque::new();
        push_completed(&mut completed, Mailbox::new(job));
        assert_eq!(semaphore.available_permits(), 1);
        assert_eq!(completed.len(), 1);
    }

    #[tokio::test]
    async fn async_postprocessor_streams_typed_deltas_logprobs_and_cancels_on_drop() {
        let codec = Arc::new(token_boundary::tests::codec());
        let activity = Arc::new(Activity::default());
        let (mut mailbox, mut client_rx) = mailbox();
        mailbox.job.prepared.stream = true;
        mailbox.job.prepared.include_usage = true;
        mailbox.job.prepared.sampling.top_logprobs = Some(1);
        // Simulate worker taking `job.prepared.input` before spawning async postprocessing.
        let prompt_tokens = 42usize;
        mailbox.job.prepared.input.clear();
        let (raw_tx, raw_rx) = mpsc::channel(16);
        let task = tokio::spawn(postprocess::run_async_postprocessor(
            Arc::clone(&codec),
            Arc::from("test-model"),
            mailbox.job,
            prompt_tokens,
            Arc::clone(&activity),
            raw_rx,
        ));
        let ids = codec.tokenizer.encode("hello", false).unwrap();
        let scores = ids
            .get_ids()
            .iter()
            .map(|&token| orinfer_engine::sampling::TokenLogprob {
                token,
                logprob: -0.5,
                top: vec![(token, -0.5)],
            })
            .collect();
        raw_tx
            .send(postprocess::RawEvent::Tokens(pipeline::Tokens {
                tokens: ids.get_ids().to_vec(),
                scores,
            }))
            .await
            .unwrap();
        raw_tx
            .send(postprocess::RawEvent::Finish {
                exhausted: false,
                prefix: Default::default(),
                speculation: Default::default(),
            })
            .await
            .unwrap();
        drop(raw_tx);
        let mut chunks = Vec::new();
        let mut completed = false;
        while let Some(ev) = client_rx.recv().await {
            match ev {
                ModelEvent::Chunk(s) => chunks.push(serde_json::from_str::<Value>(&s).unwrap()),
                ModelEvent::Complete(_) => {
                    completed = true;
                    break;
                }
                _ => panic!("unexpected event"),
            }
        }
        task.await.unwrap();
        assert!(completed);
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let text: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(text, "hello");
        assert!(
            chunks
                .iter()
                .any(|c| c["choices"][0]["logprobs"]["content"].is_array())
        );
        assert_eq!(
            chunks.last().unwrap()["usage"]["prompt_tokens"],
            prompt_tokens
        );
        assert_eq!(
            chunks.last().unwrap()["usage"]["completion_tokens"],
            ids.len()
        );
        assert_eq!(
            chunks.last().unwrap()["usage"]["total_tokens"],
            prompt_tokens + ids.len()
        );
        assert_eq!(activity.http_counters.completed.load(Ordering::Relaxed), 1);

        // Verify disconnect closes raw_tx promptly.
        let (mailbox, client_rx) = self::mailbox();
        let (raw_tx, raw_rx) = mpsc::channel(16);
        let task = tokio::spawn(postprocess::run_async_postprocessor(
            Arc::clone(&codec),
            Arc::from("test-model"),
            mailbox.job,
            0,
            Arc::clone(&activity),
            raw_rx,
        ));
        drop(client_rx);
        task.await.unwrap();
        assert!(raw_tx.is_closed());
    }
}
