//! Typed SSE/JSON serialization, zero-DOM logprobs and off-GPU async post-processing.
use super::*;
use serde::Serialize;

#[derive(Serialize)]
struct Chunk<'a, D: Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChunkChoice<'a, D>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<()>,
}

#[derive(Serialize)]
struct ChunkChoice<'a, D: Serialize> {
    index: usize,
    delta: D,
    finish_reason: Option<&'a str>,
    logprobs: Option<StreamLogprobs<'a>>,
}

#[derive(Serialize)]
struct StreamLogprobs<'a> {
    content: &'a [EmittedScore],
    refusal: Option<()>,
}

#[derive(Serialize)]
struct RoleDelta {
    role: &'static str,
    content: &'static str,
}

#[derive(Serialize)]
struct ContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct ReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[derive(Serialize)]
struct ToolCallStartDelta<'a> {
    tool_calls: [ToolCallStartItem<'a>; 1],
}

#[derive(Serialize)]
struct ToolCallStartItem<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallStartFn<'a>,
}

#[derive(Serialize)]
struct ToolCallStartFn<'a> {
    name: &'a str,
    arguments: &'static str,
}

#[derive(Serialize)]
struct ToolCallArgsDelta<'a> {
    tool_calls: [ToolCallArgsItem<'a>; 1],
}

#[derive(Serialize)]
struct ToolCallArgsItem<'a> {
    index: usize,
    function: ToolCallArgsFn<'a>,
}

#[derive(Serialize)]
struct ToolCallArgsFn<'a> {
    arguments: &'a str,
}

#[derive(Serialize)]
struct EmptyDelta {}

#[derive(Serialize)]
struct UsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: UsagePayload,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct UsagePayload {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub completion_tokens_details: CompletionTokensDetails,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Serialize)]
struct CompletePayload<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [CompleteChoice<'a>; 1],
    usage: UsagePayload,
}

#[derive(Serialize)]
struct CompleteChoice<'a> {
    index: usize,
    message: Value,
    finish_reason: &'a str,
    logprobs: Option<StreamLogprobs<'a>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct TopLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct EmittedScore {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprob>,
}

pub(super) struct PendingScore {
    pub bytes: Vec<u8>,
    pub logprob: f64,
    pub top: Vec<(u32, f64)>,
}

impl PendingScore {
    pub(super) fn materialize(&self, visible: &[u8], codec: &ChatCodec) -> EmittedScore {
        let top_logprobs = self
            .top
            .iter()
            .map(|&(id, logprob)| {
                let bytes = codec.grammar.token_bytes_slice(id).unwrap_or_default();
                TopLogprob {
                    token: String::from_utf8_lossy(bytes).into_owned(),
                    logprob,
                    bytes: bytes.to_vec(),
                }
            })
            .collect();
        EmittedScore {
            token: String::from_utf8_lossy(visible).into_owned(),
            logprob: self.logprob,
            bytes: visible.to_vec(),
            top_logprobs,
        }
    }
}

fn serialize_chunk<D: Serialize>(
    id: &str,
    created: u64,
    model: &str,
    include_usage: bool,
    delta: D,
    finish_reason: Option<&str>,
    logprobs: Option<&[EmittedScore]>,
) -> String {
    let payload = Chunk {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [ChunkChoice {
            index: 0,
            delta,
            finish_reason,
            logprobs: logprobs.map(|content| StreamLogprobs {
                content,
                refusal: None,
            }),
        }],
        usage: include_usage.then_some(()),
    };
    serde_json::to_string(&payload).expect("typed chat chunk serializes")
}

pub(super) fn role_chunk(id: &str, created: u64, model: &str, include_usage: bool) -> String {
    serialize_chunk(
        id,
        created,
        model,
        include_usage,
        RoleDelta {
            role: "assistant",
            content: "",
        },
        None,
        None,
    )
}

pub(super) fn delta_chunk(
    id: &str,
    created: u64,
    model: &str,
    include_usage: bool,
    delta: &output::OutputDelta,
    logprobs: Option<&[EmittedScore]>,
) -> String {
    match delta {
        output::OutputDelta::Content(text) => serialize_chunk(
            id,
            created,
            model,
            include_usage,
            ContentDelta { content: text },
            None,
            logprobs,
        ),
        output::OutputDelta::Reasoning(text) => serialize_chunk(
            id,
            created,
            model,
            include_usage,
            ReasoningDelta {
                reasoning_content: text,
            },
            None,
            None,
        ),
        output::OutputDelta::ToolCallStart {
            index,
            id: call_id,
            name,
        } => serialize_chunk(
            id,
            created,
            model,
            include_usage,
            ToolCallStartDelta {
                tool_calls: [ToolCallStartItem {
                    index: *index,
                    id: call_id,
                    kind: "function",
                    function: ToolCallStartFn {
                        name,
                        arguments: "",
                    },
                }],
            },
            None,
            None,
        ),
        output::OutputDelta::ToolCallArgs { index, arguments } => serialize_chunk(
            id,
            created,
            model,
            include_usage,
            ToolCallArgsDelta {
                tool_calls: [ToolCallArgsItem {
                    index: *index,
                    function: ToolCallArgsFn { arguments },
                }],
            },
            None,
            None,
        ),
    }
}

pub(super) fn finish_chunk(
    id: &str,
    created: u64,
    model: &str,
    include_usage: bool,
    reason: &str,
) -> String {
    serialize_chunk(
        id,
        created,
        model,
        include_usage,
        EmptyDelta {},
        Some(reason),
        None,
    )
}

pub(super) fn usage_chunk(id: &str, created: u64, model: &str, usage: UsagePayload) -> String {
    serde_json::to_string(&UsageChunk {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [],
        usage,
    })
    .expect("typed usage chunk serializes")
}

pub(super) fn complete_bytes(
    id: &str,
    created: u64,
    model: &str,
    message: Value,
    reason: &str,
    logprobs: Option<&[EmittedScore]>,
    usage: UsagePayload,
) -> axum::body::Bytes {
    let payload = CompletePayload {
        id,
        object: "chat.completion",
        created,
        model,
        choices: [CompleteChoice {
            index: 0,
            message,
            finish_reason: reason,
            logprobs: logprobs.map(|content| StreamLogprobs {
                content,
                refusal: None,
            }),
        }],
        usage,
    };
    axum::body::Bytes::from(serde_json::to_vec(&payload).expect("typed completion serializes"))
}

pub(super) enum RawEvent {
    Tokens(pipeline::Tokens),
    Finish {
        exhausted: bool,
        prefix: orinfer_engine::prefix::Statistics,
        speculation: orinfer_engine::mtp::Statistics,
    },
    Failed(String),
    Unavailable(String),
}

/// Off-GPU async post-processor: runs detokenization, stateful protocol parsing,
/// logprobs alignment, and JSON/SSE serialization off the GPU owner thread.
pub(super) async fn run_async_postprocessor(
    codec: Arc<ChatCodec>,
    model: Arc<str>,
    job: Job,
    prompt_tokens: usize,
    activity: Arc<Activity>,
    mut rx: mpsc::Receiver<RawEvent>,
) {
    let mut response = Response::new_with_prompt_tokens(job, &codec, prompt_tokens);
    if response.mailbox.job.prepared.stream {
        let role = role_chunk(
            &response.mailbox.job.id,
            response.mailbox.job.created,
            &model,
            response.mailbox.job.prepared.include_usage,
        );
        if !send_async(&mut response.mailbox, &activity, ModelEvent::Chunk(role)).await {
            activity
                .http_counters
                .cancelled
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    let mut finished = false;
    loop {
        let event = tokio::select! {
            biased;
            event = rx.recv() => match event {
                Some(event) => event,
                None => break,
            },
            _ = response.mailbox.job.events.closed() => {
                response.ending = Some(Ending::Cancelled);
                break;
            }
        };
        match event {
            RawEvent::Tokens(packet) => {
                response.consume(packet, &codec, &model);
                if !drain_mailbox_async(&mut response.mailbox, &activity).await {
                    response.ending = Some(Ending::Cancelled);
                    break;
                }
                if matches!(response.ending, Some(Ending::Failed(_) | Ending::Cancelled)) {
                    break;
                }
            }
            RawEvent::Finish {
                exhausted,
                prefix,
                speculation,
            } => {
                finished = true;
                if let Err(error) =
                    response.finish_with_stats(exhausted, &prefix, &speculation, &codec, &model)
                {
                    activity
                        .http_counters
                        .failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = send_async(&mut response.mailbox, &activity, ModelEvent::Failed(error))
                        .await;
                } else if matches!(response.ending, Some(Ending::Cancelled)) {
                    activity
                        .http_counters
                        .cancelled
                        .fetch_add(1, Ordering::Relaxed);
                } else if matches!(response.ending, Some(Ending::Failed(_))) {
                    activity
                        .http_counters
                        .failed
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    activity
                        .http_counters
                        .completed
                        .fetch_add(1, Ordering::Relaxed);
                    if let Some(first_s) = response.first_token_s
                        && let Ok(mut measurements) = activity.measurements.lock()
                    {
                        measurements.observe(
                            super::super::metrics::Completed {
                                queue_s: response.queue_s,
                                first_s,
                                last_s: response.last_token_s.unwrap_or(first_s),
                                complete_s: response.mailbox.job.queued.elapsed().as_secs_f64(),
                                prompt_tokens: response.prompt_tokens,
                                output_tokens: response.count,
                            },
                            &prefix,
                        );
                    }
                }
                let _ = drain_mailbox_async(&mut response.mailbox, &activity).await;
                break;
            }
            RawEvent::Failed(error) => {
                finished = true;
                activity
                    .http_counters
                    .failed
                    .fetch_add(1, Ordering::Relaxed);
                let _ =
                    send_async(&mut response.mailbox, &activity, ModelEvent::Failed(error)).await;
                let _ = drain_mailbox_async(&mut response.mailbox, &activity).await;
                break;
            }
            RawEvent::Unavailable(error) => {
                finished = true;
                activity
                    .http_counters
                    .observe_status(StatusCode::SERVICE_UNAVAILABLE);
                let _ = send_async(
                    &mut response.mailbox,
                    &activity,
                    ModelEvent::Unavailable(error),
                )
                .await;
                let _ = drain_mailbox_async(&mut response.mailbox, &activity).await;
                break;
            }
        }
    }
    if !finished {
        if matches!(response.ending, Some(Ending::Failed(_))) {
            if let Some(Ending::Failed(err)) = response.ending.take() {
                activity
                    .http_counters
                    .failed
                    .fetch_add(1, Ordering::Relaxed);
                let _ = send_async(&mut response.mailbox, &activity, ModelEvent::Failed(err)).await;
                let _ = drain_mailbox_async(&mut response.mailbox, &activity).await;
            }
        } else if matches!(response.ending, Some(Ending::Cancelled)) {
            activity
                .http_counters
                .cancelled
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

async fn send_async(mailbox: &mut Mailbox, activity: &Activity, event: ModelEvent) -> bool {
    if !mailbox.send(event) && !mailbox.failed {
        return false;
    }
    drain_mailbox_async(mailbox, activity).await
}

pub(super) async fn drain_mailbox_async(mailbox: &mut Mailbox, activity: &Activity) -> bool {
    let timeout = Duration::from_millis(mailbox.job.limits.output_ms);
    while let Some((event, size)) = mailbox.pending.pop_front() {
        match tokio::time::timeout(timeout, mailbox.job.events.send(event)).await {
            Ok(Ok(())) => {
                mailbox.bytes = mailbox.bytes.saturating_sub(size);
                mailbox.progress = Instant::now();
            }
            Ok(Err(_)) => {
                mailbox.pending.clear();
                mailbox.bytes = 0;
                return false;
            }
            Err(_) => {
                mailbox.failed = true;
                mailbox.pending.clear();
                mailbox.bytes = 0;
                activity
                    .http_counters
                    .output_timeouts
                    .fetch_add(1, Ordering::Relaxed);
                let _ = mailbox
                    .job
                    .events
                    .try_send(ModelEvent::Deadline(deadline::Deadline::Output));
                return false;
            }
        }
    }
    !mailbox.failed && !mailbox.job.events.is_closed()
}
