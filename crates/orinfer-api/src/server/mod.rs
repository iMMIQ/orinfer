pub(crate) mod audio;
pub(crate) mod batch;
mod chat;
mod continuous;
mod deadline;
pub(crate) mod defaults;
mod grammar;
mod image;
pub(crate) use image::{
    decode_rgb, fetch_remote_url, load_source, resize_rgb8_catmull_rom, resize_shape,
};
pub(crate) mod lifecycle;
pub(crate) mod listener;
mod metrics;
mod output;
mod preparation;
#[cfg(test)]
mod render_test;
pub(crate) mod startup;
mod thinking;
mod token_boundary;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State, rejection::BytesRejection},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use chat::{ChatCodec, ChatRequest, Prepared};
use futures_util::StreamExt;
pub(crate) use lifecycle::shutdown_signal;
use orinfer_engine::model::Model;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};

type Result<T> = std::result::Result<T, String>;
use crate::{PreprocessingLimits as Limits, ServerConfig as Settings};
use orinfer_engine::execution::LoadOptions;
#[derive(Clone)]
struct Service {
    jobs: mpsc::Sender<Job>,
    slots: Arc<tokio::sync::Semaphore>,
    codec: Arc<ChatCodec>,
    model: Arc<str>,
    instance_id: Arc<str>,
    context: usize,
    mtp_drafts: usize,
    prompt_lookup: bool,
    verify_weights: bool,
    resident_experts: orinfer_engine::execution::ResidentExperts,
    vision: Option<orinfer_engine::vision::VisionSpec>,
    api_key: Option<Arc<str>>,
    ids: Arc<AtomicU64>,
    scheduler: orinfer_engine::scheduler::Options,
    preparation: Arc<preparation::Pool>,
    limits: Limits,
    default_request_params: Arc<serde_json::Map<String, Value>>,
    default_max_completion_tokens: usize,
    activity: Arc<continuous::Activity>,
}
struct Job {
    _slot: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    _memory: Option<Arc<preparation::Lease>>,
    limits: Limits,
    prepared: Prepared,
    events: mpsc::Sender<ModelEvent>,
    id: String,
    created: u64,
    queued: Instant,
    hint: Option<orinfer_engine::scheduler::RequestHint>,
    /// Offline lookahead: Some retains only known shared prompt branches.
    shared_prefix: Option<usize>,
}
enum ModelEvent {
    Chunk(String),
    Complete(axum::body::Bytes),
    Failed(String),
    Unavailable(String),
    Deadline(deadline::Deadline),
}

fn stream_payload(event: Option<ModelEvent>) -> (String, bool) {
    match event {
        Some(ModelEvent::Chunk(payload)) => (payload, false),
        Some(ModelEvent::Complete(_)) => ("[DONE]".into(), true),
        Some(ModelEvent::Failed(message)) => (json!({"error":{"message":message,"type":"server_error","code":"generation_error"}}).to_string(), true),
        Some(ModelEvent::Unavailable(message)) => (json!({"error":{"message":message,"type":"server_error","code":"service_unavailable"}}).to_string(), true),
        Some(ModelEvent::Deadline(deadline)) => (deadline.payload().to_string(), true),
        None => (json!({"error":{"message":"GPU worker disconnected before completion","type":"server_error","code":"worker_disconnected"}}).to_string(), true),
    }
}

pub fn run(settings: Settings) -> Result<()> {
    settings.validate()?;
    let descriptor: Value = serde_json::from_slice(
        &std::fs::read(settings.model_dir.join("cache/model.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if !descriptor["metadata"]["embedding"].is_null() {
        return crate::embeddings::serve(settings);
    }
    if !descriptor["metadata"]["reranking"].is_null() {
        return crate::reranking::serve(settings);
    }
    if !descriptor["metadata"]["decision"].is_null() {
        return crate::decision::serve(settings);
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let result = runtime.block_on(serve_with_descriptor(settings, Some(descriptor)));
    // Dropping a runtime normally waits forever for cancelled blocking tasks.
    runtime.shutdown_timeout(std::time::Duration::from_secs(2));
    result
}
fn router(state: Service) -> Router {
    let limits = state.limits;
    let ids = Arc::clone(&state.ids);
    Router::new()
        .route(
            "/",
            get(|headers: HeaderMap| async move {
                crate::ui::root_or_text(&headers, "Orinfer is running")
            }),
        )
        .route("/ui", get(|| async { crate::ui::studio_page() }))
        .route("/ui/", get(|| async { crate::ui::studio_page() }))
        .route("/ui/assets/{name}", get(crate::ui::studio_asset))
        .route("/ui/api/state", get(ui_state))
        .route("/health", get(health))
        .route("/metrics", get(metrics::endpoint))
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions/render",
            post(render).layer(axum::middleware::from_fn_with_state(
                state.clone(),
                preparation::render_ingress,
            )),
        )
        .route(
            "/v1/chat/completions",
            post(completions).layer(axum::middleware::from_fn_with_state(
                state.clone(),
                preparation::ingress,
            )),
        )
        .route(
            "/v1/audio/transcriptions",
            post(audio::transcriptions).layer(axum::middleware::from_fn_with_state(
                state.clone(),
                preparation::ingress,
            )),
        )
        .fallback(crate::http::not_found)
        .method_not_allowed_fallback(crate::http::method_not_allowed)
        .layer(DefaultBodyLimit::max(limits.request_body_mib * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(
            ids,
            crate::http::request_id_middleware,
        ))
        .with_state(state)
}
#[cfg(test)]
async fn serve(settings: Settings) -> Result<()> {
    serve_with_descriptor(settings, None).await
}
async fn serve_with_descriptor(settings: Settings, descriptor: Option<Value>) -> Result<()> {
    let started = Instant::now();
    let (listener, _socket_path) = listener::bind(&settings.listen)
        .await
        .map_err(|error| format!("Listener bind failed: {error}"))?;
    let worker = startup::start_with_descriptor(&settings, descriptor).await?;
    let state = worker.state.clone();
    let shutdown = Arc::clone(&worker.shutdown);
    let lifecycle = Arc::clone(&state.activity.lifecycle);
    let context = state.context;
    let scheduler = state.scheduler;
    let limits = state.limits;
    let router = router(state);
    eprintln!(
        "API READY http://{}/v1; context {context}; continuous_batching=true, max_active={}, queue 128; startup={:.3}s",
        settings.listen,
        scheduler.max_active,
        started.elapsed().as_secs_f64()
    );
    let shutdown_at = Arc::new(std::sync::Mutex::new(None));
    let signal_shutdown_at = Arc::clone(&shutdown_at);
    let signal_shutdown = Arc::clone(&shutdown);
    let draining = Arc::new(tokio::sync::Notify::new());
    let signal_draining = Arc::clone(&draining);
    let signal_lifecycle = Arc::clone(&lifecycle);
    let result = {
        let shutdown = async move {
            tokio::select! {
                _ = shutdown_signal() => {
                    signal_lifecycle.drain();
                }
                _ = signal_lifecycle.failed() => {
                    signal_shutdown.store(true, Ordering::Relaxed);
                }
            }
            if let Ok(mut started) = signal_shutdown_at.lock() {
                *started = Some(Instant::now());
            }
            signal_draining.notify_one();
        };
        let server = listener.serve(router, shutdown);
        tokio::pin!(server);
        tokio::select! {
            result = &mut server => result.map_err(|e| e.to_string()),
            _ = draining.notified() => {
                match tokio::time::timeout(std::time::Duration::from_millis(limits.drain_ms), &mut server).await {
                    Ok(result) => result.map_err(|e| e.to_string()),
                    Err(_) => Err("HTTP drain deadline exceeded".into()),
                }
            }
        }
    };
    shutdown.store(true, Ordering::Relaxed);
    let remaining_ms = shutdown_at
        .lock()
        .ok()
        .and_then(|v| *v)
        .map(|at| {
            limits
                .drain_ms
                .saturating_sub(at.elapsed().as_millis().min(u64::MAX as u128) as u64)
        })
        .unwrap_or(limits.drain_ms);
    let stop_timeout_ms = remaining_ms.max(limits.drain_ms.min(90_000));
    worker.stop(stop_timeout_ms).await?;
    if let Some(failure) = lifecycle.failure() {
        return Err(format!("GPU worker failed: {}", failure.message));
    }
    result
}
pub(crate) fn api_key() -> Option<Arc<str>> {
    crate::http::api_key()
}
pub(crate) fn bearer_authorized(key: Option<&str>, headers: &HeaderMap) -> bool {
    crate::http::bearer_authorized(key, headers)
}
fn authorized(state: &Service, headers: &HeaderMap) -> bool {
    bearer_authorized(state.api_key.as_deref(), headers)
}
pub(crate) fn error(status: StatusCode, message: impl Into<String>) -> Response {
    crate::http::ApiError::from_status(status, message).into_response()
}
fn counted_error(state: &Service, status: StatusCode, message: impl Into<String>) -> Response {
    state.activity.http_counters.observe_status(status);
    error(status, message)
}
pub(super) fn generate_instance_id() -> Arc<str> {
    let mut random = [0u8; 8];
    let _ = getrandom::fill(&mut random);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    format!("{nanos:x}-{pid:x}-{}", hex::encode(random)).into()
}
async fn health(State(state): State<Service>) -> Response {
    let output_limit = state.default_max_completion_tokens;
    (if state.activity.lifecycle.is_ready() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }, Json(
        json!({"status":state.activity.lifecycle.name(),"version":env!("CARGO_PKG_VERSION"),"instance_id":state.instance_id.as_ref(),"failure":state.activity.lifecycle.failure(),"model":state.model.as_ref(),"max_context":state.context,
        "frontend_assets":state.codec.asset_hashes,
        "verify_weights":state.verify_weights,
        "resident_experts":state.resident_experts,
        "default_request_params":state.default_request_params.as_ref(),
        "image_preprocess_cache":state.preparation.images.statistics(),
        "preparation_statistics":state.preparation.statistics(),
        "tokenization_cache":state.codec.tokenization_cache_statistics(),
        "image_limits":{"history_tokens":state.vision.as_ref().map(|v|v.max_features),"tokens_per_image":state.vision.as_ref().and_then(|v|v.max_image_tokens),"request_body_mib":state.limits.request_body_mib},
        "chat_capabilities":{"streaming":true,"default_stream":state.default_request_params.get("stream").and_then(Value::as_bool).unwrap_or(false),"max_choices":1,
            "response_formats":["text","json_object","json_schema"],"constraint_backend":"llguidance",
            "tools":{"function":state.codec.tools_supported,"strict":state.codec.tools_supported,"required":state.codec.tools_supported,"incremental_arguments":state.codec.tools_supported},
            "logprobs":true,"max_top_logprobs":20,"logit_bias":true,"stored_completions":false,
            "images":state.vision.is_some(),"video":false,"audio":state.codec.audio.is_some(),"default_max_completion_tokens":output_limit,
            "thinking_token_budget":true,"chat_template_kwargs":true,"prompt_cache":{"key":true,"retention":["in-memory","24h"],"persistent":false,"ttl_guaranteed":false}},
        "mtp":{"enabled":state.mtp_drafts>0,"max_drafts":state.mtp_drafts},
        "prompt_lookup":{"enabled":state.prompt_lookup && state.mtp_drafts>0},
        "continuous_batching":true,"scheduler":state.scheduler,
        "scheduler_statistics":state.activity.statistics.lock().ok().map(|s| s.clone()),
        "admission_statistics":state.activity.admission.lock().ok().map(|s| s.clone()),
        "output_pipeline_statistics":state.activity.output_pipeline.lock().ok().map(|s| s.clone()),
        "active_requests":state.activity.active.load(Ordering::Relaxed),
        "queued_requests":state.activity.queued.load(Ordering::Relaxed)}),
    )).into_response()
}
async fn ui_state(State(state): State<Service>) -> Response {
    let task = if state.codec.audio.is_some() {
        "asr"
    } else if state.vision.is_some() {
        "vision"
    } else {
        "chat"
    };
    let modalities = match task {
        "asr" => json!(["audio", "text"]),
        "vision" => json!(["text", "image"]),
        _ => json!(["text"]),
    };
    let active = state.activity.active.load(Ordering::Relaxed);
    let queued = state.activity.queued.load(Ordering::Relaxed);
    let measurements = state
        .activity
        .measurements
        .lock()
        .map(|m| m.snapshot())
        .unwrap_or_else(|_| json!({}));
    let stats = state
        .activity
        .statistics
        .lock()
        .ok()
        .map(|s| s.clone())
        .unwrap_or_default();
    let backend_health = stats.backend_health.as_ref();
    let img_cache = state.preparation.images.snapshot();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "mode": "single_chat",
        "auth_required": state.api_key.is_some(),
        "admin_enabled": false,
        "system": crate::ui::system_memory_snapshot(),
        "models": [{
            "id": state.model.as_ref(),
            "task": task,
            "state": state.activity.lifecycle.name(),
            "max_context": state.context,
            "active_requests": active,
            "queued_requests": queued,
            "capabilities": {
                "task": task,
                "modalities": modalities,
                "streaming": true,
                "images": state.vision.is_some(),
                "audio": state.codec.audio.is_some(),
                "tools": state.codec.tools_supported,
                "logprobs": true,
                "thinking_token_budget": true,
                "response_formats": ["text", "json_object", "json_schema"],
                "default_max_completion_tokens": state.default_max_completion_tokens,
            },
            "default_request_params": state.default_request_params.as_ref(),
        }],
        "telemetry": {
            "active_requests": active,
            "queued_requests": queued,
            "measurements": measurements,
            "mtp": {"enabled": state.mtp_drafts > 0, "max_drafts": state.mtp_drafts},
            "prompt_lookup": state.prompt_lookup && state.mtp_drafts > 0,
            "scheduler": state.scheduler,
            "scheduler_statistics": stats,
            "image_cache": {
                "resident_bytes": img_cache.resident_bytes,
                "entries": img_cache.entries,
                "hits": img_cache.hits,
                "misses": img_cache.misses,
                "reference_hits": img_cache.reference_hits,
            },
            "device_prefix_bytes": backend_health.map(|h| h.device_prefix_bytes).unwrap_or(0),
            "device_prefix_entries": backend_health.map(|h| h.device_prefix_entries).unwrap_or(0),
            "host_prefix_bytes": backend_health.map(|h| h.host_prefix_bytes).unwrap_or(0),
            "host_prefix_entries": backend_health.map(|h| h.host_prefix_entries).unwrap_or(0),
        }
    }))
    .into_response()
}
async fn models(State(state): State<Service>, headers: HeaderMap) -> Response {
    if !authorized(&state, &headers) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    Json(json!({"object":"list","data":[{"id":state.model.as_ref(),"object":"model","created":0,"owned_by":"orinfer"}]})).into_response()
}
fn is_json_content_type(headers: &HeaderMap) -> bool {
    let Some(value) = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let mime = value
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    mime == "application/json" || (mime.starts_with("application/") && mime.ends_with("+json"))
}
async fn completions(
    State(state): State<Service>,
    axum::Extension(admission): axum::Extension<preparation::Ingress>,
    request_id: Option<axum::Extension<crate::http::RequestId>>,
    headers: HeaderMap,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    prepare_chat(
        state,
        admission,
        request_id.map(|r| r.0),
        headers,
        body,
        false,
    )
    .await
}
async fn render(
    State(state): State<Service>,
    axum::Extension(admission): axum::Extension<preparation::Ingress>,
    request_id: Option<axum::Extension<crate::http::RequestId>>,
    headers: HeaderMap,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    prepare_chat(
        state,
        admission,
        request_id.map(|r| r.0),
        headers,
        body,
        true,
    )
    .await
}
async fn prepare_chat(
    state: Service,
    admission: preparation::Ingress,
    request_id: Option<crate::http::RequestId>,
    headers: HeaderMap,
    body: std::result::Result<Bytes, BytesRejection>,
    render: bool,
) -> Response {
    if !is_json_content_type(&headers) {
        return counted_error(
            &state,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected request with `Content-Type: application/json`",
        );
    }
    let bytes = match body {
        Ok(b) => b,
        Err(e) => return counted_error(&state, e.status(), e.body_text()),
    };
    let request = match defaults::decode_bytes(&bytes, &state.default_request_params, render) {
        Ok(request) => request,
        Err(e) => return counted_error(&state, StatusCode::BAD_REQUEST, e),
    };
    drop(bytes);
    prepare_chat_request(state, admission, request_id, request, Vec::new(), render).await
}
async fn prepare_chat_request(
    state: Service,
    admission: preparation::Ingress,
    request_id: Option<crate::http::RequestId>,
    request: chat::ChatRequest,
    raw_audios: Vec<Option<Vec<u8>>>,
    render: bool,
) -> Response {
    let preparation::Ingress { slot, body } = admission;
    let estimate = preparation::request_memory(
        &request,
        state.context,
        state.vision.as_ref(),
        state.limits.memory_mib,
        state.codec.max_tokens(&request),
    );
    let memory_mib = estimate.mib;
    if memory_mib as usize > state.limits.memory_mib {
        return counted_error(
            &state,
            StatusCode::BAD_REQUEST,
            "Request exceeds preprocessing memory budget",
        );
    }
    let mut timing = preparation::Timing::default();
    let waiting = Instant::now();
    let mut memory = match Arc::clone(&state.preparation.memory)
        .acquire_many_owned(memory_mib)
        .await
    {
        Ok(permit) => permit,
        Err(_) => {
            state
                .activity
                .http_counters
                .observe_status(StatusCode::SERVICE_UNAVAILABLE);
            return crate::http::ApiError::service_unavailable("Preprocessing memory unavailable")
                .into_response();
        }
    };
    // Request bytes are now accounted under `state.preparation.memory`; release
    // the 16-slot body parser permit early so other HTTP requests can parse.
    drop(body);
    timing.memory_wait_s = waiting.elapsed().as_secs_f64();
    // Fetch any remote HTTP(S) images asynchronously on Tokio before acquiring
    // a blocking CPU preparation worker. Dropping the handler cancels fetches.
    let prefetched_images = if state.vision.is_some() && request.model == state.model.as_ref() {
        image::prefetch_remote_urls(&request.messages, request.image_processing.max_images).await
    } else {
        std::collections::HashMap::new()
    };
    let waiting = Instant::now();
    let cpu = match Arc::clone(&state.preparation.workers).acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => {
            return counted_error(
                &state,
                StatusCode::SERVICE_UNAVAILABLE,
                "Preprocessing unavailable",
            );
        }
    };
    timing.worker_wait_s = waiting.elapsed().as_secs_f64();
    let codec = Arc::clone(&state.codec);
    let model = Arc::clone(&state.model);
    let context = state.context;
    let vision = state.vision.clone();
    let image_cache = Arc::clone(&state.preparation.images);
    let cancellation = preparation::Cancellation::default();
    let flag = cancellation.flag();
    let pool = Arc::clone(&state.preparation);
    let prepared = match tokio::task::spawn_blocking(move || {
        // Admission and memory belong to actual work, including after handler cancellation.
        let _cpu = cpu;
        let mut preparation = estimate.context(flag);
        preparation.images = Some(image_cache);
        preparation.prefetched_images = prefetched_images;
        preparation.raw_audios = raw_audios;
        preparation.timing = timing;
        let started = Instant::now();
        let result = (|| -> Result<_> {
            preparation.checkpoint(0)?;
            let prepared =
                codec.prepare(request, &model, context, vision.as_ref(), &mut preparation)?;
            preparation.checkpoint(0)?;
            if !prepared.audios.is_empty() || !prepared.images.is_empty() {
                preparation.release_media_scratch(&mut memory);
            }
            Ok(prepared)
        })();
        preparation.timing.prepare_s = started.elapsed().as_secs_f64();
        pool.observe(&preparation.timing, result.is_err());
        result.map(|prepared| {
            (
                prepared,
                slot,
                preparation.lease(memory),
                preparation.timing,
            )
        })
    })
    .await
    {
        Ok(Ok(prepared)) => prepared,
        Ok(Err(e)) => return counted_error(&state, StatusCode::BAD_REQUEST, e),
        Err(e) => {
            state
                .activity
                .http_counters
                .observe_status(StatusCode::INTERNAL_SERVER_ERROR);
            return crate::http::ApiError::internal(e.to_string()).into_response();
        }
    };
    let (prepared, slot, memory, timing) = prepared;
    let memory = Arc::new(memory);
    if !state.activity.lifecycle.is_ready() {
        return counted_error(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "GPU worker is not ready",
        );
    }
    if render {
        return retain_output_memory(Json(json!({"model":state.model.as_ref(),"token_ids":prepared.input,"token_count":prepared.input.len(),"multimodal":!prepared.images.is_empty() || !prepared.audios.is_empty()})).into_response(), memory);
    }
    let Some(slot) = slot else {
        return counted_error(
            &state,
            StatusCode::INTERNAL_SERVER_ERROR,
            "Generation admission is missing",
        );
    };
    let stream = prepared.stream;
    let (events, mut responses) = mpsc::channel(64);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let serial = state.ids.fetch_add(1, Ordering::Relaxed);
    let job = Job {
        _slot: Some(slot),
        _memory: Some(Arc::clone(&memory)),
        limits: state.limits,
        prepared,
        events,
        id: format!("chatcmpl-{created}-{}-{serial}", std::process::id()),
        created,
        queued: Instant::now(),
        hint: None,
        shared_prefix: None,
    };
    orinfer_engine::logging::log_async(format!(
        "{} ({}): preparation {}",
        job.id,
        request_id.as_ref().map_or("-", |r| r.0.as_ref()),
        serde_json::to_string(&timing).unwrap_or_default()
    ));
    if let Err(e) = state.jobs.try_send(job) {
        return match e {
            mpsc::error::TrySendError::Full(_) => {
                state
                    .activity
                    .http_counters
                    .observe_status(StatusCode::TOO_MANY_REQUESTS);
                crate::http::ApiError::queue_full("Request queue is full").into_response()
            }
            _ => counted_error(
                &state,
                StatusCode::SERVICE_UNAVAILABLE,
                "GPU worker unavailable",
            ),
        };
    }
    if stream {
        let events =
            futures_util::stream::unfold((responses, false), |(mut receiver, done)| async move {
                if done {
                    return None;
                }
                let (payload, terminal) = stream_payload(receiver.recv().await);
                Some((
                    Ok::<_, Infallible>(Event::default().data(payload)),
                    (receiver, terminal),
                ))
            });
        retain_output_memory(
            Sse::new(events)
                .keep_alive(KeepAlive::default())
                .into_response(),
            memory,
        )
    } else {
        while let Some(event) = responses.recv().await {
            match event {
                ModelEvent::Complete(bytes) => {
                    return retain_output_memory(
                        (
                            [(axum::http::header::CONTENT_TYPE, "application/json")],
                            bytes,
                        )
                            .into_response(),
                        memory,
                    );
                }
                ModelEvent::Failed(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
                ModelEvent::Unavailable(e) => return error(StatusCode::SERVICE_UNAVAILABLE, e),
                ModelEvent::Deadline(deadline) => return deadline.response(),
                ModelEvent::Chunk(_) => {}
            }
        }
        error(StatusCode::SERVICE_UNAVAILABLE, "GPU worker disconnected")
    }
}
fn retain_output_memory(response: Response, memory: Arc<preparation::Lease>) -> Response {
    let (parts, body) = response.into_parts();
    let stream = futures_util::stream::unfold(
        (body.into_data_stream(), memory),
        |(mut body, memory)| async move { body.next().await.map(|data| (data, (body, memory))) },
    );
    Response::from_parts(parts, axum::body::Body::from_stream(stream))
}
async fn wait_worker(worker: &std::thread::JoinHandle<()>, timeout_ms: u64) -> bool {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
    while !worker.is_finished() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    true
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    #[tokio::test]
    async fn deadlines_have_the_same_typed_outcome_in_http_and_sse() {
        for deadline in [deadline::Deadline::Queue, deadline::Deadline::Output] {
            let (payload, terminal) = stream_payload(Some(ModelEvent::Deadline(deadline)));
            assert!(terminal);
            let payload: Value = serde_json::from_str(&payload).unwrap();
            let response = deadline.response();
            assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
            let retryable = matches!(deadline, deadline::Deadline::Queue);
            assert_eq!(response.headers().contains_key("retry-after"), retryable);
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), payload);
            assert_eq!(payload["error"]["retryable"], retryable);
            assert_ne!(payload["error"]["code"], "generation_error");
        }
        let response = error(StatusCode::TOO_MANY_REQUESTS, "Request queue is full");
        assert_eq!(response.headers()["retry-after"], "1");
    }
    #[tokio::test]
    async fn context_overflow_has_a_client_recognizable_code_and_parameter() {
        let response = error(
            StatusCode::BAD_REQUEST,
            "max_completion_tokens: Request exceeds the context window of 100 tokens: 90 prompt tokens + 20 output tokens",
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        assert_eq!(body["error"]["param"], "max_completion_tokens");
    }
    #[tokio::test]
    async fn output_memory_is_held_until_http_body_finishes_or_is_dropped() {
        for consume in [false, true] {
            let permits = Arc::new(tokio::sync::Semaphore::new(1));
            let context = preparation::Context::new(Arc::new(AtomicBool::new(false)), 1 << 20);
            let memory = Arc::new(context.lease(Arc::clone(&permits).try_acquire_owned().unwrap()));
            let response = retain_output_memory(Json(json!({"ok":true})).into_response(), memory);
            assert_eq!(permits.available_permits(), 0);
            if consume {
                axum::body::to_bytes(response.into_body(), 1024)
                    .await
                    .unwrap();
            } else {
                drop(response);
            }
            assert_eq!(permits.available_permits(), 1);
        }
    }
    #[tokio::test]
    async fn stuck_worker_cannot_block_shutdown_indefinitely() {
        let (release, gate) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            gate.recv().unwrap();
        });
        assert!(!wait_worker(&worker, 5).await);
        release.send(()).unwrap();
        assert!(wait_worker(&worker, 1000).await);
        worker.join().unwrap();
    }
    #[tokio::test]
    async fn capacity_rejection_is_a_service_error_in_http_and_sse() {
        use axum::body::to_bytes;
        let (payload, terminal) = stream_payload(Some(ModelEvent::Unavailable("capacity".into())));
        assert!(terminal);
        assert_eq!(
            serde_json::from_str::<Value>(&payload).unwrap()["error"]["code"],
            "service_unavailable"
        );
        let response = error(StatusCode::SERVICE_UNAVAILABLE, "capacity");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"],
            "service_unavailable"
        );
    }
    #[test]
    fn abnormal_worker_eof_cannot_look_like_successful_partial_output() {
        let (payload, terminal) = stream_payload(None);
        assert!(terminal);
        assert!(serde_json::from_str::<Value>(&payload).unwrap()["error"].is_object());
        assert_ne!(payload, "[DONE]");
        assert!(stream_payload(Some(ModelEvent::Failed("fault".into()))).1);
        assert_eq!(
            stream_payload(Some(ModelEvent::Complete(axum::body::Bytes::new()))).0,
            "[DONE]"
        );
    }
}
