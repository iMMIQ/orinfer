//! Shared bounded HTTP ingress, concurrent CPU preparation, and single-owner
//! GPU micro-batching for encoder services (embeddings and reranking).
use crate::{
    http::{
        ApiError, HttpCounters, RequestId, api_key, bearer_authorized, escape_prometheus_label,
    },
    server::{lifecycle::Lifecycle, listener, shutdown_signal, startup::WorkerLifetime},
};
use axum::http::StatusCode;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    path::{Component, Path},
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

type Result<T> = std::result::Result<T, String>;
const MAX_MICROBATCH_ITEMS: usize = 128;

pub(crate) struct Frontend {
    pub tokenizer: Tokenizer,
    pub hashes: BTreeMap<String, String>,
    pub context: usize,
    pub metadata: Value,
}
pub(crate) fn load_frontend_descriptor(root: &Path) -> Result<Frontend> {
    let bytes = std::fs::read(root.join("cache/model.json")).map_err(|e| e.to_string())?;
    let mut descriptor: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let hashes: BTreeMap<String, String> =
        serde_json::from_value(descriptor["frontend_assets"].take()).map_err(|e| e.to_string())?;
    for name in hashes.keys() {
        let mut components = Path::new(name).components();
        if components.next() != Some(Component::Normal(name.as_ref()))
            || components.next().is_some()
        {
            return Err("Invalid encoder frontend filename".into());
        }
    }
    let metadata = descriptor["metadata"].take();
    let context = metadata["max_context"]
        .as_u64()
        .ok_or("Missing encoder context")? as usize;
    let tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).map_err(|e| e.to_string())?;
    Ok(Frontend {
        tokenizer,
        hashes,
        context,
        metadata,
    })
}

pub(crate) fn unbounded_tokenizer(mut tokenizer: Tokenizer) -> Result<Tokenizer> {
    tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
}

/// Decoupled encoder pipeline: CPU preparation runs concurrently on the
/// blocking pool; only GPU execution runs on the single owner thread, with
/// zero-wait cross-request micro-batching.
pub(crate) trait Pipeline: 'static {
    type Frontend: Send + Sync + 'static;
    type Prepared: Send + 'static;
    type Output: Send + 'static;

    /// Collect remote HTTP(S) image URLs to pre-fetch asynchronously on Tokio.
    fn remote_image_urls(_frontend: &Self::Frontend, _request: &Value) -> Vec<String> {
        Vec::new()
    }

    /// CPU-only validation, image decode/resize, and tokenization.
    fn prepare(
        frontend: &Self::Frontend,
        request: Value,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<Self::Prepared>;

    /// Optional raw-body preparation path for protocols whose JSON key order is semantic.
    fn prepare_bytes(
        frontend: &Self::Frontend,
        _raw: &[u8],
        request: Value,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<Self::Prepared> {
        Self::prepare(frontend, request, prefetched)
    }

    /// Number of encoder sequences in this prepared request (for micro-batch budgeting).
    fn item_count(prepared: &Self::Prepared) -> usize;

    /// Single-owner GPU execution of a micro-batch of prepared requests.
    fn execute_batch(&mut self, batch: Vec<Self::Prepared>) -> Result<Vec<Result<Self::Output>>>;

    /// Format GPU output into the HTTP JSON response off the GPU thread.
    fn format_response(output: Self::Output) -> Value;

    /// Read-only capability metadata surfaced by `/health` and `/ui/api/state`.
    fn health_metadata(_frontend: &Self::Frontend) -> Value {
        json!({})
    }
}

struct Service<P: Pipeline> {
    frontend: Arc<P::Frontend>,
    sender: tokio::sync::mpsc::Sender<Job<P::Prepared, P::Output>>,
    slots: Arc<tokio::sync::Semaphore>,
    prep_workers: Arc<tokio::sync::Semaphore>,
    body_limit: usize,
    model: Arc<str>,
    key: Option<Arc<str>>,
    timeout_ms: u64,
    lifecycle: Arc<Lifecycle>,
    http_counters: Arc<HttpCounters>,
}
impl<P: Pipeline> Clone for Service<P> {
    fn clone(&self) -> Self {
        Self {
            frontend: Arc::clone(&self.frontend),
            sender: self.sender.clone(),
            slots: Arc::clone(&self.slots),
            prep_workers: Arc::clone(&self.prep_workers),
            body_limit: self.body_limit,
            model: Arc::clone(&self.model),
            key: self.key.clone(),
            timeout_ms: self.timeout_ms,
            lifecycle: Arc::clone(&self.lifecycle),
            http_counters: Arc::clone(&self.http_counters),
        }
    }
}

struct Job<Prepared, Output> {
    _slot: tokio::sync::OwnedSemaphorePermit,
    prepared: Prepared,
    result: tokio::sync::oneshot::Sender<Result<Output>>,
    deadline: Instant,
}

pub(crate) fn serve<P, F>(
    settings: crate::ServerConfig,
    routes: Vec<&'static str>,
    load: F,
) -> Result<()>
where
    P: Pipeline,
    F: FnOnce(&crate::ServerConfig) -> Result<(P::Frontend, P)> + Send + 'static,
{
    if !settings.default_request_params.is_empty() {
        return Err(
            "Encoder services accept request fields directly; Chat defaults are unsupported".into(),
        );
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(serve_async::<P, F>(settings, routes, load))
}

fn run_gpu_loop<P: Pipeline>(
    backend: &mut P,
    receiver: &mut tokio::sync::mpsc::Receiver<Job<P::Prepared, P::Output>>,
    http_counters: &HttpCounters,
) {
    let mut carried: Option<Job<P::Prepared, P::Output>> = None;
    loop {
        let first = match carried.take() {
            Some(job) => job,
            None => match receiver.blocking_recv() {
                Some(job) => job,
                None => break,
            },
        };
        let now = Instant::now();
        let mut batch = Vec::new();
        let mut total_items = 0usize;
        if first.result.is_closed() {
            http_counters.cancelled.fetch_add(1, Ordering::Relaxed);
        } else if now >= first.deadline {
            http_counters.queue_timeouts.fetch_add(1, Ordering::Relaxed);
            let _ = first
                .result
                .send(Err("Encoder request expired in queue".into()));
        } else {
            total_items += P::item_count(&first.prepared);
            batch.push(first);
        }
        // Coalesce any already-prepared waiting jobs up to MAX_MICROBATCH_ITEMS
        // with zero artificial delay.
        while total_items < MAX_MICROBATCH_ITEMS {
            let Ok(next) = receiver.try_recv() else {
                break;
            };
            if next.result.is_closed() {
                http_counters.cancelled.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if now >= next.deadline {
                http_counters.queue_timeouts.fetch_add(1, Ordering::Relaxed);
                let _ = next
                    .result
                    .send(Err("Encoder request expired in queue".into()));
                continue;
            }
            let n = P::item_count(&next.prepared);
            if !batch.is_empty() && total_items.saturating_add(n) > MAX_MICROBATCH_ITEMS {
                carried = Some(next);
                break;
            }
            total_items += n;
            batch.push(next);
        }
        if batch.is_empty() {
            continue;
        }
        let mut prepared = Vec::with_capacity(batch.len());
        let mut senders = Vec::with_capacity(batch.len());
        for job in batch {
            prepared.push(job.prepared);
            senders.push((job._slot, job.result));
        }
        match backend.execute_batch(prepared) {
            Ok(outcomes) => {
                for ((_slot, tx), outcome) in senders.into_iter().zip(outcomes) {
                    let _ = tx.send(outcome);
                }
            }
            Err(error) => {
                for (_slot, tx) in senders {
                    let _ = tx.send(Err(error.clone()));
                }
            }
        }
    }
}

async fn serve_async<P, F>(
    settings: crate::ServerConfig,
    routes: Vec<&'static str>,
    load: F,
) -> Result<()>
where
    P: Pipeline,
    F: FnOnce(&crate::ServerConfig) -> Result<(P::Frontend, P)> + Send + 'static,
{
    use axum::{
        Router,
        extract::DefaultBodyLimit,
        routing::{get, post},
    };
    let (listener, _socket_path) = listener::bind(&settings.listen)
        .await
        .map_err(|error| format!("Listener bind failed: {error}"))?;
    let slot_limit = settings.scheduler.max_active.max(32);
    let (sender, mut receiver) =
        tokio::sync::mpsc::channel::<Job<P::Prepared, P::Output>>(slot_limit.max(32));
    let (ready, initialized) = tokio::sync::oneshot::channel::<Result<Arc<P::Frontend>>>();
    let lifecycle: Arc<Lifecycle> = Default::default();
    let http_counters: Arc<HttpCounters> = Default::default();
    let listen = settings.listen.clone();
    let model: Arc<str> = settings.model.clone().into();
    let timeout_ms = settings.limits.output_ms;
    let drain_ms = settings.limits.drain_ms;
    let body_limit = settings.limits.request_body_mib << 20;
    let prep_worker_count = settings.limits.workers();
    let worker_lifecycle = Arc::clone(&lifecycle);
    let worker_counters = Arc::clone(&http_counters);
    let worker = std::thread::Builder::new()
        .name("orinfer-encoder-gpu".into())
        .spawn(move || {
            let _lifetime = WorkerLifetime::new();
            worker_lifecycle.supervise(|| {
                let initialize = || -> Result<_> {
                    let lock = crate::http::locked_file(&settings.gpu_lock)?;
                    let (frontend, backend) = load(&settings)?;
                    struct Loaded<P> {
                        backend: P,
                        _lock: std::fs::File,
                    }
                    Ok((
                        Arc::new(frontend),
                        Loaded {
                            backend,
                            _lock: lock,
                        },
                    ))
                };
                match initialize() {
                    Err(error) => {
                        let _ = ready.send(Err(error));
                    }
                    Ok((frontend, mut loaded)) => {
                        worker_lifecycle.ready();
                        if ready.send(Ok(frontend)).is_err() {
                            return;
                        }
                        run_gpu_loop(&mut loaded.backend, &mut receiver, &worker_counters);
                    }
                }
            })
        })
        .map_err(|e| e.to_string())?;
    let frontend = match initialized
        .await
        .map_err(|_| "Encoder GPU worker disconnected during startup".to_owned())
        .and_then(|r| r)
    {
        Ok(frontend) => frontend,
        Err(error) => {
            drop(sender);
            let _ = worker.join();
            return Err(error);
        }
    };
    let state = Service::<P> {
        frontend,
        sender,
        slots: Arc::new(tokio::sync::Semaphore::new(slot_limit)),
        prep_workers: Arc::new(tokio::sync::Semaphore::new(prep_worker_count)),
        body_limit,
        model,
        key: api_key(),
        timeout_ms,
        lifecycle: Arc::clone(&lifecycle),
        http_counters,
    };
    let mut router = Router::new()
        .route(
            "/",
            get(|headers: axum::http::HeaderMap| async move {
                crate::ui::root_or_text(&headers, "Orinfer is running")
            }),
        )
        .route("/ui", get(|| async { crate::ui::studio_page() }))
        .route("/ui/", get(|| async { crate::ui::studio_page() }))
        .route("/ui/assets/{name}", get(crate::ui::studio_asset))
        .route("/ui/api/state", get(ui_state::<P>))
        .route("/health", get(health::<P>))
        .route("/metrics", get(metrics::<P>))
        .route("/v1/models", get(models::<P>));
    for route in routes {
        router = router.route(route, post(inference_request::<P>));
    }
    let router = router
        .fallback(crate::http::not_found)
        .method_not_allowed_fallback(crate::http::method_not_allowed)
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(std::sync::atomic::AtomicU64::new(0)),
            crate::http::request_id_middleware,
        ))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state);
    eprintln!("API READY encoders at {listen}; concurrent preparation with GPU micro-batching");
    let shutdown_lifecycle = Arc::clone(&lifecycle);
    let result = listener
        .serve(router, async move {
            tokio::select! {
                _ = shutdown_signal() => {}
                _ = shutdown_lifecycle.failed() => {}
            }
            shutdown_lifecycle.drain();
        })
        .await
        .map_err(|e| e.to_string());
    let deadline = tokio::time::Instant::now() + Duration::from_millis(drain_ms);
    while !worker.is_finished() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    if !worker.is_finished() {
        return Err(format!(
            "Encoder GPU worker did not exit within drain timeout ({drain_ms}ms)"
        ));
    }
    tokio::task::spawn_blocking(move || worker.join())
        .await
        .map_err(|e| e.to_string())?
        .and_then(|outcome| outcome)
        .map_err(|_| "Encoder GPU worker panicked".to_owned())?;
    result
}

fn counted_error<P: Pipeline>(
    state: &Service<P>,
    status: StatusCode,
    message: impl Into<String>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    state.http_counters.observe_status(status);
    ApiError::from_status(status, message).into_response()
}

async fn health<P: Pipeline>(
    axum::extract::State(state): axum::extract::State<Service<P>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let status = if state.lifecycle.is_ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let mut payload = json!({
        "status": state.lifecycle.name(),
        "version": env!("CARGO_PKG_VERSION"),
        "model": state.model.as_ref(),
    });
    if let (Some(dst), Some(extra)) = (
        payload.as_object_mut(),
        P::health_metadata(&state.frontend).as_object(),
    ) {
        for (k, v) in extra {
            dst.insert(k.clone(), v.clone());
        }
    }
    (status, axum::Json(payload)).into_response()
}

async fn ui_state<P: Pipeline>(
    axum::extract::State(state): axum::extract::State<Service<P>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let meta = P::health_metadata(&state.frontend);
    let task = meta["task"].as_str().unwrap_or("encoder");
    let max_context = meta["max_context"].as_u64().unwrap_or(0);
    axum::Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "mode": "single_encoder",
        "auth_required": state.key.is_some(),
        "admin_enabled": false,
        "system": crate::ui::system_memory_snapshot(),
        "models": [{
            "id": state.model.as_ref(),
            "task": task,
            "state": state.lifecycle.name(),
            "max_context": max_context,
            "capabilities": meta,
            "active_requests": 0,
            "queued_requests": 0,
        }],
        "telemetry": {
            "active_requests": 0,
            "queued_requests": 0,
        }
    }))
    .into_response()
}

async fn metrics<P: Pipeline>(
    axum::extract::State(state): axum::extract::State<Service<P>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let model = escape_prometheus_label(&state.model);
    let mut out = String::with_capacity(1024);
    let label = format!("model=\"{model}\"");
    let _ = writeln!(
        out,
        "# HELP orinfer_lifecycle_ready Whether the encoder worker is ready (1=ready, 0=not ready)."
    );
    let _ = writeln!(out, "# TYPE orinfer_lifecycle_ready gauge");
    let _ = writeln!(
        out,
        "orinfer_lifecycle_ready{{{label}}} {}",
        usize::from(state.lifecycle.is_ready())
    );
    state.http_counters.render(&mut out, &label);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}

async fn models<P: Pipeline>(
    axum::extract::State(state): axum::extract::State<Service<P>>,
    headers: axum::http::HeaderMap,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !bearer_authorized(state.key.as_deref(), &headers) {
        return counted_error(&state, StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    axum::Json(json!({"object":"list","data":[{"id":state.model.as_ref(),"object":"model","owned_by":"orinfer"}]})).into_response()
}

async fn prefetch_urls(urls: Vec<String>) -> HashMap<String, Result<Vec<u8>>> {
    let unique: BTreeSet<String> = urls.into_iter().collect();
    if unique.is_empty() {
        return HashMap::new();
    }
    futures_util::stream::iter(unique)
        .map(|url| async move {
            let result = crate::server::fetch_remote_url(&url).await;
            (url, result)
        })
        .buffer_unordered(8)
        .collect()
        .await
}

async fn inference_request<P: Pipeline>(
    axum::extract::State(state): axum::extract::State<Service<P>>,
    _request_id: Option<axum::Extension<RequestId>>,
    headers: axum::http::HeaderMap,
    body: axum::body::Body,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !bearer_authorized(state.key.as_deref(), &headers) {
        return counted_error(&state, StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    if !state.lifecycle.is_ready() {
        return counted_error(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "Encoder GPU worker is not ready",
        );
    }
    let Ok(slot) = Arc::clone(&state.slots).try_acquire_owned() else {
        return counted_error(
            &state,
            StatusCode::TOO_MANY_REQUESTS,
            "Encoder ingress is full",
        );
    };
    let bytes = match axum::body::to_bytes(body, state.body_limit).await {
        Ok(bytes) => bytes,
        Err(e) => return counted_error(&state, StatusCode::PAYLOAD_TOO_LARGE, e.to_string()),
    };
    let request = match serde_json::from_slice::<Value>(&bytes) {
        Ok(value) => value,
        Err(e) => return counted_error(&state, StatusCode::BAD_REQUEST, e.to_string()),
    };
    let timeout = Duration::from_millis(state.timeout_ms);
    let deadline = Instant::now() + timeout;
    let urls = P::remote_image_urls(&state.frontend, &request);
    let prefetched = if urls.is_empty() {
        HashMap::new()
    } else {
        let remaining = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(remaining, prefetch_urls(urls)).await {
            Ok(map) => map,
            Err(_) => {
                state
                    .http_counters
                    .output_timeouts
                    .fetch_add(1, Ordering::Relaxed);
                return counted_error(
                    &state,
                    StatusCode::GATEWAY_TIMEOUT,
                    "Encoder media fetch timed out",
                );
            }
        }
    };
    let Ok(prep_permit) = Arc::clone(&state.prep_workers).acquire_owned().await else {
        return counted_error(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "Encoder preparation unavailable",
        );
    };
    let frontend = Arc::clone(&state.frontend);
    let prepared = match tokio::task::spawn_blocking(move || {
        let _prep = prep_permit;
        P::prepare_bytes(&frontend, &bytes, request, &prefetched)
    })
    .await
    {
        Ok(Ok(prepared)) => prepared,
        Ok(Err(error)) => return counted_error(&state, StatusCode::BAD_REQUEST, error),
        Err(error) => {
            return counted_error(&state, StatusCode::INTERNAL_SERVER_ERROR, error.to_string());
        }
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        state
            .http_counters
            .queue_timeouts
            .fetch_add(1, Ordering::Relaxed);
        return counted_error(
            &state,
            StatusCode::GATEWAY_TIMEOUT,
            "Encoder request timed out",
        );
    }
    let (result, receiver) = tokio::sync::oneshot::channel();
    if state
        .sender
        .try_send(Job {
            _slot: slot,
            prepared,
            result,
            deadline,
        })
        .is_err()
    {
        return counted_error(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "Encoder request queue is full",
        );
    }
    match tokio::time::timeout(remaining, receiver).await {
        Ok(Ok(Ok(output))) => {
            state
                .http_counters
                .completed
                .fetch_add(1, Ordering::Relaxed);
            axum::Json(P::format_response(output)).into_response()
        }
        Ok(Ok(Err(error))) => {
            state.http_counters.failed.fetch_add(1, Ordering::Relaxed);
            counted_error(&state, StatusCode::BAD_REQUEST, error)
        }
        Ok(Err(_)) => counted_error(
            &state,
            StatusCode::SERVICE_UNAVAILABLE,
            "Encoder GPU worker disconnected",
        ),
        Err(_) => {
            state
                .http_counters
                .output_timeouts
                .fetch_add(1, Ordering::Relaxed);
            counted_error(
                &state,
                StatusCode::GATEWAY_TIMEOUT,
                "Encoder request timed out",
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct EchoPipeline {
        batches: Arc<AtomicUsize>,
    }
    impl Pipeline for EchoPipeline {
        type Frontend = ();
        type Prepared = Value;
        type Output = Value;

        fn prepare(
            _frontend: &Self::Frontend,
            request: Value,
            _prefetched: &HashMap<String, Result<Vec<u8>>>,
        ) -> Result<Self::Prepared> {
            Ok(request)
        }
        fn item_count(prepared: &Self::Prepared) -> usize {
            prepared["items"].as_u64().unwrap_or(1) as usize
        }
        fn execute_batch(
            &mut self,
            batch: Vec<Self::Prepared>,
        ) -> Result<Vec<Result<Self::Output>>> {
            self.batches.fetch_add(1, Ordering::Relaxed);
            let batch_size = batch.len();
            Ok(batch
                .into_iter()
                .map(|mut req| {
                    req["batch_size"] = json!(batch_size);
                    Ok(req)
                })
                .collect())
        }
        fn format_response(output: Self::Output) -> Value {
            output
        }
    }

    fn test_service(
        sender: tokio::sync::mpsc::Sender<Job<Value, Value>>,
        slots: Arc<tokio::sync::Semaphore>,
        model: &str,
        key: Option<&str>,
    ) -> Service<EchoPipeline> {
        let lifecycle: Arc<Lifecycle> = Default::default();
        lifecycle.ready();
        Service {
            frontend: Arc::new(()),
            sender,
            slots,
            prep_workers: Arc::new(tokio::sync::Semaphore::new(4)),
            body_limit: 32 << 20,
            model: model.into(),
            key: key.map(Arc::from),
            timeout_ms: 10000,
            lifecycle,
            http_counters: Default::default(),
        }
    }

    #[tokio::test]
    async fn encoder_health_matches_the_model_manager_readiness_contract() {
        let (sender, _receiver) = tokio::sync::mpsc::channel(1);
        let state = test_service(
            sender,
            Arc::new(tokio::sync::Semaphore::new(1)),
            "test-rerank",
            Some("test-key"),
        );
        let response = health::<EchoPipeline>(axum::extract::State(state)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            value,
            json!({"status":"ready","version":env!("CARGO_PKG_VERSION"),"model":"test-rerank"})
        );
    }

    #[tokio::test]
    async fn cancelled_encoder_handler_retains_its_ingress_permit_until_job_drops() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let state = test_service(sender, Arc::clone(&slots), "embed", None);
        let handler = tokio::spawn(inference_request::<EchoPipeline>(
            axum::extract::State(state),
            None,
            axum::http::HeaderMap::new(),
            axum::body::Body::from(r#"{"model":"embed","input":"hello"}"#),
        ));
        let job = receiver.recv().await.unwrap();
        assert_eq!(job.prepared["input"], "hello");
        assert_eq!(slots.available_permits(), 0);
        handler.abort();
        let _ = handler.await;
        assert!(job.result.is_closed());
        assert_eq!(slots.available_permits(), 0);
        drop(job);
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn microbatch_coalesces_queued_requests_and_respects_item_budget() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let slots = Arc::new(tokio::sync::Semaphore::new(8));
        let counters = Arc::new(HttpCounters::default());
        let batches = Arc::new(AtomicUsize::new(0));
        let mut backend = EchoPipeline {
            batches: Arc::clone(&batches),
        };
        let mut rxs = Vec::new();
        for (idx, items) in [(0, 80), (1, 40), (2, 30)] {
            let permit = Arc::clone(&slots).acquire_owned().await.unwrap();
            let (tx, rx) = tokio::sync::oneshot::channel();
            sender
                .send(Job {
                    _slot: permit,
                    prepared: json!({"id": idx, "items": items}),
                    result: tx,
                    deadline: Instant::now() + Duration::from_secs(10),
                })
                .await
                .unwrap();
            rxs.push(rx);
        }
        drop(sender);
        let worker_counters = Arc::clone(&counters);
        tokio::task::spawn_blocking(move || {
            run_gpu_loop(&mut backend, &mut receiver, &worker_counters);
        })
        .await
        .unwrap();
        // 80 + 40 = 120 <= 128 coalesce into batch 1; 30 overflows into batch 2.
        assert_eq!(batches.load(Ordering::Relaxed), 2);
        assert_eq!(rxs[0].try_recv().unwrap().unwrap()["batch_size"], 2);
        assert_eq!(rxs[1].try_recv().unwrap().unwrap()["batch_size"], 2);
        assert_eq!(rxs[2].try_recv().unwrap().unwrap()["batch_size"], 1);
    }
}
