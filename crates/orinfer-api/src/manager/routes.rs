use super::*;
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use serde::Deserialize;
use std::{borrow::Cow, fmt::Write as _, future::IntoFuture};

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    crate::http::ApiError::from_status(status, message).into_response()
}
fn counted_error(manager: &Manager, status: StatusCode, message: impl Into<String>) -> Response {
    manager.http_counters.observe_status(status);
    error(status, message)
}
fn result(value: Result<Value>) -> Response {
    match value {
        Ok(value) => Json(value).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}
pub(super) fn authorized(manager: &Manager, headers: &HeaderMap) -> bool {
    crate::http::bearer_authorized(manager.api_key.as_deref(), headers)
}
async fn models(State(manager): State<Arc<Manager>>, headers: HeaderMap) -> Response {
    if !authorized(&manager, &headers) {
        return counted_error(&manager, StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    Json(json!({"object":"list","data":manager.records.read().await.keys().map(|name| json!({"id":name,"object":"model","owned_by":"orinfer","created":0})).collect::<Vec<_>>()})).into_response()
}
async fn metrics(State(manager): State<Arc<Manager>>) -> Response {
    let runners: Vec<_> = manager.runners.read().await.values().cloned().collect();
    let loaded = runners.len();
    let active: usize = runners
        .iter()
        .map(|r| r.active.load(Ordering::Acquire))
        .sum();
    let (req_bytes, load_bytes) = {
        let total = manager.budgets.lock().unwrap_or_else(|e| e.into_inner());
        (total.requests, total.loading)
    };
    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "# TYPE orinfer_manager_loaded_models gauge");
    let _ = writeln!(out, "orinfer_manager_loaded_models {loaded}");
    let _ = writeln!(out, "# TYPE orinfer_manager_active_requests gauge");
    let _ = writeln!(out, "orinfer_manager_active_requests {active}");
    let _ = writeln!(out, "# TYPE orinfer_manager_request_budget_bytes gauge");
    let _ = writeln!(out, "orinfer_manager_request_budget_bytes {req_bytes}");
    let _ = writeln!(out, "# TYPE orinfer_manager_loading_budget_bytes gauge");
    let _ = writeln!(out, "orinfer_manager_loading_budget_bytes {load_bytes}");
    manager
        .http_counters
        .render(&mut out, "service=\"manager\"");
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}
async fn completions(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    gateway(manager, headers, body, None).await
}

async fn transcriptions(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    forward_transcriptions(manager, headers, body).await
}
async fn render(State(manager): State<Arc<Manager>>, headers: HeaderMap, body: Body) -> Response {
    gateway_request(
        manager,
        headers,
        body,
        None,
        Some("/v1/chat/completions/render"),
    )
    .await
}

async fn embeddings(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    gateway_request(manager, headers, body, None, Some("/v1/embeddings")).await
}

async fn rerank(State(manager): State<Arc<Manager>>, headers: HeaderMap, body: Body) -> Response {
    gateway_request(manager, headers, body, None, Some("/v1/rerank")).await
}

async fn systemone(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    gateway_request(manager, headers, body, None, Some("/v1/systemone")).await
}

pub(super) async fn gateway(
    manager: Arc<Manager>,
    headers: HeaderMap,
    body: Body,
    protocol: Option<ollama::Kind>,
) -> Response {
    gateway_request(manager, headers, body, protocol, None).await
}

#[derive(Deserialize)]
struct RequestPeek<'a> {
    #[serde(default, borrow)]
    model: Option<Cow<'a, str>>,
    #[serde(default)]
    max_completion_tokens: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u64>,
}

async fn reserve_request_budget(
    manager: &Manager,
    record: &ModelRecord,
    max_output_tokens: Option<u64>,
    input_bytes: usize,
) -> Result<MemoryBudget> {
    let started = Instant::now();
    loop {
        let notified = manager.state_notify.notified();
        match manager
            .reserve_request_with_eviction_tokens(record, max_output_tokens, input_bytes)
            .await
        {
            Ok(budget) => return Ok(budget),
            Err(message) => {
                if !message.starts_with("Insufficient unified memory")
                    || manager.stopping.load(Ordering::Acquire)
                    || started.elapsed() >= Duration::from_secs(manager.config.load_timeout_s)
                {
                    return Err(message);
                }
                tokio::select! {
                    _ = notified => {}
                    _ = tokio::time::sleep(Duration::from_millis(100)) => {}
                }
            }
        }
    }
}

fn stream_upstream_response(
    response: reqwest::Response,
    lease: Lease,
    slot: tokio::sync::OwnedSemaphorePermit,
    memory: tokio::sync::OwnedSemaphorePermit,
    native_model: Option<String>,
) -> Response {
    let status = response.status();
    let response_headers = response.headers().clone();
    // The response stream retains the model lease and memory permits. Dropping
    // it cancels the upstream request and propagates backpressure without buffering SSE.
    let stream = futures_util::stream::unfold(
        (Box::pin(response.bytes_stream()), lease, slot, memory),
        |(mut stream, lease, slot, memory)| async {
            stream
                .next()
                .await
                .map(|chunk| (chunk, (stream, lease, slot, memory)))
        },
    );
    let mut output = Response::new(Body::from_stream(stream));
    *output.status_mut() = status;
    for name in [
        "content-type",
        "cache-control",
        "x-request-id",
        "retry-after",
    ] {
        if let Some(value) = response_headers.get(name) {
            output.headers_mut().insert(name, value.clone());
        }
    }
    if let Some(model) = native_model {
        output
            .extensions_mut()
            .insert(ollama::response::Context { model });
    }
    output
}

async fn peek_multipart_model(headers: &HeaderMap, bytes: &Bytes) -> Result<String> {
    let mut form = crate::server::audio::multipart(headers, bytes.clone())?;
    let mut model = None;
    while let Some(field) = form.next_field().await.map_err(|e| e.to_string())? {
        if field.name() == Some("model") {
            let value = field.text().await.map_err(|e| e.to_string())?;
            if value.is_empty() || value.len() > 256 {
                return Err("model is required".into());
            }
            model = Some(value);
            break;
        }
    }
    model.ok_or_else(|| "model is required".into())
}

async fn rebuild_multipart_with_model(
    headers: &HeaderMap,
    bytes: Bytes,
    target_model: &str,
) -> Result<reqwest::multipart::Form> {
    let mut form = crate::server::audio::multipart(headers, bytes)?;
    let mut out = reqwest::multipart::Form::new();
    while let Some(field) = form.next_field().await.map_err(|e| e.to_string())? {
        let name = field
            .name()
            .ok_or("Unnamed transcription field")?
            .to_owned();
        if name == "model" {
            let _ = field.bytes().await;
            out = out.text("model", target_model.to_owned());
        } else if name == "file" {
            let file_name = field.file_name().unwrap_or("audio.wav").to_owned();
            let mime = field.content_type().map(|m| m.to_string());
            let data = field.bytes().await.map_err(|e| e.to_string())?;
            let mut part = reqwest::multipart::Part::bytes(data.to_vec()).file_name(file_name);
            if let Some(mime) = mime {
                part = part.mime_str(&mime).map_err(|e| e.to_string())?;
            }
            out = out.part("file", part);
        } else {
            let value = field.text().await.map_err(|e| e.to_string())?;
            out = out.text(name, value);
        }
    }
    Ok(out)
}

async fn admit_request_body(
    manager: &Arc<Manager>,
    headers: &HeaderMap,
    body: Body,
    multiplier: usize,
) -> std::result::Result<
    (
        tokio::sync::OwnedSemaphorePermit,
        tokio::sync::OwnedSemaphorePermit,
        Bytes,
    ),
    Box<Response>,
> {
    if !authorized(manager, headers) {
        return Err(Box::new(counted_error(
            manager,
            StatusCode::UNAUTHORIZED,
            "Invalid API key",
        )));
    }
    let Ok(slot) = Arc::clone(&manager.requests).try_acquire_owned() else {
        return Err(Box::new(counted_error(
            manager,
            StatusCode::TOO_MANY_REQUESTS,
            "Global request queue is full",
        )));
    };
    let body_mib = manager.config.worker_options.request_body_mib;
    let reserve = (body_mib * multiplier) as u32;
    let Ok(mut memory) = Arc::clone(&manager.body_memory)
        .acquire_many_owned(reserve)
        .await
    else {
        return Err(Box::new(counted_error(
            manager,
            StatusCode::SERVICE_UNAVAILABLE,
            "Service is stopping",
        )));
    };
    let bytes = axum::body::to_bytes(body, body_mib << 20)
        .await
        .map_err(|e| {
            Box::new(counted_error(
                manager,
                StatusCode::PAYLOAD_TOO_LARGE,
                e.to_string(),
            ))
        })?;
    let charge = bytes
        .len()
        .saturating_mul(multiplier)
        .div_ceil(1 << 20)
        .clamp(1, reserve as usize) as u32;
    drop(memory.split((reserve - charge) as usize));
    Ok((slot, memory, bytes))
}

fn with_forwarded_headers(
    mut upstream: reqwest::RequestBuilder,
    headers: &HeaderMap,
) -> reqwest::RequestBuilder {
    for key in ["authorization", "x-request-id"] {
        if let Some(value) = headers.get(key) {
            upstream = upstream.header(key, value);
        }
    }
    upstream
}

async fn finish_upstream(
    manager: &Manager,
    upstream: reqwest::RequestBuilder,
    lease: Lease,
    slot: tokio::sync::OwnedSemaphorePermit,
    memory: tokio::sync::OwnedSemaphorePermit,
    native_model: Option<String>,
) -> Response {
    let response = match upstream.send().await {
        Ok(r) => r,
        Err(e) => return counted_error(manager, StatusCode::BAD_GATEWAY, e.to_string()),
    };
    manager
        .http_counters
        .completed
        .fetch_add(1, Ordering::Relaxed);
    stream_upstream_response(response, lease, slot, memory, native_model)
}

/// Forward `/v1/audio/transcriptions` directly as raw multipart to the worker's
/// `/v1/audio/transcriptions` route, eliminating base64 inflation (which caused
/// 24 MiB audio uploads to exceed the 32 MiB JSON body limit with 413).
async fn forward_transcriptions(manager: Arc<Manager>, headers: HeaderMap, body: Body) -> Response {
    let (slot, memory, bytes) = match admit_request_body(&manager, &headers, body, 2).await {
        Ok(value) => value,
        Err(resp) => return *resp,
    };
    let input_bytes = bytes.len();
    let name = match peek_multipart_model(&headers, &bytes).await {
        Ok(name) => name,
        Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e),
    };
    if !manager.records.read().await.contains_key(&name) {
        return counted_error(
            &manager,
            StatusCode::NOT_FOUND,
            format!("Unknown model: {name}"),
        );
    }
    let (mut lease, record) = match manager.acquire(&name).await {
        Ok(value) => value,
        Err(e) => return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, e),
    };
    match reserve_request_budget(&manager, &record, Some(8192), input_bytes).await {
        Ok(budget) => lease.1 = Some(budget),
        Err(message) => return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, message),
    }
    let mut upstream = with_forwarded_headers(
        lease
            .0
            .client
            .post("http://localhost/v1/audio/transcriptions"),
        &headers,
    );
    upstream = if name == lease.0.model {
        if let Some(ct) = headers.get("content-type") {
            upstream = upstream.header("content-type", ct);
        }
        upstream.body(bytes)
    } else {
        match rebuild_multipart_with_model(&headers, bytes, &lease.0.model).await {
            Ok(form) => upstream.multipart(form),
            Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e),
        }
    };
    finish_upstream(&manager, upstream, lease, slot, memory, None).await
}

async fn gateway_request(
    manager: Arc<Manager>,
    headers: HeaderMap,
    body: Body,
    protocol: Option<ollama::Kind>,
    scoring: Option<&str>,
) -> Response {
    let (slot, memory, bytes) = match admit_request_body(&manager, &headers, body, 3).await {
        Ok(value) => value,
        Err(resp) => return *resp,
    };
    let input_bytes = bytes.len();

    // Zero-parse fast path for OpenAI JSON routes: peek only routing & budget
    // fields and forward original `Bytes` directly when no alias rewrite or
    // deployment default merge is required.
    if protocol.is_none() {
        let peek: RequestPeek<'_> = match serde_json::from_slice(&bytes) {
            Ok(p) => p,
            Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e.to_string()),
        };
        let Some(name) = peek.model.as_deref() else {
            return counted_error(&manager, StatusCode::BAD_REQUEST, "model is required");
        };
        let name = name.to_owned();
        let peek_output = peek.max_completion_tokens.or(peek.max_tokens);
        if !manager.records.read().await.contains_key(&name) {
            return counted_error(
                &manager,
                StatusCode::NOT_FOUND,
                format!("Unknown model: {name}"),
            );
        }
        let (mut lease, record) = match manager.acquire(&name).await {
            Ok(value) => value,
            Err(e) => return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, e),
        };
        let needs_defaults = (scoring.is_none() || scoring == Some("/v1/chat/completions/render"))
            && !record.options.default_request_params.is_empty();
        let needs_rewrite = name != lease.0.model;
        let path = scoring.unwrap_or("/v1/chat/completions");
        let upstream = with_forwarded_headers(
            lease.0.client.post(format!("http://localhost{path}")),
            &headers,
        );
        let upstream = if !needs_defaults && !needs_rewrite {
            if scoring != Some("/v1/chat/completions/render") {
                match reserve_request_budget(&manager, &record, peek_output, input_bytes).await {
                    Ok(budget) => lease.1 = Some(budget),
                    Err(message) => {
                        return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, message);
                    }
                }
            }
            upstream
                .header("content-type", "application/json")
                .body(bytes)
        } else {
            let mut request: Value = match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e.to_string()),
            };
            drop(bytes);
            if needs_defaults
                && let Err(message) = crate::server::defaults::merge(
                    &mut request,
                    &record.options.default_request_params,
                )
            {
                return counted_error(&manager, StatusCode::BAD_REQUEST, message);
            }
            request["model"] = json!(lease.0.model);
            if scoring != Some("/v1/chat/completions/render") {
                let output = request
                    .get("max_completion_tokens")
                    .or_else(|| request.get("max_tokens"))
                    .and_then(Value::as_u64);
                match reserve_request_budget(&manager, &record, output, input_bytes).await {
                    Ok(budget) => lease.1 = Some(budget),
                    Err(message) => {
                        return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, message);
                    }
                }
            }
            upstream.json(&request)
        };
        return finish_upstream(&manager, upstream, lease, slot, memory, None).await;
    }

    // Ollama native protocol path.
    let kind = protocol.unwrap();
    let raw_value: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e.to_string()),
    };
    drop(bytes);
    let mut native = match ollama::request::translate(raw_value, kind) {
        Ok(native) => native,
        Err(e) => return counted_error(&manager, StatusCode::BAD_REQUEST, e),
    };
    let mut request = std::mem::take(&mut native.chat);
    let Some(name) = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return counted_error(&manager, StatusCode::BAD_REQUEST, "model is required");
    };
    let name = ollama::resolve(&manager, &name).await;
    let Some(record) = manager.records.read().await.get(&name).cloned() else {
        return counted_error(
            &manager,
            StatusCode::NOT_FOUND,
            format!("Unknown model: {name}"),
        );
    };
    if let Err(e) = native.validate(&record) {
        return counted_error(&manager, StatusCode::BAD_REQUEST, e);
    }
    if native.empty && native.keep_alive == Some(0) {
        return match manager.stop(&name, false).await {
            Ok(()) => ollama::response::lifecycle(kind, &native.model, "unload", native.stream),
            Err(e) => counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, e),
        };
    }
    let (mut lease, record) = match manager.acquire(&name).await {
        Ok(value) => value,
        Err(e) => return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, e),
    };
    // An omitted keep_alive resets the TTL to the deployment default, just
    // as a subsequent Ollama request supersedes a previous keep_alive:0.
    lease.0.keep_alive_s.store(
        native.keep_alive.unwrap_or(manager.config.keep_alive_s),
        Ordering::Relaxed,
    );
    if native.empty {
        return ollama::response::lifecycle(kind, &native.model, "load", native.stream);
    }
    if let Err(message) =
        crate::server::defaults::merge(&mut request, &record.options.default_request_params)
    {
        return counted_error(&manager, StatusCode::BAD_REQUEST, message);
    }
    request["model"] = json!(lease.0.model);
    let output = request
        .get("max_completion_tokens")
        .or_else(|| request.get("max_tokens"))
        .and_then(Value::as_u64);
    match reserve_request_budget(&manager, &record, output, input_bytes).await {
        Ok(budget) => lease.1 = Some(budget),
        Err(message) => return counted_error(&manager, StatusCode::SERVICE_UNAVAILABLE, message),
    }
    let upstream = with_forwarded_headers(
        lease
            .0
            .client
            .post("http://localhost/v1/chat/completions")
            .json(&request),
        &headers,
    );
    finish_upstream(&manager, upstream, lease, slot, memory, Some(native.model)).await
}

#[derive(Deserialize)]
struct Import {
    name: String,
    path: PathBuf,
    #[serde(default)]
    options: Option<WorkerOptions>,
}
async fn import(State(manager): State<Arc<Manager>>, Json(input): Json<Import>) -> Response {
    let options = input
        .options
        .unwrap_or_else(|| manager.config.worker_options.clone());
    let record = match tokio::task::spawn_blocking(move || {
        registry::inspect(&input.name, &input.path, options)
    })
    .await
    {
        Ok(Ok(record)) => record,
        Ok(Err(e)) => return result(Err(e)),
        Err(e) => return result(Err(e.to_string())),
    };
    let inserted = record.clone();
    if let Err(e) = manager
        .update_records(|updated| {
            updated.insert(inserted.name.clone(), inserted);
            Ok(())
        })
        .await
    {
        return result(Err(e));
    }
    result(Ok(json!(record)))
}
async fn pull_model(
    State(manager): State<Arc<Manager>>,
    Json(mut input): Json<super::pull::Pull>,
) -> Response {
    if input.options.is_none() {
        input.options = Some(manager.config.worker_options.clone());
    }
    let data = manager.config.data_dir.clone();
    let record = match tokio::task::spawn_blocking(move || super::pull::pull(&data, input)).await {
        Ok(Ok(record)) => record,
        Ok(Err(error)) => return result(Err(error)),
        Err(error) => return result(Err(error.to_string())),
    };
    let inserted = record.clone();
    if let Err(error) = manager
        .update_records(|updated| {
            updated.insert(inserted.name.clone(), inserted);
            Ok(())
        })
        .await
    {
        return result(Err(error));
    }
    result(Ok(json!(record)))
}
#[derive(Deserialize)]
struct Name {
    name: String,
}
#[derive(Deserialize)]
struct Load {
    name: String,
    keep_alive_s: Option<u64>,
}
async fn load(State(manager): State<Arc<Manager>>, Json(input): Json<Load>) -> Response {
    match manager.acquire(&input.name).await {
        Ok((lease, _)) => {
            if let Some(seconds) = input.keep_alive_s {
                lease.0.keep_alive_s.store(seconds, Ordering::Relaxed);
            }
            result(Ok(
                json!({"model":input.name,"pid":lease.0.pid,"state":"ready"}),
            ))
        }
        Err(e) => result(Err(e)),
    }
}
#[derive(Deserialize)]
struct Stop {
    name: String,
    #[serde(default)]
    force: bool,
}
async fn stop(State(manager): State<Arc<Manager>>, Json(input): Json<Stop>) -> Response {
    result(
        manager
            .stop(&input.name, input.force)
            .await
            .map(|_| json!({"model":input.name,"state":"unloaded"})),
    )
}
async fn remove(State(manager): State<Arc<Manager>>, Json(input): Json<Name>) -> Response {
    if let Err(e) = manager.stop(&input.name, false).await {
        return result(Err(e));
    }
    let name = input.name.clone();
    if let Err(e) = manager
        .update_records(|updated| {
            updated.remove(&name);
            Ok(())
        })
        .await
    {
        return result(Err(e));
    }
    result(Ok(json!({"removed":input.name})))
}
async fn show(State(manager): State<Arc<Manager>>, Query(input): Query<Name>) -> Response {
    result(
        manager
            .records
            .read()
            .await
            .get(&input.name)
            .map(|r| json!(r))
            .ok_or_else(|| format!("Unknown model: {}", input.name)),
    )
}
async fn list(State(manager): State<Arc<Manager>>) -> Json<Value> {
    Json(json!(
        manager.records.read().await.values().collect::<Vec<_>>()
    ))
}
async fn ps(State(manager): State<Arc<Manager>>) -> Json<Value> {
    Json(manager.status().await)
}

#[derive(Deserialize)]
struct Logs {
    name: String,
    #[serde(default = "log_lines")]
    tail: usize,
}
fn log_lines() -> usize {
    100
}
async fn logs(State(manager): State<Arc<Manager>>, Json(input): Json<Logs>) -> Response {
    use std::io::{Read, Seek, SeekFrom};
    let record = manager.records.read().await.get(&input.name).cloned();
    let Some(record) = record else {
        return result(Err("Unknown model".into()));
    };
    let file = manager
        .directory
        .join(&runner_key(&record)[..16])
        .join("worker.log");
    let tail = input.tail.min(10000);
    let outcome = tokio::task::spawn_blocking(move || {
        let mut file = fs::File::open(file).map_err(|e| e.to_string())?;
        let length = file.metadata().map_err(|e| e.to_string())?.len();
        file.seek(SeekFrom::Start(length.saturating_sub(1 << 20)))
            .map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        file.take(1 << 20)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<_> = text.lines().rev().take(tail).collect();
        Ok(json!({"text":lines.into_iter().rev().collect::<Vec<_>>().join("\n")+"\n"}))
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);
    result(outcome)
}

#[derive(Deserialize)]
struct Batch {
    name: String,
    input: PathBuf,
    output: PathBuf,
    #[serde(default)]
    resume: bool,
    #[serde(default = "batch_order")]
    order: String,
    #[serde(default)]
    options: serde_json::Map<String, Value>,
    #[serde(default = "throughput")]
    scheduler_policy: String,
}
fn throughput() -> String {
    "throughput".into()
}
fn batch_order() -> String {
    "auto".into()
}
async fn batch(State(manager): State<Arc<Manager>>, Json(input): Json<Batch>) -> Response {
    if input
        .scheduler_policy
        .parse::<orinfer_engine::scheduler::Policy>()
        .is_err()
    {
        return result(Err("Invalid scheduler policy".into()));
    }
    if !input.input.is_absolute()
        || !input.output.is_absolute()
        || !matches!(input.order.as_str(), "auto" | "input")
    {
        return result(Err(
            "Batch requires absolute file paths and auto/input order".into(),
        ));
    }
    if let Err(e) = manager.stop(&input.name, false).await {
        return result(Err(e));
    }
    let prepared = async {
        let _transition = manager
            .transition
            .acquire()
            .await
            .map_err(|_| "Service is stopping")?;
        if manager.stopping.load(Ordering::Acquire) {
            return Err("Service is stopping".into());
        }
        let record = manager
            .records
            .read()
            .await
            .get(&input.name)
            .cloned()
            .ok_or("Unknown model")?;
        let key = runner_key(&record);
        let mut values = serde_json::to_value(&record.options).map_err(|e| e.to_string())?;
        values
            .as_object_mut()
            .ok_or("Invalid model options")?
            .extend(input.options.clone());
        let options: WorkerOptions = serde_json::from_value(values).map_err(|e| e.to_string())?;
        options.settings(&record.name, &record.path)?.validate()?;
        if manager.runners.read().await.contains_key(&key) {
            return Err("Model acquired by another request; retry the batch job".into());
        }
        manager.reserve_space(&record).await?;
        let directory = manager.directory.join(&key[..16]);
        let prep_dir = directory.clone();
        let (log, report) = tokio::task::spawn_blocking(move || -> Result<_> {
            private_directory(&prep_dir)?;
            let log = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(prep_dir.join("worker.log"))
                .map_err(|e| e.to_string())?;
            let report =
                fs::File::create(prep_dir.join("batch-report.json")).map_err(|e| e.to_string())?;
            Ok((log, report))
        })
        .await
        .map_err(|e| e.to_string())??;
        let mut command = manager.command();
        command
            .arg("batch")
            .arg(&record.path)
            .arg("--model")
            .arg(&record.name)
            .arg("--input")
            .arg(&input.input)
            .arg("--output")
            .arg(&input.output)
            .arg("--batch-order")
            .arg(&input.order)
            .arg("--scheduler-policy")
            .arg(&input.scheduler_policy)
            .arg("--gpu-lock")
            .arg(directory.join("gpu.lock"))
            .args(options.arguments())
            .stdin(std::process::Stdio::null())
            .stdout(report)
            .stderr(log);
        if input.resume {
            command.arg("--resume");
        }
        let child = command.spawn().map_err(|e| e.to_string())?;
        let pid = child.id().ok_or("Batch worker did not start")?;
        let pidfd = open_pidfd(pid);
        let runner = Arc::new(Runner {
            key: key.clone(),
            model: record.name,
            child: Mutex::new(child),
            pidfd,
            client: reqwest::Client::new(),
            active: AtomicUsize::new(1),
            last_used: SyncMutex::new(Instant::now()),
            keep_alive_s: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            loading: AtomicBool::new(false),
            directory,
            pid,
            batch: true,
            notify: Arc::clone(&manager.state_notify),
        });
        manager
            .runners
            .write()
            .await
            .insert(key, Arc::clone(&runner));
        Ok(Lease(runner, None))
    }
    .await;
    let lease = match prepared {
        Ok(lease) => lease,
        Err(e) => {
            manager.release_gpu_if_idle().await;
            return result(Err(e));
        }
    };
    let status = match lease.0.child.lock().await.wait().await {
        Ok(status) => status,
        Err(e) => return result(Err(e.to_string())),
    };
    let report_path = lease.0.directory.join("batch-report.json");
    let report = tokio::task::spawn_blocking(move || {
        fs::read(report_path)
            .map_err(|e| e.to_string())
            .and_then(|raw| serde_json::from_slice::<Value>(&raw).map_err(|e| e.to_string()))
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);
    let _transition = manager.transition.acquire().await;
    if let Err(e) = manager.remove_runner(&lease.0).await {
        return result(Err(e));
    }
    match report {
        Ok(report) => Json(json!({"success":status.success(),"report":report})).into_response(),
        Err(e) => result(Err(format!("Batch worker {status}: {e}"))),
    }
}

async fn ui_state(State(manager): State<Arc<Manager>>) -> Response {
    let records: Vec<ModelRecord> = manager.records.read().await.values().cloned().collect();
    let runners: Vec<Arc<Runner>> = manager.runners.read().await.values().cloned().collect();
    let (req_bytes, load_bytes) = {
        let total = manager.budgets.lock().unwrap_or_else(|e| e.into_inner());
        (total.requests, total.loading)
    };

    // Query ready workers in parallel with a tight timeout for live telemetry.
    let mut worker_telemetry = std::collections::HashMap::<String, Value>::new();
    let probes = futures_util::future::join_all(runners.iter().map(|runner| async move {
        if runner.loading.load(Ordering::Acquire) || runner.draining.load(Ordering::Acquire) {
            return (runner.key.clone(), None);
        }
        let resp = runner
            .client
            .get("http://localhost/ui/api/state")
            .timeout(Duration::from_millis(150))
            .send()
            .await
            .ok();
        let body = match resp {
            Some(r) if r.status().is_success() => r.json::<Value>().await.ok(),
            _ => None,
        };
        (runner.key.clone(), body)
    }))
    .await;
    for (key, body) in probes {
        if let Some(val) = body {
            worker_telemetry.insert(key, val);
        }
    }

    let mut total_active = 0usize;
    let mut total_queued = 0usize;
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut generated_tokens = 0u64;
    let mut device_prefix_bytes = 0u64;
    let mut host_prefix_bytes = 0u64;
    let mut models_out = Vec::with_capacity(records.len());

    for record in &records {
        let key = runner_key(record);
        let runner = runners.iter().find(|r| r.key == key);
        let probe = worker_telemetry.get(&key);
        let worker_model = probe
            .and_then(|v| v["models"].as_array())
            .and_then(|a| a.first());
        let worker_tel = probe.and_then(|v| v.get("telemetry"));

        let caps = worker_model
            .and_then(|m| m.get("capabilities"))
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| {
                crate::ui::inspect_model_capabilities(&record.path, &record.architecture)
            });
        let task = caps["task"].as_str().unwrap_or("chat").to_owned();

        let (state, active, queued, idle_s, keep_alive_s, pid) = if let Some(r) = runner {
            let st = if r.draining.load(Ordering::Acquire) {
                "draining"
            } else if r.loading.load(Ordering::Acquire) {
                "loading"
            } else if r.batch {
                "batch"
            } else {
                "ready"
            };
            let act = r.active.load(Ordering::Acquire);
            let q = worker_tel
                .and_then(|t| t["queued_requests"].as_u64())
                .unwrap_or(0) as usize;
            let idle = r
                .last_used
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .elapsed()
                .as_secs_f64();
            let ka = r.keep_alive_s.load(Ordering::Relaxed);
            total_active += act;
            total_queued += q;
            (st, act, q, Some(idle), Some(ka), Some(r.pid))
        } else {
            ("idle", 0, 0, None, None, None)
        };

        if let Some(tel) = worker_tel {
            if let Some(m) = tel.get("measurements") {
                prompt_tokens += m["prompt_tokens_total"].as_u64().unwrap_or(0);
                cached_tokens += m["cached_prompt_tokens_total"].as_u64().unwrap_or(0);
                generated_tokens += m["generated_tokens_total"].as_u64().unwrap_or(0);
            }
            device_prefix_bytes += tel["device_prefix_bytes"].as_u64().unwrap_or(0);
            host_prefix_bytes += tel["host_prefix_bytes"].as_u64().unwrap_or(0);
        }

        models_out.push(json!({
            "id": record.name,
            "task": task,
            "architecture": record.architecture,
            "state": state,
            "max_context": record.max_context,
            "weight_bytes": record.weight_bytes,
            "load_bytes": record.load_bytes,
            "active_requests": active,
            "queued_requests": queued,
            "idle_s": idle_s,
            "keep_alive_s": keep_alive_s,
            "pid": pid,
            "capabilities": caps,
            "default_request_params": record.options.default_request_params,
            "telemetry": worker_tel,
        }));
    }

    let hit_ratio = if prompt_tokens == 0 {
        0.0
    } else {
        cached_tokens as f64 / prompt_tokens as f64
    };

    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "mode": "managed",
        "auth_required": manager.api_key.is_some(),
        "admin_enabled": manager.config.ui_admin,
        "system": crate::ui::system_memory_snapshot(),
        "models": models_out,
        "telemetry": {
            "loaded_models": runners.len(),
            "registered_models": records.len(),
            "active_requests": total_active,
            "queued_requests": total_queued,
            "request_budget_bytes": req_bytes,
            "loading_budget_bytes": load_bytes,
            "device_prefix_bytes": device_prefix_bytes,
            "host_prefix_bytes": host_prefix_bytes,
            "measurements": {
                "prompt_tokens_total": prompt_tokens,
                "cached_prompt_tokens_total": cached_tokens,
                "generated_tokens_total": generated_tokens,
                "prefix_cache_hit_ratio": hit_ratio,
            }
        }
    }))
    .into_response()
}

fn require_ui_admin(manager: &Manager, headers: &HeaderMap) -> Option<Response> {
    if !manager.config.ui_admin {
        return Some(error(
            StatusCode::FORBIDDEN,
            "Web UI admin actions are disabled; restart with `orinfer serve --ui-admin` or use the CLI",
        ));
    }
    if !authorized(manager, headers) {
        return Some(counted_error(
            manager,
            StatusCode::UNAUTHORIZED,
            "Invalid API key",
        ));
    }
    None
}

async fn ui_admin_load(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    Json(input): Json<Load>,
) -> Response {
    if let Some(resp) = require_ui_admin(&manager, &headers) {
        return resp;
    }
    load(State(manager), Json(input)).await
}

async fn ui_admin_stop(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    Json(input): Json<Stop>,
) -> Response {
    if let Some(resp) = require_ui_admin(&manager, &headers) {
        return resp;
    }
    stop(State(manager), Json(input)).await
}

async fn ui_admin_logs(
    State(manager): State<Arc<Manager>>,
    headers: HeaderMap,
    Json(input): Json<Logs>,
) -> Response {
    if let Some(resp) = require_ui_admin(&manager, &headers) {
        return resp;
    }
    logs(State(manager), Json(input)).await
}

pub(super) fn public_router(manager: Arc<Manager>) -> Router {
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
        .route("/ui/api/admin/load", post(ui_admin_load))
        .route("/ui/api/admin/stop", post(ui_admin_stop))
        .route("/ui/api/admin/logs", post(ui_admin_logs))
        .route(
            "/health",
            get(|| async {
                Json(json!({"status":"ready","version":env!("CARGO_PKG_VERSION"),"service":"orinfer","lazy_loading":true}))
            }),
        )
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(completions))
        .route("/v1/chat/completions/render", post(render))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/systemone", post(systemone))
        .route("/systemone", post(systemone))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .merge(ollama::router())
        .fallback(crate::http::not_found)
        .method_not_allowed_fallback(crate::http::method_not_allowed)
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(AtomicU64::new(0)),
            crate::http::request_id_middleware,
        ))
        .with_state(manager)
}

pub(super) async fn serve(manager: Arc<Manager>) -> Result<()> {
    let socket = manager.directory.join("control.sock");
    if socket.exists() {
        fs::remove_file(&socket).map_err(|e| e.to_string())?;
    }
    let local = tokio::net::UnixListener::bind(&socket).map_err(|e| e.to_string())?;
    let public = tokio::net::TcpListener::bind(&manager.config.listen)
        .await
        .map_err(|e| e.to_string())?;
    let api = public_router(Arc::clone(&manager));
    let control = Router::new()
        .route("/models", get(list))
        .route("/ps", get(ps))
        .route("/show", get(show))
        .route("/ui/api/state", get(ui_state))
        .route("/v1/chat/completions", post(completions))
        .route("/v1/chat/completions/render", post(render))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/systemone", post(systemone))
        .route("/systemone", post(systemone))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/import", post(import))
        .route("/pull", post(pull_model))
        .route("/load", post(load))
        .route("/stop", post(stop))
        .route("/remove", post(remove))
        .route("/logs", post(logs))
        .route("/batch", post(batch))
        .with_state(Arc::clone(&manager));
    let (shutdown, wait) = tokio::sync::watch::channel(false);
    let mut public_wait = wait.clone();
    let mut local_wait = wait;
    let mut public_task = tokio::spawn(
        axum::serve(public, api)
            .with_graceful_shutdown(async move {
                let _ = public_wait.changed().await;
            })
            .into_future(),
    );
    let mut local_task = tokio::spawn(
        axum::serve(local, control)
            .with_graceful_shutdown(async move {
                let _ = local_wait.changed().await;
            })
            .into_future(),
    );
    let sweep_manager = Arc::clone(&manager);
    let sweeper = tokio::spawn(async move {
        while !sweep_manager.stopping.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_secs(1)).await;
            sweep_manager.sweep().await;
        }
    });
    eprintln!(
        "API READY http://{}/v1; lazy_loading=true; control={}",
        manager.config.listen,
        socket.display()
    );
    let outcome = tokio::select! {
        _ = crate::server::shutdown_signal() => Ok(()),
        result = &mut public_task => Err(format!("Public listener exited: {result:?}")),
        result = &mut local_task => Err(format!("Control listener exited: {result:?}")),
    };
    manager.stopping.store(true, Ordering::Release);
    manager.state_notify.notify_waiters();
    manager.requests.close();
    manager.body_memory.close();
    let _ = shutdown.send(true);
    sweeper.abort();
    // Readers can finish while draining; model processes remain alive until then.
    let drained = async {
        if !public_task.is_finished() {
            let _ = (&mut public_task).await;
        }
        if !local_task.is_finished() {
            let _ = (&mut local_task).await;
        }
    };
    if tokio::time::timeout(Duration::from_secs(30), drained)
        .await
        .is_err()
    {
        public_task.abort();
        local_task.abort();
    }
    let _transition = manager
        .transition
        .acquire()
        .await
        .map_err(|_| "Manager stopped")?;
    let runners: Vec<_> = manager.runners.read().await.values().cloned().collect();
    for runner in runners {
        manager.remove_runner(&runner).await?;
    }
    let _ = fs::remove_file(socket);
    outcome
}
