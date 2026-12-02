//! Shared HTTP protocol primitives, structured errors, auth, locks and telemetry.
use axum::{
    Json,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    fmt::Write,
    fs::{self, File},
    os::fd::AsRawFd,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErrorCode {
    InvalidRequest,
    ContextLengthExceeded,
    InvalidApiKey,
    QueueFull,
    ServiceUnavailable,
    NotFound,
    MethodNotAllowed,
    PayloadTooLarge,
    GatewayTimeout,
    ServerError,
}
impl ErrorCode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::InvalidApiKey => "invalid_api_key",
            Self::QueueFull => "queue_full",
            Self::ServiceUnavailable => "service_unavailable",
            Self::NotFound => "not_found",
            Self::MethodNotAllowed => "method_not_allowed",
            Self::PayloadTooLarge => "payload_too_large",
            Self::GatewayTimeout => "gateway_timeout",
            Self::ServerError => "server_error",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub code: ErrorCode,
    pub param: Option<String>,
    pub message: String,
    pub retry_after_s: Option<u64>,
}
impl ApiError {
    pub(crate) fn from_status(status: StatusCode, message: impl Into<String>) -> Self {
        let kind = match status {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::GATEWAY_TIMEOUT | StatusCode::REQUEST_TIMEOUT => "timeout_error",
            StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::BAD_GATEWAY => "server_error",
            _ => "invalid_request_error",
        };
        let message = message.into();
        let param = extract_param(&message).map(str::to_owned);
        let code = match status {
            StatusCode::BAD_REQUEST if message.contains("exceeds the context window") => {
                ErrorCode::ContextLengthExceeded
            }
            StatusCode::BAD_REQUEST => ErrorCode::InvalidRequest,
            StatusCode::UNAUTHORIZED => ErrorCode::InvalidApiKey,
            StatusCode::TOO_MANY_REQUESTS => ErrorCode::QueueFull,
            StatusCode::SERVICE_UNAVAILABLE => ErrorCode::ServiceUnavailable,
            StatusCode::NOT_FOUND => ErrorCode::NotFound,
            StatusCode::METHOD_NOT_ALLOWED => ErrorCode::MethodNotAllowed,
            StatusCode::PAYLOAD_TOO_LARGE => ErrorCode::PayloadTooLarge,
            StatusCode::GATEWAY_TIMEOUT => ErrorCode::GatewayTimeout,
            _ => ErrorCode::ServerError,
        };
        Self {
            status,
            kind,
            code,
            param,
            message,
            retry_after_s: (status == StatusCode::TOO_MANY_REQUESTS).then_some(1),
        }
    }
    #[cfg(test)]
    pub(crate) fn bad_request_param(
        param: impl Into<String>,
        code: ErrorCode,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code,
            param: Some(param.into()),
            message: message.into(),
            retry_after_s: None,
        }
    }
    pub(crate) fn queue_full(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::TOO_MANY_REQUESTS, message)
    }
    pub(crate) fn service_unavailable(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::SERVICE_UNAVAILABLE, message)
    }
    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
    pub(crate) fn to_json_value(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": self.code.as_str(),
            }
        })
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status, Json(self.to_json_value())).into_response();
        if let Some(seconds) = self.retry_after_s
            && let Ok(value) = HeaderValue::from_str(&seconds.to_string())
        {
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, value);
        }
        response
    }
}

fn extract_param(message: &str) -> Option<&str> {
    let candidate = message.split("target type: ").nth(1).unwrap_or(message);
    candidate
        .split_once(": ")
        .map(|(p, _)| p)
        .filter(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "_.[]".contains(c))
        })
        .or_else(|| {
            ["unknown field `", "missing field `"]
                .iter()
                .find_map(|prefix| candidate.split_once(prefix)?.1.split_once('`').map(|p| p.0))
        })
}

pub(crate) async fn not_found() -> Response {
    ApiError::from_status(StatusCode::NOT_FOUND, "Unknown API endpoint").into_response()
}
pub(crate) async fn method_not_allowed() -> Response {
    ApiError::from_status(StatusCode::METHOD_NOT_ALLOWED, "Unsupported HTTP method").into_response()
}

pub(crate) fn api_key() -> Option<Arc<str>> {
    std::env::var("ORINFER_API_KEY")
        .ok()
        .filter(|key| !key.is_empty())
        .map(Into::into)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        diff |= usize::from(lhs ^ rhs);
    }
    diff == 0
}

pub(crate) fn bearer_authorized(key: Option<&str>, headers: &HeaderMap) -> bool {
    key.is_none_or(|expected| {
        headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            .is_some_and(|provided| constant_time_eq(provided.as_bytes(), expected.as_bytes()))
    })
}

#[derive(Clone, Debug)]
pub(crate) struct RequestId(pub Arc<str>);

fn valid_request_id(value: &str) -> bool {
    (1..=128).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_graphic() && !matches!(b, b'"' | b'\\'))
}

pub(crate) async fn request_id_middleware(
    axum::extract::State(ids): axum::extract::State<Arc<AtomicU64>>,
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let id: Arc<str> = request
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .filter(|v| valid_request_id(v))
        .map(Arc::from)
        .unwrap_or_else(|| {
            let serial = ids.fetch_add(1, Ordering::Relaxed);
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            Arc::from(format!("req-{now:x}-{:x}-{serial:x}", std::process::id()))
        });
    request.extensions_mut().insert(RequestId(Arc::clone(&id)));
    let mut response = next.run(request).await;
    if !response.headers().contains_key("x-request-id")
        && let Ok(header) = HeaderValue::from_str(&id)
    {
        response.headers_mut().insert("x-request-id", header);
    }
    response
}

/// Acquire a nonblocking exclusive advisory lock on `path`, creating parent dirs if needed.
pub(crate) fn locked_file(path: &Path) -> Result<File, String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    // SAFETY: The live descriptor stays owned by the caller until resource teardown completes.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(format!("Resource lock is busy: {}", path.display()));
    }
    Ok(file)
}

#[derive(Default)]
pub(crate) struct HttpCounters {
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    pub queue_timeouts: AtomicU64,
    pub output_timeouts: AtomicU64,
    pub rejected_bad_request: AtomicU64,
    pub rejected_unauthorized: AtomicU64,
    pub rejected_queue_full: AtomicU64,
    pub rejected_unavailable: AtomicU64,
}
impl HttpCounters {
    pub(crate) fn observe_status(&self, status: StatusCode) {
        match status {
            StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => {
                self.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::UNAUTHORIZED => {
                self.rejected_unauthorized.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::TOO_MANY_REQUESTS => {
                self.rejected_queue_full.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::SERVICE_UNAVAILABLE | StatusCode::BAD_GATEWAY => {
                self.rejected_unavailable.fetch_add(1, Ordering::Relaxed);
            }
            StatusCode::INTERNAL_SERVER_ERROR => {
                self.failed.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }
    pub(crate) fn render(&self, out: &mut String, label: &str) {
        let _ = writeln!(out, "# TYPE orinfer_requests_outcome_total counter");
        for (outcome, counter) in [
            ("completed", &self.completed),
            ("cancelled", &self.cancelled),
            ("failed", &self.failed),
            ("queue_timeout", &self.queue_timeouts),
            ("output_timeout", &self.output_timeouts),
            ("bad_request", &self.rejected_bad_request),
            ("unauthorized", &self.rejected_unauthorized),
            ("queue_full", &self.rejected_queue_full),
            ("unavailable", &self.rejected_unavailable),
        ] {
            let _ = writeln!(
                out,
                "orinfer_requests_outcome_total{{{label},outcome=\"{outcome}\"}} {}",
                counter.load(Ordering::Relaxed)
            );
        }
    }
}

pub(crate) fn escape_prometheus_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_bearer_auth_checks_exact_prefix_and_length() {
        let mut headers = HeaderMap::new();
        assert!(bearer_authorized(None, &headers));
        assert!(!bearer_authorized(Some("secret"), &headers));
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer secre".parse().unwrap(),
        );
        assert!(!bearer_authorized(Some("secret"), &headers));
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer secret2".parse().unwrap(),
        );
        assert!(!bearer_authorized(Some("secret"), &headers));
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Basic secret".parse().unwrap(),
        );
        assert!(!bearer_authorized(Some("secret"), &headers));
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer secret".parse().unwrap(),
        );
        assert!(bearer_authorized(Some("secret"), &headers));
    }

    #[test]
    fn api_error_preserves_codes_params_and_retry_after() {
        let err = ApiError::bad_request_param(
            "max_completion_tokens",
            ErrorCode::ContextLengthExceeded,
            "exceeds context",
        );
        let value = err.to_json_value();
        assert_eq!(value["error"]["code"], "context_length_exceeded");
        assert_eq!(value["error"]["param"], "max_completion_tokens");
        let resp = ApiError::queue_full("full").into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers()["retry-after"], "1");
    }

    #[test]
    fn valid_request_id_rejects_control_and_quote_chars() {
        assert!(valid_request_id("req-abc_123.45"));
        assert!(!valid_request_id(""));
        assert!(!valid_request_id("bad id"));
        assert!(!valid_request_id("bad\"id"));
        assert!(!valid_request_id(&"x".repeat(129)));
    }
}
