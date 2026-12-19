//! Embedded zero-dependency Web Studio assets, content negotiation, and
//! normalized read-only runtime telemetry helpers.
use axum::{
    extract::Path as AxumPath,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{fs, path::Path};

const INDEX_HTML: &str = include_str!("ui/index.html");
const STYLES_CSS: &str = include_str!("ui/styles.css");
const APP_JS: &str = include_str!("ui/app.js");
const VIEWS_JS: &str = include_str!("ui/views.js");

pub(crate) fn wants_html(headers: &HeaderMap) -> bool {
    let Some(accept) = headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    accept
        .split(',')
        .any(|part| part.split(';').next().unwrap_or("").trim() == "text/html")
}

fn asset_response(content_type: &'static str, body: &'static str) -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-cache"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        body,
    )
        .into_response()
}

pub(crate) fn studio_page() -> Response {
    asset_response("text/html; charset=utf-8", INDEX_HTML)
}

pub(crate) fn root_or_text(headers: &HeaderMap, fallback_text: &'static str) -> Response {
    if wants_html(headers) {
        studio_page()
    } else {
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            fallback_text,
        )
            .into_response()
    }
}

pub(crate) async fn studio_asset(AxumPath(name): AxumPath<String>) -> Response {
    match name.as_str() {
        "styles.css" => asset_response("text/css; charset=utf-8", STYLES_CSS),
        "app.js" => asset_response("application/javascript; charset=utf-8", APP_JS),
        "views.js" => asset_response("application/javascript; charset=utf-8", VIEWS_JS),
        _ => crate::http::ApiError::from_status(StatusCode::NOT_FOUND, "Unknown UI asset")
            .into_response(),
    }
}

/// Read host/unified memory stats from `/proc/meminfo` (in bytes).
pub(crate) fn system_memory_snapshot() -> Value {
    let Ok(raw) = fs::read_to_string("/proc/meminfo") else {
        return json!({
            "mem_total_bytes": Value::Null,
            "mem_available_bytes": Value::Null,
            "mem_used_bytes": Value::Null,
        });
    };
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        }
        if total_kb.is_some() && avail_kb.is_some() {
            break;
        }
    }
    let total = total_kb.and_then(|kb| kb.checked_mul(1024));
    let avail = avail_kb.and_then(|kb| kb.checked_mul(1024));
    let used = match (total, avail) {
        (Some(t), Some(a)) => Some(t.saturating_sub(a)),
        _ => None,
    };
    json!({
        "mem_total_bytes": total,
        "mem_available_bytes": avail,
        "mem_used_bytes": used,
    })
}

/// CPU-only metadata inspection for a prepared model directory (no GPU load).
pub(crate) fn inspect_model_capabilities(path: &Path, architecture: &str) -> Value {
    let raw = fs::read(path.join("cache/model.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let metadata = raw.as_ref().and_then(|v| v.get("metadata"));

    if let Some(embed) = metadata
        .and_then(|m| m.get("embedding"))
        .filter(|v| !v.is_null())
    {
        let max_dim = embed["dimension"].as_u64().unwrap_or(2048);
        let has_vision = !metadata
            .and_then(|m| m.get("vision"))
            .unwrap_or(&Value::Null)
            .is_null()
            || architecture.to_ascii_lowercase().contains("nemotron")
            || architecture.to_ascii_lowercase().contains("wemm");
        let mut dims: Vec<u64> = [64, 128, 256, 512, 1024, 2048, 4096]
            .into_iter()
            .filter(|d| *d <= max_dim)
            .collect();
        if !dims.contains(&max_dim) {
            dims.push(max_dim);
        }
        let modalities = if has_vision {
            json!(["text", "image"])
        } else {
            json!(["text"])
        };
        return json!({
            "task": "embedding",
            "modalities": modalities,
            "max_dimension": max_dim,
            "dimensions": dims,
            "images": has_vision,
        });
    }
    if metadata
        .and_then(|m| m.get("reranking"))
        .is_some_and(|v| !v.is_null())
    {
        return json!({
            "task": "rerank",
            "modalities": ["text"],
            "images": false,
        });
    }
    if metadata
        .and_then(|m| m.get("decision"))
        .is_some_and(|v| !v.is_null())
    {
        return json!({
            "task": "decision",
            "modalities": ["text", "image"],
            "images": true,
        });
    }
    if metadata
        .and_then(|m| m.get("audio"))
        .is_some_and(|v| !v.is_null())
        || architecture.to_ascii_lowercase().contains("asr")
    {
        return json!({
            "task": "asr",
            "modalities": ["audio", "text"],
            "audio": true,
            "images": false,
        });
    }
    let has_vision = metadata
        .and_then(|m| m.get("vision"))
        .is_some_and(|v| !v.is_null())
        || fs::read(path.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|cfg| cfg.get("vision_config").is_some_and(|v| !v.is_null()));
    json!({
        "task": if has_vision { "vision" } else { "chat" },
        "modalities": if has_vision { json!(["text", "image"]) } else { json!(["text"]) },
        "images": has_vision,
        "audio": false,
        "streaming": true,
    })
}

pub(crate) fn matryoshka_dimensions(max_dimension: usize) -> Vec<usize> {
    let mut dims: Vec<usize> = [64, 128, 256, 512, 1024, 2048, 4096]
        .into_iter()
        .filter(|d| *d <= max_dimension)
        .collect();
    if max_dimension > 0 && !dims.contains(&max_dimension) {
        dims.push(max_dimension);
    }
    dims
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn root_content_negotiation_keeps_plain_text_for_api_clients() {
        let mut headers = HeaderMap::new();
        assert!(!wants_html(&headers));
        headers.insert(header::ACCEPT, HeaderValue::from_static("application/json"));
        assert!(!wants_html(&headers));
        headers.insert(
            header::ACCEPT,
            HeaderValue::from_static(
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            ),
        );
        assert!(wants_html(&headers));
    }

    #[test]
    fn matryoshka_dimensions_respects_upper_bound() {
        assert_eq!(
            matryoshka_dimensions(2048),
            vec![64, 128, 256, 512, 1024, 2048]
        );
        assert_eq!(matryoshka_dimensions(768), vec![64, 128, 256, 512, 768]);
    }
}
