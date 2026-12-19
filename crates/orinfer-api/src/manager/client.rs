//! Local management uses a private Unix socket; inference keeps Chat/SSE semantics.
use super::{Result, runtime_dir};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{
    io::{BufRead, Write},
    path::Path,
    time::Instant,
};

fn http_client() -> Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .map_err(|e| e.to_string())
}

pub struct ChatTurn {
    pub message: Value,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub finish_reason: Option<String>,
}

pub fn fetch_ui_state(data: &Path, url: Option<&str>) -> Result<Value> {
    let (client, target) = if let Some(base) = url {
        let base = base.trim_end_matches('/');
        (http_client()?, format!("{base}/ui/api/state"))
    } else {
        (client(data)?, "http://localhost/ui/api/state".to_owned())
    };
    let mut req = client.get(&target);
    if let Ok(key) = std::env::var("ORINFER_API_KEY") {
        req = req.bearer_auth(key);
    }
    let response = req.send().map_err(|e| format!("Telemetry request: {e}"))?;
    let status = response.status();
    let value: Value = response.json().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(value["error"]["message"]
            .as_str()
            .unwrap_or("Failed to fetch service state")
            .to_owned());
    }
    Ok(value)
}

pub fn encode_image_data_url(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() == 0 || meta.len() > 24 * 1024 * 1024 {
        return Err("Image file must be 1..24 MiB".into());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        return Err("Unsupported image format (expected PNG, JPEG, or WebP)".into());
    };
    Ok(format!("data:{mime};base64,{}", STANDARD.encode(&bytes)))
}

pub fn chat_turn(
    data: &Path,
    url: Option<&str>,
    mut body: Value,
    show_thinking: bool,
    color: bool,
) -> Result<ChatTurn> {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (client, target) = if let Some(base) = url {
        let base = base.trim_end_matches('/');
        (http_client()?, format!("{base}/v1/chat/completions"))
    } else {
        (
            client(data)?,
            "http://localhost/v1/chat/completions".to_owned(),
        )
    };
    let mut request = client.post(&target).json(&body);
    if let Ok(key) = std::env::var("ORINFER_API_KEY") {
        request = request.bearer_auth(key);
    }
    let started = Instant::now();
    let response = request.send().map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(response.text().map_err(|e| e.to_string())?);
    }
    read_chat_turn(
        std::io::BufReader::new(response),
        &mut std::io::stdout().lock(),
        started,
        show_thinking,
        color,
    )
}

fn read_chat_turn(
    reader: impl BufRead,
    output: &mut impl Write,
    started: Instant,
    show_thinking: bool,
    color: bool,
) -> Result<ChatTurn> {
    let mut data = String::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason: Option<String> = None;
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut first_at: Option<Instant> = None;
    let mut in_thinking = false;

    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(value) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
        } else if line.is_empty() && !data.is_empty() {
            if data == "[DONE]" {
                if finish_reason.is_none() {
                    return Err("Stream ended without a finish reason".into());
                }
                if in_thinking && color {
                    output.write_all(b"\x1b[0m").map_err(|e| e.to_string())?;
                }
                output.write_all(b"\n").map_err(|e| e.to_string())?;
                output.flush().map_err(|e| e.to_string())?;
                let total_ms = started.elapsed().as_secs_f64() * 1000.0;
                let ttft_ms = first_at
                    .map(|t| t.saturating_duration_since(started).as_secs_f64() * 1000.0)
                    .unwrap_or(total_ms);
                return Ok(ChatTurn {
                    message: json!({
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": reasoning,
                    }),
                    ttft_ms,
                    total_ms,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    finish_reason,
                });
            }
            let value: Value = serde_json::from_str(&data).map_err(|e| e.to_string())?;
            data.clear();
            if let Some(error) = value.get("error") {
                return Err(error.to_string());
            }
            if let Some(usage) = value.get("usage").filter(|u| u.is_object()) {
                prompt_tokens = usage["prompt_tokens"].as_u64().unwrap_or(prompt_tokens);
                cached_tokens = usage["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(cached_tokens);
                completion_tokens = usage["completion_tokens"]
                    .as_u64()
                    .unwrap_or(completion_tokens);
            }
            for choice in value["choices"].as_array().into_iter().flatten() {
                if let Some(fr) = choice["finish_reason"].as_str() {
                    finish_reason = Some(fr.to_owned());
                }
                if let Some(text) = choice["delta"]["reasoning_content"].as_str()
                    && !text.is_empty()
                {
                    if first_at.is_none() {
                        first_at = Some(Instant::now());
                    }
                    reasoning.push_str(text);
                    if show_thinking {
                        if !in_thinking {
                            in_thinking = true;
                            if color {
                                output
                                    .write_all(b"\x1b[2;33mthinking > \x1b[0m\x1b[2;3m")
                                    .map_err(|e| e.to_string())?;
                            } else {
                                output
                                    .write_all(b"[thinking] ")
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                        output
                            .write_all(text.as_bytes())
                            .map_err(|e| e.to_string())?;
                        output.flush().map_err(|e| e.to_string())?;
                    }
                }
                if let Some(text) = choice["delta"]["content"].as_str()
                    && !text.is_empty()
                {
                    if first_at.is_none() {
                        first_at = Some(Instant::now());
                    }
                    if in_thinking {
                        in_thinking = false;
                        if color {
                            output
                                .write_all(b"\x1b[0m\n\n")
                                .map_err(|e| e.to_string())?;
                        } else {
                            output.write_all(b"\n\n").map_err(|e| e.to_string())?;
                        }
                    }
                    content.push_str(text);
                    output
                        .write_all(text.as_bytes())
                        .map_err(|e| e.to_string())?;
                    output.flush().map_err(|e| e.to_string())?;
                }
            }
        }
    }
    Err("Incomplete Chat response".into())
}

fn client(data: &Path) -> Result<reqwest::blocking::Client> {
    let data = data
        .canonicalize()
        .map_err(|_| "Model service is not running; start orinfer serve first".to_string())?;
    reqwest::blocking::Client::builder()
        .no_proxy()
        .unix_socket(runtime_dir(&data).join("control.sock"))
        .timeout(None)
        .build()
        .map_err(|e| e.to_string())
}
pub fn request(data: &Path, method: &str, route: &str, body: Option<&Value>) -> Result<Value> {
    let client = client(data)?;
    let method = method
        .parse::<reqwest::Method>()
        .map_err(|e| e.to_string())?;
    let mut request = client.request(method, format!("http://localhost{route}"));
    if let Some(body) = body {
        request = request.json(body);
    }
    let response = request.send().map_err(|e| format!("Model service: {e}"))?;
    let status = response.status();
    let value: Value = response.json().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(value["error"]["message"]
            .as_str()
            .unwrap_or("Management request failed")
            .to_owned());
    }
    Ok(value)
}
pub fn show(data: &Path, name: &str) -> Result<Value> {
    let response = client(data)?
        .get("http://localhost/show")
        .query(&[("name", name)])
        .send()
        .map_err(|e| e.to_string())?;
    let status = response.status();
    let value: Value = response.json().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(value["error"]["message"]
            .as_str()
            .unwrap_or("Unknown model")
            .to_owned());
    }
    Ok(value)
}
pub fn chat(data: &Path, mut body: Value) -> Result<Value> {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage":true});
    let mut request = client(data)?
        .post("http://localhost/v1/chat/completions")
        .json(&body);
    if let Ok(key) = std::env::var("ORINFER_API_KEY") {
        request = request.bearer_auth(key);
    }
    let response = request.send().map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(response.text().map_err(|e| e.to_string())?);
    }
    read_chat(
        std::io::BufReader::new(response),
        &mut std::io::stdout().lock(),
    )
}
fn read_chat(reader: impl BufRead, output: &mut impl Write) -> Result<Value> {
    let mut data = String::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish = false;
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(value) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
        } else if line.is_empty() && !data.is_empty() {
            if data == "[DONE]" {
                if !finish {
                    return Err("Stream ended without a finish reason".into());
                }
                output.write_all(b"\n").map_err(|e| e.to_string())?;
                return Ok(
                    json!({"role":"assistant","content":content,"reasoning_content":reasoning}),
                );
            }
            let value: Value = serde_json::from_str(&data).map_err(|e| e.to_string())?;
            data.clear();
            if let Some(error) = value.get("error") {
                return Err(error.to_string());
            }
            for choice in value["choices"].as_array().into_iter().flatten() {
                if choice["finish_reason"].as_str().is_some() {
                    finish = true;
                }
                if let Some(text) = choice["delta"]["reasoning_content"].as_str() {
                    reasoning.push_str(text);
                }
                if let Some(text) = choice["delta"]["content"].as_str() {
                    content.push_str(text);
                    output
                        .write_all(text.as_bytes())
                        .map_err(|e| e.to_string())?;
                    output.flush().map_err(|e| e.to_string())?;
                }
            }
        }
    }
    Err("Incomplete Chat response".into())
}

/// Submit a local audio file through the same lazy ASR worker as HTTP clients.
pub fn transcribe(
    data: &Path,
    name: &str,
    path: &Path,
    language: Option<&str>,
    prompt: Option<&str>,
) -> Result<Value> {
    let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if metadata.len() == 0 || metadata.len() > 24 * 1024 * 1024 {
        return Err("Audio file must contain 1..24 MiB".into());
    }
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Invalid audio filename")?
        .to_owned();
    let part =
        reqwest::blocking::multipart::Part::bytes(std::fs::read(path).map_err(|e| e.to_string())?)
            .file_name(filename);
    let mut form = reqwest::blocking::multipart::Form::new()
        .text("model", name.to_owned())
        .part("file", part);
    if let Some(language) = language {
        form = form.text("language", language.to_owned());
    }
    if let Some(prompt) = prompt {
        form = form.text("prompt", prompt.to_owned());
    }
    let mut request = client(data)?
        .post("http://localhost/v1/audio/transcriptions")
        .multipart(form);
    if let Ok(key) = std::env::var("ORINFER_API_KEY") {
        request = request.bearer_auth(key);
    }
    let response = request.send().map_err(|e| e.to_string())?;
    let status = response.status();
    let value: Value = response.json().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(value["error"]["message"]
            .as_str()
            .unwrap_or("Transcription failed")
            .to_owned());
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sse_requires_finish_and_preserves_unicode() {
        let good = "data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let mut output = Vec::new();
        assert_eq!(
            read_chat(good.as_bytes(), &mut output).unwrap()["content"],
            "你好"
        );
        assert_eq!(String::from_utf8(output).unwrap(), "你好\n");
        assert!(read_chat("data: [DONE]\n\n".as_bytes(), &mut Vec::new()).is_err());
        assert!(read_chat("data: {}\n\n".as_bytes(), &mut Vec::new()).is_err());
    }
}
