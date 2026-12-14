//! Bounded audio decoding and input preparation for native ASR models.
use base64::{Engine, engine::general_purpose::STANDARD};
use orinfer_engine::audio::{AudioInput, AudioSpec};
use rayon::prelude::*;
use rubato::{
    Fft, FixedSync, Resampler, WindowFunction, audioadapter_buffers::direct::InterleavedSlice,
};
use serde_json::{Value, json};
use std::io::Cursor;
use symphonia::core::{
    codecs::audio::AudioDecoderOptions,
    formats::{FormatOptions, TrackType, probe::Hint},
    io::MediaSourceStream,
    meta::MetadataOptions,
};
type Result<T> = std::result::Result<T, String>;
const MAX_BYTES: usize = 24 * 1024 * 1024;

pub(super) fn decode(
    bytes: Vec<u8>,
    format_hint: &str,
    context: &super::preparation::Context,
) -> Result<Vec<f32>> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES {
        return Err("Audio file must contain 1..24 MiB".into());
    }
    let bytes_len = bytes.len();
    context.checkpoint(bytes_len)?;
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut hint = Hint::new();
    hint.with_extension(format_hint);
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("Audio container: {e}"))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or("No audio track")?;
    let track_id = track.id;
    let parameters = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or("Missing audio codec parameters")?;
    let prealloc = track
        .num_frames
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| n.min(bytes_len.saturating_mul(8)).min(4 * 1024 * 1024))
        .filter(|&n| context.checkpoint(n.saturating_mul(4)).is_ok())
        .unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(parameters, &AudioDecoderOptions::default())
        .map_err(|e| format!("Audio decoder: {e}"))?;
    let mut samples = Vec::with_capacity(prealloc);
    let mut rate = None;
    let mut temporary = Vec::<f32>::new();
    while let Some(packet) = format
        .next_packet()
        .map_err(|e| format!("Audio packet: {e}"))?
    {
        context.checkpoint(samples.len() * 4)?;
        if packet.track_id != track_id {
            continue;
        }
        let audio = decoder
            .decode(&packet)
            .map_err(|e| format!("Audio decode: {e}"))?;
        let spec = audio.spec();
        let current = spec.rate();
        let channels = spec.channels().count();
        if !(8000..=192000).contains(&current)
            || channels == 0
            || channels > 8
            || rate.is_some_and(|r| r != current)
        {
            return Err("Unsupported or changing audio sample rate/channel layout".into());
        }
        rate = Some(current);
        temporary.resize(audio.samples_interleaved(), 0.0);
        audio.copy_to_slice_interleaved(&mut temporary);
        if samples.len() + temporary.len() / channels > current as usize * 1200 {
            return Err("ASR supports recordings up to 1200 seconds".into());
        }
        if channels == 1 {
            samples.extend_from_slice(&temporary);
        } else {
            samples.extend(
                temporary
                    .chunks_exact(channels)
                    .map(|frame| frame.iter().sum::<f32>() / channels as f32),
            );
        }
    }
    let rate = rate.ok_or("Audio has no decoded samples")?;
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return Err("Audio contains invalid PCM samples".into());
    }
    if rate != 16000 {
        samples = resample_to_16k(&samples, rate as usize)?;
    }
    Ok(samples)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn resample_single(samples: &[f32], rate: usize) -> Result<Vec<f32>> {
    // Files have one fixed sample-rate ratio. Rubato's FFT resampler
    // preserves anti-aliasing and trims its delay in process_all.
    let mut resampler = Fft::<f32>::new_custom(
        rate,
        16000,
        1024,
        1,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    )
    .map_err(|e| format!("Audio resampler: {e}"))?;
    let buffer = InterleavedSlice::new(samples, 1, samples.len()).map_err(|e| e.to_string())?;
    Ok(resampler
        .process_all(&buffer, samples.len(), None)
        .map_err(|e| format!("Audio resampling: {e}"))?
        .take_data())
}

/// Resample mono PCM to 16 kHz. Recordings >= 4s at rational rates with bounded
/// period use overlap-save Rayon parallelism across CPU cores, matching
/// single-threaded `rubato::Fft::process_all` length and precision.
fn resample_to_16k(samples: &[f32], rate: usize) -> Result<Vec<f32>> {
    let g = gcd_usize(rate, 16000);
    let step_in = rate / g;
    let step_out = 16000 / g;
    if samples.len() < rate * 4 || step_in > 4096 {
        return resample_single(samples, rate);
    }

    // Overlap >= 0.1s and >= 2048 input samples (~4x the BlackmanHarris2 FFT sinc
    // kernel support), aligned to an exact integer input/output sample period.
    let pad_in = 2048usize.max(rate / 10).div_ceil(step_in) * step_in;
    let workers = rayon::current_num_threads().clamp(2, 12);
    let num_chunks = (samples.len() / (rate * 2)).clamp(2, workers);
    let base_chunk = (samples.len() / num_chunks).div_ceil(step_in) * step_in;
    if base_chunk == 0 || base_chunk >= samples.len() {
        return resample_single(samples, rate);
    }

    let mut ranges = Vec::with_capacity(num_chunks);
    let mut start = 0usize;
    while start < samples.len() {
        let end = (start + base_chunk).min(samples.len());
        // Avoid leaving a tiny final tail shorter than the overlap pad.
        if samples.len() - end < pad_in {
            ranges.push((start, samples.len()));
            break;
        }
        ranges.push((start, end));
        start = end;
    }
    if ranges.len() < 2 {
        return resample_single(samples, rate);
    }

    let parts: Result<Vec<Vec<f32>>> = ranges
        .par_iter()
        .map(|&(start_in, end_in)| {
            let left_pad_in = start_in.min(pad_in);
            let left_pad_out = (left_pad_in / step_in) * step_out;
            let slice_start = start_in - left_pad_in;
            let slice_end = (end_in + pad_in).min(samples.len());
            let out = resample_single(&samples[slice_start..slice_end], rate)?;
            if end_in < samples.len() {
                let own_out = ((end_in - start_in) / step_in) * step_out;
                if left_pad_out + own_out > out.len() {
                    return Err("Audio resampler chunk truncated".into());
                }
                Ok(out[left_pad_out..left_pad_out + own_out].to_vec())
            } else {
                if left_pad_out > out.len() {
                    return Err("Audio resampler tail truncated".into());
                }
                Ok(out[left_pad_out..].to_vec())
            }
        })
        .collect();
    let parts = parts?;
    let total_len: usize = parts.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total_len);
    for part in parts {
        merged.extend_from_slice(&part);
    }
    Ok(merged)
}

pub(super) fn messages(
    mut messages: Vec<Value>,
    spec: Option<&AudioSpec>,
    preparation: &mut super::preparation::Context,
) -> Result<(Vec<Value>, Vec<AudioInput>)> {
    let mut inputs = vec![];
    for message in &mut messages {
        let user = message["role"] == "user";
        if let Some(parts) = message["content"].as_array_mut() {
            for part in parts {
                if matches!(part["type"].as_str(), Some("input_audio" | "audio")) {
                    if !user {
                        return Err("Audio parts require user messages".into());
                    }
                    spec.ok_or(
                        "This model accepts text and images; select an ASR model for audio",
                    )?;
                    if !inputs.is_empty() {
                        return Err("ASR accepts one recording per request".into());
                    }
                    let audio = &part["input_audio"];
                    let format = audio["format"]
                        .as_str()
                        .ok_or("input_audio.format is required")?;
                    let raw = if let Some(index) = audio.get("raw_index").and_then(Value::as_u64) {
                        preparation
                            .raw_audios
                            .get_mut(index as usize)
                            .and_then(Option::take)
                            .ok_or("Missing attached audio bytes")?
                    } else {
                        let data = audio["data"]
                            .as_str()
                            .ok_or("input_audio.data requires base64 file bytes")?;
                        if data.len() > MAX_BYTES.div_ceil(3) * 4 {
                            return Err("Audio exceeds the file size limit".into());
                        }
                        STANDARD
                            .decode(data)
                            .map_err(|e| format!("Audio base64: {e}"))?
                    };
                    let pcm = decode(raw, format, preparation)?;
                    // Frame groups and final mel coexist during bounded reassembly.
                    preparation.checkpoint(pcm.len() * 4 + 128 * (pcm.len() / 160 + 100) * 8)?;
                    let input =
                        orinfer_engine::audio::log_mel(&pcm, &|| preparation.checkpoint(0))?;
                    input.features()?;
                    preparation.retain(input.mel.len() * 4)?;
                    inputs.push(input);
                    *part = json!({"type":"audio"});
                }
            }
        }
    }
    Ok((messages, inputs))
}

pub(crate) fn language(value: &str) -> Result<&'static str> {
    const LANGUAGES: &[(&str, &str)] = &[
        ("zh", "Chinese"),
        ("en", "English"),
        ("yue", "Cantonese"),
        ("ar", "Arabic"),
        ("de", "German"),
        ("fr", "French"),
        ("es", "Spanish"),
        ("pt", "Portuguese"),
        ("id", "Indonesian"),
        ("it", "Italian"),
        ("ko", "Korean"),
        ("ru", "Russian"),
        ("th", "Thai"),
        ("vi", "Vietnamese"),
        ("ja", "Japanese"),
        ("tr", "Turkish"),
        ("hi", "Hindi"),
        ("ms", "Malay"),
        ("nl", "Dutch"),
        ("sv", "Swedish"),
        ("da", "Danish"),
        ("fi", "Finnish"),
        ("pl", "Polish"),
        ("cs", "Czech"),
        ("fil", "Filipino"),
        ("fa", "Persian"),
        ("el", "Greek"),
        ("hu", "Hungarian"),
        ("mk", "Macedonian"),
        ("ro", "Romanian"),
    ];
    LANGUAGES
        .iter()
        .find(|(code, name)| value.eq_ignore_ascii_case(code) || value.eq_ignore_ascii_case(name))
        .map(|(_, name)| *name)
        .ok_or_else(|| "Unsupported ASR language".into())
}

async fn parse_transcription_form(
    mut form: multer::Multipart<'_>,
) -> Result<(std::collections::BTreeMap<String, String>, Vec<u8>, String)> {
    let mut fields = std::collections::BTreeMap::new();
    let mut file = None;
    while let Some(field) = form.next_field().await.map_err(|e| e.to_string())? {
        let name = field
            .name()
            .ok_or("Unnamed transcription field")?
            .to_owned();
        if name == "file" {
            if file.is_some() {
                return Err("Provide one audio file".into());
            }
            let format = field
                .file_name()
                .and_then(|s| s.rsplit('.').next())
                .unwrap_or("wav")
                .to_owned();
            let bytes = field.bytes().await.map_err(|e| e.to_string())?;
            if bytes.is_empty() || bytes.len() > MAX_BYTES {
                return Err("Audio file exceeds the 24 MiB limit".into());
            }
            file = Some((bytes.to_vec(), format));
        } else {
            if ![
                "model",
                "language",
                "prompt",
                "response_format",
                "temperature",
                "stream",
            ]
            .contains(&name.as_str())
                || fields.contains_key(&name)
            {
                return Err(format!(
                    "Unsupported or repeated transcription field {name}"
                ));
            }
            let value = field.text().await.map_err(|e| e.to_string())?;
            if value.len() > 65536 {
                return Err("Transcription field too large".into());
            }
            fields.insert(name, value);
        }
    }
    let (bytes, format) = file.ok_or("file is required")?;
    Ok((fields, bytes, format))
}

fn build_transcription_request(
    mut fields: std::collections::BTreeMap<String, String>,
    audio_part: Value,
) -> Result<(Value, bool)> {
    let model = fields
        .remove("model")
        .filter(|s| !s.is_empty())
        .ok_or("model is required")?;
    let text = match fields
        .remove("response_format")
        .as_deref()
        .unwrap_or("json")
    {
        "json" => false,
        "text" => true,
        _ => return Err("Supported transcription response formats: json, text".into()),
    };
    if fields.remove("stream").is_some_and(|s| s != "false") {
        return Err(
            "Use streaming Chat Completions with input_audio for incremental transcription output"
                .into(),
        );
    }
    let mut request = json!({"model":model,"messages":[{"role":"system","content":fields.remove("prompt").unwrap_or_default()},{"role":"user","content":[{"type":"input_audio","input_audio":audio_part}]}],"enable_thinking":false,"stream":false,"max_completion_tokens":8192});
    if let Some(value) = fields.remove("language") {
        request["asr_language"] = json!(language(&value)?);
    }
    if let Some(value) = fields.remove("temperature") {
        let temperature = value.parse::<f64>().map_err(|e| e.to_string())?;
        if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
            return Err("temperature must be between 0 and 2".into());
        }
        request["temperature"] = json!(temperature);
    }
    Ok((request, text))
}

#[cfg(test)]
pub(crate) async fn transcription_request(form: multer::Multipart<'_>) -> Result<(Value, bool)> {
    let (fields, bytes, format) = parse_transcription_form(form).await?;
    build_transcription_request(
        fields,
        json!({"data": STANDARD.encode(bytes), "format": format}),
    )
}

async fn transcription_request_raw(form: multer::Multipart<'_>) -> Result<(Value, Vec<u8>, bool)> {
    let (fields, bytes, format) = parse_transcription_form(form).await?;
    let (request, plain) =
        build_transcription_request(fields, json!({"raw_index": 0, "format": format}))?;
    Ok((request, bytes, plain))
}

pub(crate) async fn transcription_response(
    response: axum::response::Response,
    plain: bool,
) -> axum::response::Response {
    use axum::{Json, http::StatusCode, response::IntoResponse};
    if !response.status().is_success() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let result = async {
        let bytes = axum::body::to_bytes(body, 16 << 20)
            .await
            .map_err(|e| e.to_string())?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if value["choices"][0]["finish_reason"] != "stop" {
            return Err("Transcription exhausted its output budget".to_owned());
        }
        let raw = value["choices"][0]["message"]["content"]
            .as_str()
            .ok_or("Missing transcription text")?;
        let text = raw
            .split_once("<asr_text>")
            .map_or(raw, |(_, text)| text)
            .trim()
            .to_owned();
        Ok(text)
    }
    .await;
    match result {
        Ok(text) => {
            let mut output = if plain {
                ([("content-type", "text/plain; charset=utf-8")], text).into_response()
            } else {
                Json(json!({"text":text})).into_response()
            };
            if let Some(value) = parts.headers.get("x-request-id") {
                output.headers_mut().insert("x-request-id", value.clone());
            }
            output
        }
        Err(e) => super::error(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

pub(crate) fn multipart(
    headers: &axum::http::HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<multer::Multipart<'static>> {
    let boundary = multer::parse_boundary(
        headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .ok_or("Multipart content-type is required")?,
    )
    .map_err(|e| e.to_string())?;
    let stream = futures_util::stream::once(std::future::ready(Ok::<_, std::io::Error>(bytes)));
    Ok(multer::Multipart::new(stream, boundary))
}
pub(super) async fn transcriptions(
    axum::extract::State(state): axum::extract::State<super::Service>,
    axum::Extension(admission): axum::Extension<super::preparation::Ingress>,
    request_id: Option<axum::Extension<crate::http::RequestId>>,
    headers: axum::http::HeaderMap,
    body: axum::body::Body,
) -> axum::response::Response {
    let limit = state.limits.request_body_mib << 20;
    let bytes = match axum::body::to_bytes(body, limit).await {
        Ok(v) => v,
        Err(e) => {
            return super::counted_error(
                &state,
                axum::http::StatusCode::PAYLOAD_TOO_LARGE,
                e.to_string(),
            );
        }
    };
    let form = match multipart(&headers, bytes) {
        Ok(v) => v,
        Err(e) => return super::counted_error(&state, axum::http::StatusCode::BAD_REQUEST, e),
    };
    let (raw_request, raw_audio, plain) = match transcription_request_raw(form).await {
        Ok(v) => v,
        Err(e) => return super::counted_error(&state, axum::http::StatusCode::BAD_REQUEST, e),
    };
    let request = match super::defaults::decode(raw_request, &state.default_request_params) {
        Ok(v) => v,
        Err(e) => return super::counted_error(&state, axum::http::StatusCode::BAD_REQUEST, e),
    };
    let response = super::prepare_chat_request(
        state,
        admission,
        request_id.map(|r| r.0),
        request,
        vec![Some(raw_audio)],
        false,
    )
    .await;
    transcription_response(response, plain).await
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wav(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let size = (samples.len() * 2) as u32;
        let mut data = b"RIFF".to_vec();
        data.extend((36 + size).to_le_bytes());
        data.extend(b"WAVEfmt ");
        data.extend(16_u32.to_le_bytes());
        data.extend(1_u16.to_le_bytes());
        data.extend(channels.to_le_bytes());
        data.extend(rate.to_le_bytes());
        data.extend((rate * u32::from(channels) * 2).to_le_bytes());
        data.extend((channels * 2).to_le_bytes());
        data.extend(16_u16.to_le_bytes());
        data.extend(b"data");
        data.extend(size.to_le_bytes());
        for sample in samples {
            data.extend(sample.to_le_bytes());
        }
        data
    }

    #[test]
    fn decoder_downmixes_and_resamples_with_preserved_duration() {
        let mut pcm = vec![];
        for _ in 0..4410 {
            pcm.extend([8192_i16, 0]);
        }
        let decoded = decode(
            wav(44100, 2, &pcm),
            "wav",
            &super::super::preparation::Context::unbounded(),
        )
        .unwrap();
        assert_eq!(decoded.len(), 1600);
        assert!(
            decoded[100..1500]
                .iter()
                .all(|v| (*v - 0.125).abs() < 0.001)
        );
        assert!(
            decode(
                vec![0; 12],
                "wav",
                &super::super::preparation::Context::unbounded()
            )
            .is_err()
        );
    }
    #[test]
    fn resampling_preserves_time_alignment_and_rejects_aliases() {
        let decode_pcm = |rate, samples: &[i16]| {
            decode(
                wav(rate, 1, samples),
                "wav",
                &super::super::preparation::Context::unbounded(),
            )
            .unwrap()
        };
        for rate in [8000_u32, 22050, 44100, 48000, 96000, 192000] {
            let mut impulse = vec![0_i16; rate as usize / 10];
            impulse[rate as usize / 20] = 16000;
            let output = decode_pcm(rate, &impulse);
            assert_eq!(output.len(), 1600);
            let peak = output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0;
            assert!(peak.abs_diff(800) <= 1, "rate={rate} peak={peak}");
            for frequency in [1000., 12000.] {
                if frequency >= rate as f64 / 2. {
                    continue;
                }
                let input: Vec<_> = (0..rate / 2)
                    .map(|i| {
                        (8000. * (std::f64::consts::TAU * frequency * i as f64 / rate as f64).sin())
                            as i16
                    })
                    .collect();
                let output = decode_pcm(rate, &input);
                assert_eq!(output.len(), 8000);
                let energy = output[512..7488]
                    .iter()
                    .map(|v| f64::from(*v).powi(2))
                    .sum::<f64>()
                    / 6976.;
                if frequency == 1000. {
                    let expected = (8000. / 32768_f64).powi(2) / 2.;
                    assert!(
                        (energy / expected - 1.).abs() < 0.01,
                        "rate={rate} passband energy={energy}"
                    );
                } else {
                    assert!(
                        energy.sqrt() < 0.0005,
                        "rate={rate} aliased RMS={}",
                        energy.sqrt()
                    );
                }
            }
        }
    }

    #[test]
    fn language_hints_use_model_names() {
        assert_eq!(language("zh").unwrap(), "Chinese");
        assert_eq!(language("English").unwrap(), "English");
        assert!(language("unsupported").is_err());
    }
    #[tokio::test]
    async fn multipart_accepts_large_audio_and_validates_fields() {
        let mut body = b"--asr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nspeech\r\n--asr\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nzh\r\n--asr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"recording.flac\"\r\nContent-Type: audio/flac\r\n\r\n".to_vec();
        body.resize(body.len() + (3 << 20), 0);
        body.extend(b"\r\n--asr--\r\n");
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            "content-type",
            "multipart/form-data; boundary=asr".parse().unwrap(),
        );
        let (request, plain) = transcription_request(multipart(&headers, body.into()).unwrap())
            .await
            .unwrap();
        assert!(!plain);
        assert_eq!(request["model"], "speech");
        assert_eq!(request["asr_language"], "Chinese");
        assert_eq!(
            request["messages"][1]["content"][0]["input_audio"]["format"],
            "flac"
        );
        let duplicate = b"--asr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\na\r\n--asr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nb\r\n--asr--\r\n";
        assert!(
            transcription_request(
                multipart(&headers, axum::body::Bytes::from_static(duplicate)).unwrap()
            )
            .await
            .unwrap_err()
            .contains("repeated")
        );
    }
    #[tokio::test]
    async fn transcription_output_parses_metadata_and_preserves_errors() {
        use axum::{Json, response::IntoResponse};
        let output=transcription_response(Json(json!({"choices":[{"finish_reason":"stop","message":{"content":"language Chinese<asr_text>你好。"}}]})).into_response(),false).await;
        let raw = axum::body::to_bytes(output.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&raw).unwrap()["text"],
            "你好。"
        );
        let truncated = transcription_response(
            Json(json!({"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}))
                .into_response(),
            false,
        )
        .await;
        assert_eq!(
            truncated.status(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
    }
    #[tokio::test]
    async fn raw_transcription_skips_base64_and_preserves_audio_bytes() {
        let payload = wav(16000, 1, &[1000, -1000, 2000, -2000]);
        let mut body = b"--asr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nspeech\r\n--asr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n".to_vec();
        body.extend_from_slice(&payload);
        body.extend_from_slice(b"\r\n--asr--\r\n");
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            "content-type",
            "multipart/form-data; boundary=asr".parse().unwrap(),
        );
        let (req, raw, plain) =
            transcription_request_raw(multipart(&headers, body.into()).unwrap())
                .await
                .unwrap();
        assert!(!plain);
        assert_eq!(raw, payload);
        let part = &req["messages"][1]["content"][0]["input_audio"];
        assert_eq!(part["raw_index"], 0);
        assert!(part.get("data").is_none());
        assert_eq!(part["format"], "wav");
    }

    #[test]
    fn parallel_resampling_matches_single_threaded_across_rates() {
        for (rate, extra) in [
            (48000usize, 17usize),
            (44100usize, 137usize),
            (8000usize, 3usize),
        ] {
            let len = rate * 6 + extra;
            let pcm: Vec<f32> = (0..len)
                .map(|i| {
                    let t = i as f32 / rate as f32;
                    0.35 * (std::f32::consts::TAU * 440.0 * t).sin()
                        + 0.2 * (std::f32::consts::TAU * 2300.0 * t).cos()
                })
                .collect();
            let reference = resample_single(&pcm, rate).unwrap();
            let parallel = resample_to_16k(&pcm, rate).unwrap();
            assert_eq!(parallel.len(), reference.len(), "rate={rate}");
            let max_err = parallel
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "rate={rate} parallel overlap-save max_err={max_err}"
            );
        }
    }
}
