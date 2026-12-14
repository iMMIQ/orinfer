//! Images-only OpenAI content parts. CPU work runs outside the async executor.
pub(super) mod cache;
mod deepseek;
#[cfg(test)]
mod history;
mod nvjpg;
mod resize;
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::StreamExt;
use image::ImageReader;
use orinfer_engine::vision::{ImageInput, ImageLayout, VisionSpec};
use rayon::prelude::*;
pub(crate) use resize::resize_rgb8_catmull_rom;
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    io::{Cursor, Read},
    sync::{Arc, OnceLock},
    time::Duration,
};
type Result<T> = std::result::Result<T, String>;
const MAX_BYTES: usize = 24 * 1024 * 1024;
const MIN_PIXELS: usize = 256 * 256;
const MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const MAX_CONCURRENT_REMOTE_FETCHES: usize = 16;

fn blocking_client() -> Result<&'static reqwest::blocking::Client> {
    static CLIENT: OnceLock<std::result::Result<reqwest::blocking::Client, String>> =
        OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(20))
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn async_client() -> Result<&'static reqwest::Client> {
    static CLIENT: OnceLock<std::result::Result<reqwest::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_secs(20))
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn remote_fetch_semaphore() -> &'static Arc<tokio::sync::Semaphore> {
    static SEM: OnceLock<Arc<tokio::sync::Semaphore>> = OnceLock::new();
    SEM.get_or_init(|| Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_REMOTE_FETCHES)))
}

/// Async bounded HTTP(S) image fetch using the shared pooled reqwest client.
/// Cancelling the awaiting future aborts the network transfer without consuming
/// a CPU preprocessing worker.
pub(crate) async fn fetch_remote_url(url: &str) -> Result<Vec<u8>> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("Image URL: {e}"))?;
    if !["http", "https"].contains(&parsed.scheme()) {
        return Err("Images require HTTP(S) or a base64 data URI".into());
    }
    let _permit = Arc::clone(remote_fetch_semaphore())
        .acquire_owned()
        .await
        .map_err(|_| "Image fetch limiter closed".to_owned())?;
    let mut response = async_client()?
        .get(parsed)
        .send()
        .await
        .map_err(|e| format!("Image fetch: {e}"))?
        .error_for_status()
        .map_err(|e| format!("Image fetch: {e}"))?;
    if response
        .content_length()
        .is_some_and(|n| n > MAX_BYTES as u64)
    {
        return Err("Image exceeds byte limit".into());
    }
    let hint = response
        .content_length()
        .and_then(|n| usize::try_from(n).ok())
        .map_or(0, |n| n.min(MAX_BYTES));
    let mut data = Vec::with_capacity(hint);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Image fetch: {e}"))?
    {
        if data.len().saturating_add(chunk.len()) > MAX_BYTES {
            return Err("Image exceeds byte limit".into());
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

/// Concurrently pre-fetch unique HTTP(S) image URLs from chat messages on Tokio
/// before acquiring a blocking CPU preprocessing worker.
pub(super) async fn prefetch_remote_urls(
    messages: &[Value],
    max_images: Option<usize>,
) -> HashMap<String, Result<Arc<Vec<u8>>>> {
    let mut urls = BTreeSet::new();
    let mut count = 0usize;
    for message in messages {
        if let Some(parts) = message["content"].as_array() {
            for part in parts.iter().filter(|p| p["type"] == "image_url") {
                count += 1;
                if max_images.is_some_and(|limit| count > limit) {
                    return HashMap::new();
                }
                if let Some(url) = part["image_url"]["url"].as_str()
                    && (url.starts_with("http://") || url.starts_with("https://"))
                {
                    urls.insert(url.to_owned());
                }
            }
        }
    }
    if urls.is_empty() {
        return HashMap::new();
    }
    futures_util::stream::iter(urls)
        .map(|url| async move {
            let fetched = fetch_remote_url(&url).await.map(Arc::new);
            (url, fetched)
        })
        .buffer_unordered(8)
        .collect()
        .await
}

fn planned_shape(
    v: &VisionSpec,
    height: usize,
    width: usize,
    detail: &str,
    max_pixels: Option<usize>,
    feature_limit: Option<usize>,
) -> Result<(usize, usize)> {
    if !["auto", "high", "low"].contains(&detail) {
        return Err("image_url.detail must be auto, high or low".into());
    }
    let minimum = v.minimum_pixels();
    let limit = if detail == "low" {
        minimum
    } else {
        max_pixels
            .unwrap_or(usize::MAX)
            .min(v.max_patches * v.patch_size * v.patch_size)
            .min(16_777_216)
    };
    if v.layout == ImageLayout::DeepseekV41 {
        return deepseek::dimensions(v, height, width, limit, feature_limit);
    }
    let factor = v.patch_size * v.merge_size;
    let limit = limit.min(feature_limit.map_or(usize::MAX, |n| n.saturating_mul(factor * factor)));
    if limit < minimum {
        return Err(
            "Too many images for the model's minimum image detail; reduce the image count".into(),
        );
    }
    let result = resize_shape(height, width, factor, limit)?;
    if feature_limit.is_some_and(|n| result.0 / factor * (result.1 / factor) > n) {
        return Err("Image aspect ratio exceeds its automatic image budget at minimum detail; reduce the image count".into());
    }
    Ok(result)
}

/// Per-request limits supplement the execution package and shared host-memory budget.
#[derive(Debug, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImageProcessing {
    pub max_pixels: Option<usize>,
    pub max_tokens: Option<usize>,
    /// Fixed per-image budget, independent of the other images in the history.
    pub max_tokens_per_image: Option<usize>,
    pub max_images: Option<usize>,
    pub auto_resize: bool,
}

fn dimensions(data: &[u8]) -> Result<(usize, usize)> {
    let (width, height) = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_dimensions()
        .map_err(|e| e.to_string())?;
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("Image dimensions overflow")?;
    if pixels > 16_777_216 || width > 32768 || height > 32768 {
        return Err("Image exceeds decoded pixel limit".into());
    }
    Ok((height as usize, width as usize))
}

// Capped water filling preserves small images and assigns their unused budget
// to larger ones. Per-aspect minimums also account for patch-grid rounding.
fn feature_limits(demand: &[(usize, usize)], budget: usize) -> Result<Vec<usize>> {
    let minimum: usize = demand.iter().map(|&(_, min)| min).sum();
    if minimum > budget {
        return Err(format!(
            "Images exceed feature capacity at minimum detail: require {minimum} tokens, limit {budget}"
        ));
    }
    let (mut low, mut high) = (0, demand.iter().map(|&(n, _)| n).max().unwrap_or(0));
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let total: usize = demand.iter().map(|&(n, min)| n.min(mid).max(min)).sum();
        if total <= budget {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let mut limits: Vec<_> = demand.iter().map(|&(n, min)| n.min(low).max(min)).collect();
    let mut remaining = budget - limits.iter().sum::<usize>();
    for (limit, &(n, _)) in limits.iter_mut().zip(demand) {
        if remaining > 0 && *limit < n {
            *limit += 1;
            remaining -= 1;
        }
    }
    Ok(limits)
}

enum ImageBytes {
    Owned(Vec<u8>),
    Shared(Arc<Vec<u8>>),
}
impl ImageBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(v) => v.as_slice(),
        }
    }
    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

#[cfg(test)]
fn load(url: &str, preparation: &super::preparation::Context) -> Result<Vec<u8>> {
    load_bytes(url, preparation).map(|b| b.as_slice().to_vec())
}

fn load_bytes(url: &str, preparation: &super::preparation::Context) -> Result<ImageBytes> {
    preparation.checkpoint(MAX_BYTES)?;
    if let Some(prefetched) = preparation.prefetched_images.get(url) {
        return prefetched.clone().map(ImageBytes::Shared);
    }
    load_source(url, false).map(ImageBytes::Owned)
}

pub(crate) fn load_source(url: &str, allow_local: bool) -> Result<Vec<u8>> {
    if let Some(data) = url.strip_prefix("data:") {
        let (mime, payload) = data.split_once(',').ok_or("Invalid image data URI")?;
        if !["image/png;base64", "image/jpeg;base64", "image/webp;base64"].contains(&mime)
            || payload.len() > MAX_BYTES.div_ceil(3) * 4
        {
            return Err("Unsupported or oversized image data URI".into());
        }
        let bytes = STANDARD
            .decode(payload)
            .map_err(|e| format!("Image base64: {e}"))?;
        if bytes.len() > MAX_BYTES {
            return Err("Image exceeds byte limit".into());
        }
        return Ok(bytes);
    }
    if allow_local && !url.starts_with("http://") && !url.starts_with("https://") {
        return read_bounded(std::fs::File::open(url).map_err(|e| e.to_string())?);
    }
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("Image URL: {e}"))?;
    if !["http", "https"].contains(&parsed.scheme()) {
        return Err("Images require HTTP(S) or a base64 data URI".into());
    }
    let response = blocking_client()?
        .get(parsed)
        .send()
        .map_err(|e| format!("Image fetch: {e}"))?
        .error_for_status()
        .map_err(|e| format!("Image fetch: {e}"))?;
    if response
        .content_length()
        .is_some_and(|n| n > MAX_BYTES as u64)
    {
        return Err("Image exceeds byte limit".into());
    }
    read_bounded(response)
}

fn read_bounded(reader: impl Read) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    reader
        .take((MAX_BYTES + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() > MAX_BYTES {
        return Err("Image exceeds byte limit".into());
    }
    Ok(data)
}
pub(crate) fn decode_rgb(data: &[u8], max_side: u32) -> Result<image::RgbImage> {
    if let Some(rgb) = nvjpg::try_decode_rgb(data, max_side) {
        return Ok(rgb);
    }
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(256 * 1024 * 1024);
    limits.max_image_width = Some(max_side);
    limits.max_image_height = Some(max_side);
    reader.limits(limits);
    Ok(reader
        .decode()
        .map_err(|e| format!("Image decode: {e}"))?
        .to_rgb8())
}

fn round_even(x: f64) -> usize {
    x.round_ties_even() as usize
}
pub fn resize_shape(
    height: usize,
    width: usize,
    factor: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0
        || width == 0
        || height.max(width) as f64 / height.min(width) as f64 > 200.0
        || max_pixels < MIN_PIXELS
    {
        return Err("Invalid image size or aspect ratio".into());
    }
    let (mut h, mut w) = (
        round_even(height as f64 / factor as f64) * factor,
        round_even(width as f64 / factor as f64) * factor,
    );
    let area = (height as f64) * (width as f64);
    if h * w > max_pixels {
        let beta = (area / max_pixels as f64).sqrt();
        h = ((height as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
        w = ((width as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
    } else if h * w < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / area).sqrt();
        h = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    Ok((h, w))
}
#[cfg(test)]
pub fn preprocess(
    data: &[u8],
    v: &VisionSpec,
    detail: &str,
    preparation: &mut super::preparation::Context,
) -> Result<ImageInput> {
    preparation.checkpoint(0)?;
    let source_dims = dimensions(data)?;
    let resized = planned_shape(v, source_dims.0, source_dims.1, detail, None, None)?;
    let policy_hasher = cache::Cache::policy_hasher(v)?;
    Ok(preprocess_prepared(
        data,
        source_dims,
        resized,
        v,
        &policy_hasher,
        None,
        preparation,
    )?
    .0)
}
fn decode_and_resize_image(
    data: &[u8],
    resized_dims: (usize, usize),
    v: &VisionSpec,
) -> Result<ImageInput> {
    let decoded = decode_rgb(data, 32768)?;
    let (height, width) = resized_dims;
    let (content_height, content_width) = if v.layout == ImageLayout::DeepseekV41 {
        deepseek::content_dimensions(
            decoded.height(),
            decoded.width(),
            height as u32,
            width as u32,
        )
    } else {
        (height as u32, width as u32)
    };
    if content_height == 0 || content_width == 0 {
        return Err("Image aspect ratio produces an empty resized image".into());
    }
    // Pillow/torchvision's uint8 bicubic path rounds and clips the horizontal
    // pass before the vertical pass. A single floating-point two-axis resize
    // produces different values at sharp high-contrast edges.
    let resized = resize_rgb8_catmull_rom(
        decoded.as_raw(),
        decoded.width(),
        decoded.height(),
        content_width,
        content_height,
    );
    drop(decoded);
    let rgb = if content_height != height as u32 || content_width != width as u32 {
        let mut canvas =
            image::RgbImage::from_pixel(width as u32, height as u32, image::Rgb([127; 3]));
        image::imageops::replace(
            &mut canvas,
            &resized,
            ((width as u32 - content_width) as f64 * 0.5).round_ties_even() as i64,
            ((height as u32 - content_height) as f64 * 0.5).round_ties_even() as i64,
        );
        canvas
    } else {
        resized
    };
    let (gh, gw) = (height / v.patch_size, width / v.patch_size);
    let input = ImageInput {
        grid_height: gh,
        grid_width: gw,
        pixels: Vec::new(),
        rgb: rgb.into_raw(),
    };
    v.feature_count(&input)?;
    Ok(input)
}

fn preprocess_prepared(
    data: &[u8],
    source_dims: (usize, usize),
    resized_dims: (usize, usize),
    v: &VisionSpec,
    policy_hasher: &sha2::Sha256,
    known_id: Option<cache::Id>,
    preparation: &mut super::preparation::Context,
) -> Result<(ImageInput, Option<cache::Id>)> {
    preparation.checkpoint(0)?;
    let (height, width) = source_dims;
    let source_pixels = height * width;
    let (rh, rw) = resized_dims;
    let cache = preparation.images.clone();
    let identity = cache
        .as_ref()
        .map(|_| known_id.unwrap_or_else(|| cache::Cache::identity(data)));
    let policy = cache::Cache::policy_from_hasher(policy_hasher, rh, rw);
    let gate = cache
        .as_ref()
        .zip(identity)
        .map(|(cache, id)| cache.gate(id));
    let _gate = gate
        .as_ref()
        .map(|gate| gate.lock().unwrap_or_else(|e| e.into_inner()));
    preparation.checkpoint(0)?;
    if let Some(image) = cache
        .as_ref()
        .zip(identity)
        .and_then(|(cache, id)| cache.get(&id, policy))
    {
        preparation.retain(image.host_bytes())?;
        preparation
            .worker_scratch(image.grid_height * image.grid_width * v.encoder_patch_values()? * 2)?;
        return Ok(((*image).clone(), identity));
    }
    // Decode may hold RGBA/16-bit source, RGB conversion and resized patch FP32 together.
    preparation.checkpoint(data.len() + source_pixels * 12 + rh * rw * 16)?;
    preparation.checkpoint(0)?;
    let input = decode_and_resize_image(data, resized_dims, v)?;
    preparation.retain(input.rgb.len())?;
    preparation
        .worker_scratch(input.grid_height * input.grid_width * v.encoder_patch_values()? * 2)?;
    if let Some((cache, id)) = cache.as_ref().zip(identity) {
        cache.insert_with_dims(id, policy, data, Some(source_dims), &input);
    }
    Ok((input, identity))
}

struct PendingDecode {
    index: usize,
    data: ImageBytes,
    known_id: Option<cache::Id>,
    source_dims: (usize, usize),
    resized_dims: (usize, usize),
    uuid: Option<String>,
}

/// Preprocess a list of planned images, decoding up to two uncached images concurrently
/// when their combined decode scratch fits within the request's memory budget.
fn preprocess_planned_batch(
    items: Vec<PendingDecode>,
    v: &VisionSpec,
    policy_hasher: &sha2::Sha256,
    prepared: &mut [Option<ImageInput>],
    preparation: &mut super::preparation::Context,
) -> Result<()> {
    let mut iter = items.into_iter().peekable();
    while let Some(first) = iter.next() {
        let mut pair = vec![first];
        if let Some(second) = iter.peek() {
            let scratch_of = |item: &PendingDecode| {
                let (h, w) = item.source_dims;
                let (rh, rw) = item.resized_dims;
                item.data
                    .len()
                    .saturating_add(h.saturating_mul(w).saturating_mul(12))
                    .saturating_add(rh.saturating_mul(rw).saturating_mul(16))
            };
            let combined = scratch_of(&pair[0]).saturating_add(scratch_of(second));
            if preparation.checkpoint(combined).is_ok() {
                pair.push(iter.next().expect("peeked second item"));
            }
        }
        if pair.len() == 2 {
            // Distinct content identities can decode in parallel without double-counting
            // cache misses or racing on identical cache gates; duplicates stay sequential
            // so the second image hits the entry populated by the first.
            let cache = preparation.images.clone();
            let id0 = cache.as_ref().map(|_| {
                pair[0]
                    .known_id
                    .unwrap_or_else(|| cache::Cache::identity(pair[0].data.as_slice()))
            });
            let id1 = cache.as_ref().map(|_| {
                pair[1]
                    .known_id
                    .unwrap_or_else(|| cache::Cache::identity(pair[1].data.as_slice()))
            });
            if cache.is_some() && id0 == id1 {
                for item in pair {
                    let (image, id) = preprocess_prepared(
                        item.data.as_slice(),
                        item.source_dims,
                        item.resized_dims,
                        v,
                        policy_hasher,
                        item.known_id,
                        preparation,
                    )?;
                    preparation.release(item.data.len());
                    prepared[item.index] = Some(image);
                    if let Some((cache, uuid)) =
                        preparation.images.as_ref().zip(item.uuid.as_deref())
                    {
                        let id = id.unwrap_or_else(|| cache::Cache::identity(item.data.as_slice()));
                        cache.bind_with_id(uuid, id)?;
                    }
                }
                continue;
            }
            // Hold both cache gates in deterministic id order before checking the cache so
            // concurrent HTTP requests coalesce without double-counting misses or deadlock.
            let gates: Vec<_> = {
                let mut ids: Vec<_> = [id0, id1].into_iter().flatten().collect();
                ids.sort_unstable();
                ids.dedup();
                ids.into_iter()
                    .filter_map(|id| cache.as_ref().map(|c| c.gate(id)))
                    .collect()
            };
            let _guards: Vec<_> = gates
                .iter()
                .map(|g| g.lock().unwrap_or_else(|e| e.into_inner()))
                .collect();
            let mut misses = Vec::with_capacity(2);
            let mut hits = Vec::with_capacity(2);
            for (item, identity) in pair.into_iter().zip([id0, id1]) {
                let policy = cache::Cache::policy_from_hasher(
                    policy_hasher,
                    item.resized_dims.0,
                    item.resized_dims.1,
                );
                if let Some(cached) = cache
                    .as_ref()
                    .zip(identity)
                    .and_then(|(c, id)| c.get(&id, policy))
                {
                    hits.push((item, (*cached).clone(), identity));
                } else {
                    misses.push((item, identity, policy));
                }
            }
            for (item, image, id) in hits {
                preparation.retain(image.host_bytes())?;
                preparation.worker_scratch(
                    image.grid_height * image.grid_width * v.encoder_patch_values()? * 2,
                )?;
                preparation.release(item.data.len());
                prepared[item.index] = Some(image);
                if let Some((cache, uuid)) = preparation.images.as_ref().zip(item.uuid.as_deref()) {
                    let id = id.unwrap_or_else(|| cache::Cache::identity(item.data.as_slice()));
                    cache.bind_with_id(uuid, id)?;
                }
            }
            if !misses.is_empty() {
                preparation.checkpoint(0)?;
                let decoded: Vec<Result<ImageInput>> = if misses.len() == 2 {
                    misses
                        .par_iter()
                        .map(|(item, _, _)| {
                            decode_and_resize_image(item.data.as_slice(), item.resized_dims, v)
                        })
                        .collect()
                } else {
                    misses
                        .iter()
                        .map(|(item, _, _)| {
                            decode_and_resize_image(item.data.as_slice(), item.resized_dims, v)
                        })
                        .collect()
                };
                for ((item, identity, policy), result) in misses.into_iter().zip(decoded) {
                    let image = result?;
                    preparation.retain(image.rgb.len())?;
                    preparation.worker_scratch(
                        image.grid_height * image.grid_width * v.encoder_patch_values()? * 2,
                    )?;
                    if let Some((cache, id)) = cache.as_ref().zip(identity) {
                        cache.insert_with_dims(
                            id,
                            policy,
                            item.data.as_slice(),
                            Some(item.source_dims),
                            &image,
                        );
                    }
                    preparation.release(item.data.len());
                    prepared[item.index] = Some(image);
                    if let Some((cache, uuid)) =
                        preparation.images.as_ref().zip(item.uuid.as_deref())
                    {
                        let id = identity
                            .unwrap_or_else(|| cache::Cache::identity(item.data.as_slice()));
                        cache.bind_with_id(uuid, id)?;
                    }
                }
            }
            continue;
        }
        let item = pair.pop().expect("single item");
        let (image, id) = preprocess_prepared(
            item.data.as_slice(),
            item.source_dims,
            item.resized_dims,
            v,
            policy_hasher,
            item.known_id,
            preparation,
        )?;
        preparation.release(item.data.len());
        prepared[item.index] = Some(image);
        if let Some((cache, uuid)) = preparation.images.as_ref().zip(item.uuid.as_deref()) {
            let id = id.unwrap_or_else(|| cache::Cache::identity(item.data.as_slice()));
            cache.bind_with_id(uuid, id)?;
        }
    }
    Ok(())
}
#[cfg(test)]
pub fn messages(
    messages: Vec<Value>,
    spec: Option<&VisionSpec>,
    preparation: &mut super::preparation::Context,
) -> Result<(Vec<Value>, Vec<ImageInput>)> {
    messages_with_options(messages, spec, &ImageProcessing::default(), preparation)
}
pub fn messages_with_options(
    mut messages: Vec<Value>,
    spec: Option<&VisionSpec>,
    options: &ImageProcessing,
    preparation: &mut super::preparation::Context,
) -> Result<(Vec<Value>, Vec<ImageInput>)> {
    let mut descriptors = Vec::new();
    for message in &messages {
        if let Some(parts) = message["content"].as_array() {
            for part in parts.iter().filter(|p| p["type"] == "image_url") {
                if message["role"] != "user"
                    && !(matches!(message["role"].as_str(), Some("tool" | "assistant"))
                        && spec.is_some_and(|v| v.layout == ImageLayout::DeepseekV41))
                {
                    return Err("Image parts are supported in user messages".into());
                }
                let url = part["image_url"]["url"].as_str();
                if !part["image_url"]["url"].is_null() && url.is_none() {
                    return Err("image_url.url must be a string or null".into());
                }
                let uuid = part
                    .get("uuid")
                    .map(|value| {
                        value
                            .as_str()
                            .filter(|id| !id.is_empty() && id.len() <= 256)
                            .ok_or("Image uuid must be a nonempty string of at most 256 bytes")
                    })
                    .transpose()?;
                if url.is_none() && uuid.is_none() {
                    return Err("image_url requires url or a cached uuid".into());
                }
                let detail = part["image_url"]
                    .get("detail")
                    .map(|v| v.as_str().ok_or("Invalid image detail"))
                    .transpose()?
                    .unwrap_or("auto");
                if !["auto", "high", "low"].contains(&detail) {
                    return Err("image_url.detail must be auto, high or low".into());
                }
                descriptors.push((url, detail, uuid));
            }
        }
    }
    let count = descriptors.len();
    let mut prepared: Vec<Option<ImageInput>> =
        std::iter::repeat_with(|| None).take(count).collect();
    if options.max_pixels.is_some_and(|n| n < MIN_PIXELS)
        || options.max_tokens == Some(0)
        || options.max_tokens_per_image == Some(0)
        || options.max_images == Some(0)
    {
        return Err(
            "image_processing requires max_pixels >= 65536 and positive max_tokens/max_images"
                .into(),
        );
    }
    if options.max_images.is_some_and(|n| count > n) {
        return Err("Image count exceeds image_processing.max_images".into());
    }
    if count > 0 {
        let v = spec.ok_or("This model manifest has no vision encoder")?;
        let factor = v.patch_size * v.merge_size;
        let token_pixels = factor * factor;
        let budget = options
            .max_tokens
            .unwrap_or(v.max_features)
            .min(v.max_features);
        // Group-wide resizing changes old image tokens when another turn adds
        // an image. Native DeepSeek histories use deterministic per-image caps.
        let auto_resize = options.auto_resize && v.layout != ImageLayout::DeepseekV41;
        let minimum_tokens = if v.layout == ImageLayout::DeepseekV41 {
            4
        } else {
            MIN_PIXELS.div_ceil(token_pixels)
        };
        if count > budget / minimum_tokens {
            return Err(format!(
                "Images exceed feature capacity at minimum image detail: {count} images, {budget} available features; reduce the image count"
            ));
        }
        // Inspect dimensions before decoding. Compressed inputs are budgeted too;
        // only the current image has decoder/resize/upload scratch.
        let policy_hasher = cache::Cache::policy_hasher(v)?;
        let mut pending = Vec::with_capacity(count);
        let mut direct_pair = Vec::with_capacity(2);
        let mut total = 0;
        let mut fixed = 0;
        let mut demand = Vec::new();
        for (i, &(url, detail, uuid)) in descriptors.iter().enumerate() {
            let (data, known_id, cached_dims) = if let Some(url) = url {
                (load_bytes(url, preparation)?, None, None)
            } else {
                if !direct_pair.is_empty() {
                    preprocess_planned_batch(
                        std::mem::take(&mut direct_pair),
                        v,
                        &policy_hasher,
                        &mut prepared,
                        preparation,
                    )?;
                }
                preparation.checkpoint(MAX_BYTES)?;
                let cache = preparation
                    .images
                    .as_ref()
                    .ok_or("Image uuid cache is unavailable; resend image_url.url")?;
                let source = cache.lookup_uuid(uuid.ok_or("Missing image uuid")?)?;
                (
                    ImageBytes::Shared(source.data),
                    Some(source.id),
                    source.dims,
                )
            };
            preparation.retain(data.len())?;
            let (h, w) = match cached_dims {
                Some(dims) => dims,
                None => dimensions(data.as_slice())?,
            };
            let max_pixels = if detail == "low" {
                v.minimum_pixels()
            } else {
                options
                    .max_pixels
                    .unwrap_or(usize::MAX)
                    .min(v.max_patches * v.patch_size * v.patch_size)
                    .min(16_777_216)
            };
            let (rh, rw) = planned_shape(
                v,
                h,
                w,
                detail,
                Some(max_pixels),
                options.max_tokens_per_image,
            )?;
            if options.max_pixels.is_some_and(|n| rh * rw > n) {
                return Err(
                    "Image aspect ratio cannot fit image_processing.max_pixels at minimum detail"
                        .into(),
                );
            }
            let features = v.grid_features(rh / v.patch_size, rw / v.patch_size)?;
            let (mh, mw) = planned_shape(v, h, w, detail, Some(v.minimum_pixels()), None)?;
            let minimum = v.grid_features(mh / v.patch_size, mw / v.patch_size)?;
            total += features;
            if detail == "auto" {
                demand.push((features, minimum));
            } else {
                fixed += features;
            }
            if auto_resize {
                pending.push((data, known_id, (h, w), (rh, rw), detail, features));
            } else {
                if total > budget {
                    return Err(format!(
                        "Images exceed feature capacity: require at least {total} visual tokens, limit {budget}; lower image_processing.max_pixels/max_tokens_per_image, increase the explicit total budget within the model context, or use fewer images"
                    ));
                }
                direct_pair.push(PendingDecode {
                    index: i,
                    data,
                    known_id,
                    source_dims: (h, w),
                    resized_dims: (rh, rw),
                    uuid: uuid.map(str::to_owned),
                });
                if direct_pair.len() == 2 {
                    preprocess_planned_batch(
                        std::mem::take(&mut direct_pair),
                        v,
                        &policy_hasher,
                        &mut prepared,
                        preparation,
                    )?;
                }
            }
        }
        if !direct_pair.is_empty() {
            preprocess_planned_batch(direct_pair, v, &policy_hasher, &mut prepared, preparation)?;
        }
        let limits = if total > budget {
            if !auto_resize || fixed > budget {
                return Err(format!(
                    "Images exceed feature capacity: require {total} visual tokens, limit {budget}; lower image_processing.max_pixels, enable image_processing.auto_resize for auto images, or use fewer images"
                ));
            }
            feature_limits(&demand, budget - fixed)?
        } else {
            demand.iter().map(|&(n, _)| n).collect()
        };
        let mut limits = limits.into_iter();
        let mut planned_batch = Vec::with_capacity(pending.len());
        for (i, (data, known_id, (h, w), initial_resized, detail, features)) in
            pending.into_iter().enumerate()
        {
            let limit = if detail == "auto" {
                limits.next().ok_or("Missing automatic image limit")?
            } else {
                features
            };
            let resized = if limit == features {
                initial_resized
            } else {
                planned_shape(v, h, w, detail, options.max_pixels, Some(limit))?
            };
            planned_batch.push(PendingDecode {
                index: i,
                data,
                known_id,
                source_dims: (h, w),
                resized_dims: resized,
                uuid: descriptors[i].2.map(str::to_owned),
            });
        }
        preprocess_planned_batch(planned_batch, v, &policy_hasher, &mut prepared, preparation)?;
    }
    drop(descriptors);
    let mut images = Vec::with_capacity(count);
    for message in &mut messages {
        let Some(parts) = message["content"].as_array() else {
            continue;
        };
        let mut content = String::new();
        let is_deepseek = spec.is_some_and(|v| v.layout == ImageLayout::DeepseekV41);
        for (index, part) in parts.iter().enumerate() {
            preparation.checkpoint(0)?;
            if is_deepseek && index > 0 {
                content.push_str("\n\n");
            }
            match part["type"].as_str() {
                Some("text") => {
                    content.push_str(part["text"].as_str().ok_or("Text part needs text")?)
                }
                Some("audio") => content.push_str("<|audio_start|><|audio_pad|><|audio_end|>"),
                Some("image_url") => {
                    images.push(
                        prepared[images.len()]
                            .take()
                            .ok_or("Missing prepared image")?,
                    );
                    content.push_str(if is_deepseek {
                        "<｜deepseek_image｜>"
                    } else {
                        MARKER
                    });
                }
                _ => return Err("Supported content parts: text and image_url".into()),
            }
        }
        message["content"] = json!(content);
    }
    Ok((messages, images))
}

#[cfg(test)]
#[path = "image_tests.rs"]
mod tests;
