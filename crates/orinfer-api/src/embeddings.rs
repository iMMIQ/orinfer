//! Embeddings protocol, retrieval prefixes, and Pixtral image preparation.
use crate::server::{decode_rgb, load_source as load_image, resize_rgb8_catmull_rom, resize_shape};
use base64::{Engine, engine::general_purpose::STANDARD};
use orinfer_engine::{
    embedding::Model,
    execution::LoadOptions,
    vision::{ImageInput, VisionSpec},
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, String>;

struct WemmTokens {
    im_start: u32,
    im_end: u32,
    user: u32,
    newline: u32,
    embedding: u32,
}

enum EmbeddingMode {
    Nemotron {
        patches: usize,
    },
    Wemm {
        vision: Box<VisionSpec>,
        tokens: WemmTokens,
    },
    TextOnly,
}

struct Codec {
    tokenizer: Tokenizer,
    hashes: BTreeMap<String, String>,
    context: usize,
    mode: EmbeddingMode,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MultimodalInput<'a> {
    #[serde(default)]
    text: &'a str,
    #[serde(default, borrow)]
    images: Vec<&'a str>,
}
struct Prepared {
    tokens: Vec<u32>,
    images: Vec<ImageInput>,
    index: Vec<i32>,
}
struct PreparedRequest {
    items: Vec<Prepared>,
    dimensions: Option<usize>,
    base64: bool,
    model_id: String,
}
struct EmbeddingOutput {
    vectors: Vec<Vec<f32>>,
    tokens: usize,
    base64: bool,
    model_id: String,
}
impl Codec {
    fn load(root: &Path) -> Result<Self> {
        let frontend = crate::encoder_service::load_frontend_descriptor(root)?;
        let tokenizer = crate::encoder_service::unbounded_tokenizer(frontend.tokenizer)?;
        let mode = if !frontend.metadata["vision"].is_null() {
            let vision: VisionSpec = serde_json::from_value(frontend.metadata["vision"].clone())
                .map_err(|e| format!("Invalid embedding vision metadata: {e}"))?;
            let token_id = |name: &str| -> Result<u32> {
                tokenizer
                    .token_to_id(name)
                    .ok_or_else(|| format!("Missing WeMM token {name}"))
            };
            let tokens = WemmTokens {
                im_start: token_id("<|im_start|>")?,
                im_end: token_id("<|im_end|>")?,
                user: token_id("user")?,
                newline: token_id("Ċ")?,
                embedding: token_id("<embedding>")?,
            };
            if token_id("<|vision_start|>")? != vision.vision_start_token_id
                || token_id("<|vision_end|>")? != vision.vision_end_token_id
                || token_id("<|image_pad|>")? != vision.image_token_id
            {
                return Err("WeMM tokenizer vision token IDs disagree with manifest".into());
            }
            EmbeddingMode::Wemm {
                vision: Box::new(vision),
                tokens,
            }
        } else {
            let patches = frontend.metadata["embedding"]["max_patches"]
                .as_u64()
                .ok_or("Missing vision capacity")? as usize;
            if patches == 0 {
                EmbeddingMode::TextOnly
            } else {
                for (token, id) in [("[IMG]", 10), ("[IMG_BREAK]", 12), ("[IMG_END]", 13)] {
                    if tokenizer.token_to_id(token) != Some(id) {
                        return Err(format!("Unexpected image token {token}"));
                    }
                }
                EmbeddingMode::Nemotron { patches }
            }
        };
        Ok(Self {
            tokenizer,
            hashes: frontend.hashes,
            context: frontend.context,
            mode,
        })
    }

    fn default_model_id(&self) -> &'static str {
        match &self.mode {
            EmbeddingMode::Nemotron { .. } => "nemotron-3.5-embed-1b",
            EmbeddingMode::Wemm { .. } => "wemm-embedding-2b",
            EmbeddingMode::TextOnly => "qwen3-embed",
        }
    }

    fn prepare_one_wemm(
        &self,
        vision: &VisionSpec,
        tok: &WemmTokens,
        input: &Value,
        local: bool,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<(Prepared, usize)> {
        let factor = vision.patch_size * vision.merge_size;
        let max_pixels =
            16_777_216usize.min(vision.max_patches * vision.patch_size * vision.patch_size);
        let (text, sources) = if let Some(text) = input.as_str() {
            (text, vec![])
        } else {
            if !input.is_object() {
                return Err("Embedding input must be text or a text/images object".into());
            }
            let input = MultimodalInput::deserialize(input)
                .map_err(|e| format!("Invalid multimodal embedding input: {e}"))?;
            if input.images.len() > 8 {
                return Err("Embedding images must be a list of at most eight URLs".into());
            }
            (input.text, input.images)
        };
        let trimmed = text.trim();
        if text.len() > 4 * 1024 * 1024 || (trimmed.is_empty() && sources.is_empty()) {
            return Err("Embedding input is empty or exceeds the text limit".into());
        }
        let mut images = Vec::with_capacity(sources.len());
        let mut tokens = Vec::new();
        let mut item_bytes = 0usize;
        tokens.push(tok.im_start);
        tokens.push(tok.user);
        tokens.push(tok.newline);
        for source in sources {
            let owned;
            let raw_bytes = match prefetched.get(source) {
                Some(Ok(bytes)) => bytes.as_slice(),
                Some(Err(err)) => return Err(err.clone()),
                None => {
                    owned = load_image(source, local)?;
                    owned.as_slice()
                }
            };
            let image = preprocess_qwen_embedding_image(raw_bytes, vision, factor, max_pixels)?;
            let features = vision.feature_count(&image)?;
            item_bytes += image.rgb.len();
            if item_bytes > 256 * 1024 * 1024 {
                return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
            }
            tokens.push(vision.vision_start_token_id);
            tokens.extend(std::iter::repeat_n(vision.image_token_id, features));
            tokens.push(vision.vision_end_token_id);
            images.push(image);
        }
        if !trimmed.is_empty() {
            let safe_text = trimmed.replace("<|", "<\u{200c}|");
            let encoded = self
                .tokenizer
                .encode(safe_text, false)
                .map_err(|e| e.to_string())?;
            tokens.extend_from_slice(encoded.get_ids());
        }
        tokens.push(tok.im_end);
        tokens.push(tok.newline);
        tokens.push(tok.embedding);
        if tokens.is_empty() || tokens.len() > self.context {
            return Err("Embedding input exceeds model context".into());
        }
        item_bytes += tokens.len() * 8;
        if item_bytes > 256 * 1024 * 1024 {
            return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
        }
        Ok((
            Prepared {
                tokens,
                images,
                index: Vec::new(),
            },
            item_bytes,
        ))
    }

    fn prepare_batch_wemm(
        &self,
        vision: &VisionSpec,
        tok: &WemmTokens,
        inputs: &[Value],
        local: bool,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<Vec<Prepared>> {
        let items: Vec<(Prepared, usize)> = if inputs.len() > 1 {
            inputs
                .par_iter()
                .map(|input| self.prepare_one_wemm(vision, tok, input, local, prefetched))
                .collect::<Result<Vec<_>>>()?
        } else {
            inputs
                .iter()
                .map(|input| self.prepare_one_wemm(vision, tok, input, local, prefetched))
                .collect::<Result<Vec<_>>>()?
        };
        let mut prepared = Vec::with_capacity(items.len());
        let mut prepared_bytes = 0usize;
        for (item, item_bytes) in items {
            prepared_bytes = prepared_bytes.saturating_add(item_bytes);
            if prepared_bytes > 256 * 1024 * 1024 {
                return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
            }
            prepared.push(item);
        }
        Ok(prepared)
    }

    fn prepare_batch(
        &self,
        inputs: &[Value],
        role: &str,
        local: bool,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
        truncate_prompt_tokens: Option<usize>,
    ) -> Result<Vec<Prepared>> {
        let patches = match &self.mode {
            EmbeddingMode::Wemm { vision, tokens } => {
                return self.prepare_batch_wemm(vision, tokens, inputs, local, prefetched);
            }
            EmbeddingMode::TextOnly => {
                return self.prepare_text_only_batch(inputs, truncate_prompt_tokens);
            }
            EmbeddingMode::Nemotron { patches } => *patches,
        };
        let mut prompts = Vec::with_capacity(inputs.len());
        let mut all_images = Vec::with_capacity(inputs.len());
        let mut prepared_image_bytes = 0usize;
        for input in inputs {
            let (text, sources) = if let Some(text) = input.as_str() {
                (text, vec![])
            } else {
                if !input.is_object() {
                    return Err("Embedding input must be text or a text/images object".into());
                }
                let input = MultimodalInput::deserialize(input)
                    .map_err(|e| format!("Invalid multimodal embedding input: {e}"))?;
                if input.images.len() > 8 {
                    return Err("Embedding images must be a list of at most eight URLs".into());
                }
                (input.text, input.images)
            };
            if text.len() > 4 * 1024 * 1024 || (text.is_empty() && sources.is_empty()) {
                return Err("Embedding input is empty or exceeds the text limit".into());
            }
            if role == "query" && !sources.is_empty() {
                return Err("Nemotron retrieval queries accept text only".into());
            }
            let mut images = Vec::with_capacity(sources.len());
            let mut prompt = if role == "query" {
                "query: ".to_string()
            } else {
                "passage: ".to_string()
            };
            for source in sources {
                let raw = match prefetched.get(source) {
                    Some(Ok(bytes)) => preprocess(bytes, patches)?,
                    Some(Err(err)) => return Err(err.clone()),
                    None => preprocess(&load_image(source, local)?, patches)?,
                };
                prepared_image_bytes += raw.pixels.len() * 4;
                if prepared_image_bytes > 256 * 1024 * 1024 {
                    return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
                }
                if !images.is_empty() {
                    prompt.push(' ');
                }
                for y in 0..raw.grid_height / 2 {
                    for _ in 0..raw.grid_width / 2 {
                        prompt.push_str("[IMG]");
                    }
                    prompt.push_str(if y + 1 == raw.grid_height / 2 {
                        "[IMG_END]"
                    } else {
                        "[IMG_BREAK]"
                    });
                }
                images.push(raw);
            }
            if !text.is_empty() {
                if !images.is_empty() {
                    prompt.push(' ');
                }
                prompt.push_str(&text.replace('[', "[\u{200c}").replace('<', "<\u{200c}"));
            }
            prompts.push(prompt);
            all_images.push(images);
        }
        let encodings = self
            .tokenizer
            .encode_batch_fast(prompts, false)
            .map_err(|e| e.to_string())?;
        let mut prepared = Vec::with_capacity(encodings.len());
        let mut prepared_bytes = 0usize;
        for (encoded, images) in encodings.into_iter().zip(all_images) {
            let tokens = encoded.get_ids().to_vec();
            if tokens.is_empty() || tokens.len() > self.context {
                return Err("Embedding input exceeds model context".into());
            }
            let mut feature = 0;
            let index = tokens
                .iter()
                .map(|&t| {
                    if t == 10 {
                        let i = feature;
                        feature += 1;
                        i
                    } else {
                        -1
                    }
                })
                .collect();
            prepared_bytes +=
                tokens.len() * 8 + images.iter().map(|i| i.pixels.len() * 4).sum::<usize>();
            if prepared_bytes > 256 * 1024 * 1024 {
                return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
            }
            prepared.push(Prepared {
                tokens,
                images,
                index,
            });
        }
        Ok(prepared)
    }
    /// Verbatim text-only preparation for causal encoder models (e.g., Qwen3-8B / CLM):
    /// preserves exact input text without retrieval prefixes or character rewriting,
    /// tokenizes with `add_special_tokens = false`, and also accepts pre-tokenized
    /// integer token-ID arrays.
    fn prepare_text_only_batch(
        &self,
        inputs: &[Value],
        truncate_prompt_tokens: Option<usize>,
    ) -> Result<Vec<Prepared>> {
        enum Item {
            Text,
            Tokens(Vec<u32>),
        }
        let max_len = truncate_prompt_tokens
            .map(|n| n.min(self.context))
            .unwrap_or(self.context);
        let mut parsed = Vec::with_capacity(inputs.len());
        let mut text_indices = Vec::new();
        let mut text_prompts = Vec::new();
        for (idx, input) in inputs.iter().enumerate() {
            if let Some(text) = input.as_str() {
                if text.is_empty() || text.len() > 4 * 1024 * 1024 {
                    return Err("Embedding input is empty or exceeds the text limit".into());
                }
                text_indices.push(idx);
                text_prompts.push(text.to_owned());
                parsed.push(Item::Text);
            } else if let Some(arr) = input.as_array() {
                if arr.is_empty() {
                    return Err("Embedding token array must be non-empty".into());
                }
                let mut ids = Vec::with_capacity(arr.len());
                for v in arr {
                    let id = v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or(
                        "Embedding token array must contain non-negative integer token IDs",
                    )?;
                    ids.push(id);
                }
                parsed.push(Item::Tokens(ids));
            } else if input.is_object() {
                let mm = MultimodalInput::deserialize(input)
                    .map_err(|e| format!("Invalid embedding input object: {e}"))?;
                if !mm.images.is_empty() {
                    return Err("Text-only embedding model does not accept images".into());
                }
                if mm.text.is_empty() || mm.text.len() > 4 * 1024 * 1024 {
                    return Err("Embedding input is empty or exceeds the text limit".into());
                }
                text_indices.push(idx);
                text_prompts.push(mm.text.to_owned());
                parsed.push(Item::Text);
            } else {
                return Err("Embedding input must be a string or token ID array".into());
            }
        }
        let mut encoded_map: HashMap<usize, Vec<u32>> = HashMap::with_capacity(text_indices.len());
        if !text_prompts.is_empty() {
            let encodings = self
                .tokenizer
                .encode_batch_fast(text_prompts, false)
                .map_err(|e| e.to_string())?;
            for (idx, enc) in text_indices.into_iter().zip(encodings) {
                encoded_map.insert(idx, enc.get_ids().to_vec());
            }
        }
        let mut prepared = Vec::with_capacity(parsed.len());
        let mut prepared_bytes = 0usize;
        for (idx, item) in parsed.into_iter().enumerate() {
            let mut tokens = match item {
                Item::Text => encoded_map.remove(&idx).expect("encoded text"),
                Item::Tokens(ids) => ids,
            };
            if truncate_prompt_tokens.is_some() && tokens.len() > max_len {
                tokens.truncate(max_len);
            }
            if tokens.is_empty() || tokens.len() > self.context {
                return Err("Embedding input exceeds model context".into());
            }
            let index = vec![-1i32; tokens.len()];
            prepared_bytes += tokens.len() * 8;
            if prepared_bytes > 256 * 1024 * 1024 {
                return Err("Embedding batch exceeds the 256 MiB preparation budget".into());
            }
            prepared.push(Prepared {
                tokens,
                images: Vec::new(),
                index,
            });
        }
        Ok(prepared)
    }
    #[cfg(test)]
    fn prepare(&self, input: &Value, role: &str, local: bool) -> Result<Prepared> {
        Ok(self
            .prepare_batch(
                std::slice::from_ref(input),
                role,
                local,
                &HashMap::new(),
                None,
            )?
            .into_iter()
            .next()
            .expect("single prepared item"))
    }
}

fn preprocess_qwen_embedding_image(
    bytes: &[u8],
    v: &VisionSpec,
    factor: usize,
    max_pixels: usize,
) -> Result<ImageInput> {
    let rgb = decode_rgb(bytes, 32768)?;
    let (height, width) = (rgb.height() as usize, rgb.width() as usize);
    if height == 0 || width == 0 {
        return Err("Empty embedding image".into());
    }
    let (target_h, target_w) = resize_shape(height, width, factor, max_pixels)?;
    let raw = if target_h == height && target_w == width {
        rgb.into_raw()
    } else {
        resize_rgb8_catmull_rom(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            target_w as u32,
            target_h as u32,
        )
        .into_raw()
    };
    Ok(ImageInput {
        rgb: raw,
        grid_height: target_h / v.patch_size,
        grid_width: target_w / v.patch_size,
        pixels: Vec::new(),
    })
}

fn preprocess(bytes: &[u8], max_patches: usize) -> Result<ImageInput> {
    let rgb = decode_rgb(bytes, 16384)?;
    let (height, width) = (rgb.height() as usize, rgb.width() as usize);
    if height == 0 || width == 0 {
        return Err("Empty embedding image".into());
    }
    let ratio = (height.max(width) as f64 / 1120.0).max(1.0);
    let h = ((height as f64 / ratio).floor() as usize).div_ceil(28) * 28;
    let w = ((width as f64 / ratio).floor() as usize).div_ceil(28) * 28;
    let (gh, gw) = (h / 14, w / 14);
    if gh * gw > max_patches {
        return Err("Image exceeds compiled embedding patch capacity".into());
    }
    let resized =
        resize_rgb8_catmull_rom(rgb.as_raw(), rgb.width(), rgb.height(), w as u32, h as u32);
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.261_302_6, 0.275_777_1];
    let inv_scale = [
        1.0 / (255.0 * std[0]),
        1.0 / (255.0 * std[1]),
        1.0 / (255.0 * std[2]),
    ];
    let bias = [-mean[0] / std[0], -mean[1] / std[1], -mean[2] / std[2]];
    let raw = resized.as_raw();
    let row_stride = w * 3;
    let mut pixels = vec![0.0_f32; gh * gw * 588];
    let pack_patch_row = |py: usize, row_patches: &mut [f32]| {
        let base_y = py * 14;
        for (px, patch_out) in row_patches.as_chunks_mut::<588>().0.iter_mut().enumerate() {
            let base_x = px * 14 * 3;
            let (ch0, rest) = patch_out.split_at_mut(196);
            let (ch1, ch2) = rest.split_at_mut(196);
            for y in 0..14 {
                let row = (base_y + y) * row_stride + base_x;
                let dst = y * 14;
                #[cfg(target_arch = "aarch64")]
                // SAFETY: `row + 8 * 3 <= raw.len()` and `dst + 8 <= 196` for 8 pixels;
                // remaining 6 pixels are handled in the scalar tail below.
                unsafe {
                    use std::arch::aarch64::*;
                    let rgb8 = vld3_u8(raw.as_ptr().add(row));
                    for (plane, (c_out, (&s, &b))) in [rgb8.0, rgb8.1, rgb8.2].into_iter().zip([
                        (&mut ch0[dst..], (&inv_scale[0], &bias[0])),
                        (&mut ch1[dst..], (&inv_scale[1], &bias[1])),
                        (&mut ch2[dst..], (&inv_scale[2], &bias[2])),
                    ]) {
                        let u16v = vmovl_u8(plane);
                        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16v)));
                        let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16v)));
                        let vs = vdupq_n_f32(s);
                        let vb = vdupq_n_f32(b);
                        vst1q_f32(c_out.as_mut_ptr(), vfmaq_f32(vb, f0, vs));
                        vst1q_f32(c_out.as_mut_ptr().add(4), vfmaq_f32(vb, f1, vs));
                    }
                }
                let start_x = if cfg!(target_arch = "aarch64") { 8 } else { 0 };
                for x in start_x..14 {
                    let p = row + x * 3;
                    ch0[dst + x] = raw[p] as f32 * inv_scale[0] + bias[0];
                    ch1[dst + x] = raw[p + 1] as f32 * inv_scale[1] + bias[1];
                    ch2[dst + x] = raw[p + 2] as f32 * inv_scale[2] + bias[2];
                }
            }
        }
    };
    if gh * gw >= 256 {
        pixels
            .par_chunks_exact_mut(gw * 588)
            .enumerate()
            .for_each(|(py, row_patches)| pack_patch_row(py, row_patches));
    } else {
        for (py, row_patches) in pixels.chunks_exact_mut(gw * 588).enumerate() {
            pack_patch_row(py, row_patches);
        }
    }
    Ok(ImageInput {
        rgb: Vec::new(),
        grid_height: gh,
        grid_width: gw,
        pixels,
    })
}

fn prepare_request(
    codec: &Codec,
    max_dimension: usize,
    request: Value,
    model_id: &str,
    local: bool,
    prefetched: &HashMap<String, Result<Vec<u8>>>,
) -> Result<PreparedRequest> {
    let object = request
        .as_object()
        .ok_or("Embedding request must be an object")?;
    for key in object.keys() {
        if ![
            "input",
            "input_type",
            "model",
            "dimensions",
            "encoding_format",
            "truncate_prompt_tokens",
            "user",
        ]
        .contains(&key.as_str())
        {
            return Err(format!("Unknown embedding request field {key}"));
        }
    }
    let truncate_prompt_tokens = match object.get("truncate_prompt_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => {
            if !matches!(codec.mode, EmbeddingMode::TextOnly) {
                return Err(
                    "truncate_prompt_tokens is supported only for text-only embedding models"
                        .into(),
                );
            }
            Some(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or("Invalid truncate_prompt_tokens")? as usize,
            )
        }
    };
    if object
        .get("model")
        .is_some_and(|m| m.as_str() != Some(model_id))
    {
        return Err("Unknown embedding model".into());
    }
    let role = object
        .get("input_type")
        .map_or(Ok("document"), |v| v.as_str().ok_or("Invalid input_type"))?;
    if !["query", "document"].contains(&role) {
        return Err("input_type must be query or document".into());
    }
    let dimensions = match object.get("dimensions") {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|&n| n > 0 && n <= max_dimension as u64)
                .ok_or("Invalid embedding dimensions")? as usize,
        ),
    };
    let encoding = object
        .get("encoding_format")
        .map_or(Ok("float"), |v| v.as_str().ok_or("Invalid encoding_format"))?;
    if !["float", "base64"].contains(&encoding) {
        return Err("encoding_format must be float or base64".into());
    }
    let input = object.get("input").ok_or("Missing embedding input")?;
    let single_token_array = matches!(codec.mode, EmbeddingMode::TextOnly)
        && input
            .as_array()
            .is_some_and(|arr| !arr.is_empty() && arr.iter().all(Value::is_u64));
    let inputs = if single_token_array {
        std::slice::from_ref(input)
    } else if let Some(v) = input.as_array() {
        v.as_slice()
    } else {
        std::slice::from_ref(input)
    };
    if inputs.is_empty() || inputs.len() > 128 {
        return Err("Embedding input batch must contain 1..128 items".into());
    }
    let items = codec.prepare_batch(inputs, role, local, prefetched, truncate_prompt_tokens)?;
    Ok(PreparedRequest {
        items,
        dimensions,
        base64: encoding == "base64",
        model_id: model_id.to_owned(),
    })
}

fn format_embedding_output(output: EmbeddingOutput) -> Value {
    let mut data = Vec::with_capacity(output.vectors.len());
    for (index, vector) in output.vectors.into_iter().enumerate() {
        let embedding = if output.base64 {
            let mut bytes = Vec::with_capacity(vector.len() * 4);
            for f in vector {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            json!(STANDARD.encode(bytes))
        } else {
            json!(vector)
        };
        data.push(json!({"object":"embedding", "index":index, "embedding":embedding}));
    }
    json!({
        "object": "list",
        "data": data,
        "model": output.model_id,
        "usage": {"prompt_tokens": output.tokens, "total_tokens": output.tokens}
    })
}

fn execute_single(model: &mut Model, req: PreparedRequest) -> Result<EmbeddingOutput> {
    let tokens: usize = req.items.iter().map(|p| p.tokens.len()).sum();
    let vectors = model.embed_many(
        &req.items
            .iter()
            .map(|p| (p.tokens.as_slice(), p.images.as_slice(), p.index.as_slice()))
            .collect::<Vec<_>>(),
        req.dimensions,
    )?;
    Ok(EmbeddingOutput {
        vectors,
        tokens,
        base64: req.base64,
        model_id: req.model_id,
    })
}

pub fn run_model(root: &Path, requests: &Path, options: LoadOptions) -> Result<Value> {
    let request: Value =
        serde_json::from_slice(&std::fs::read(requests).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let (codec, mut model) =
        crate::server::startup::load_parallel(|| Codec::load(root), || Model::load(root, options))?;
    if &codec.hashes != model.frontend_assets() {
        return Err("Embedding frontend changed during loading".into());
    }
    let id = request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(codec.default_model_id())
        .to_owned();
    let started = Instant::now();
    let prepared = prepare_request(
        &codec,
        model.spec().dimension,
        request,
        &id,
        true,
        &HashMap::new(),
    )?;
    let output = execute_single(&mut model, prepared)?;
    let result = format_embedding_output(output);
    Ok(
        json!({"response":result,"inference_s":started.elapsed().as_secs_f64(),"load":model.statistics()}),
    )
}

struct EmbeddingFrontend {
    codec: Codec,
    model_id: String,
    max_dimension: usize,
}
struct EmbeddingExecutor {
    model: Model,
}
impl crate::encoder_service::Pipeline for EmbeddingExecutor {
    type Frontend = EmbeddingFrontend;
    type Prepared = PreparedRequest;
    type Output = EmbeddingOutput;

    fn remote_image_urls(frontend: &Self::Frontend, request: &Value) -> Vec<String> {
        if matches!(frontend.codec.mode, EmbeddingMode::TextOnly) {
            return Vec::new();
        }
        let Some(input) = request.get("input") else {
            return Vec::new();
        };
        let inputs = if let Some(arr) = input.as_array() {
            arr.as_slice()
        } else {
            std::slice::from_ref(input)
        };
        if inputs.len() > 128 {
            return Vec::new();
        }
        let mut urls = Vec::new();
        for item in inputs {
            if let Some(images) = item.get("images").and_then(Value::as_array) {
                if images.len() > 8 {
                    continue;
                }
                for url in images.iter().filter_map(Value::as_str) {
                    if url.starts_with("http://") || url.starts_with("https://") {
                        urls.push(url.to_owned());
                    }
                }
            }
        }
        urls
    }

    fn prepare(
        frontend: &Self::Frontend,
        request: Value,
        prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<Self::Prepared> {
        prepare_request(
            &frontend.codec,
            frontend.max_dimension,
            request,
            &frontend.model_id,
            false,
            prefetched,
        )
    }

    fn item_count(prepared: &Self::Prepared) -> usize {
        prepared.items.len()
    }

    fn execute_batch(&mut self, batch: Vec<Self::Prepared>) -> Result<Vec<Result<Self::Output>>> {
        if batch.len() == 1 {
            let req = batch.into_iter().next().expect("single request");
            return Ok(vec![execute_single(&mut self.model, req)]);
        }
        let mut results = Vec::with_capacity(batch.len());
        let mut pending = batch.into_iter().peekable();
        while let Some(first) = pending.next() {
            let dimensions = first.dimensions;
            let mut group = vec![first];
            while pending
                .peek()
                .is_some_and(|next| next.dimensions == dimensions)
            {
                group.push(pending.next().unwrap());
            }
            if group.len() == 1 {
                results.push(execute_single(&mut self.model, group.pop().unwrap()));
                continue;
            }
            let flat_inputs: Vec<_> = group
                .iter()
                .flat_map(|req| {
                    req.items
                        .iter()
                        .map(|p| (p.tokens.as_slice(), p.images.as_slice(), p.index.as_slice()))
                })
                .collect();
            match self.model.embed_many(&flat_inputs, dimensions) {
                Ok(vectors) => {
                    let mut iter = vectors.into_iter();
                    for req in group {
                        let count = req.items.len();
                        let tokens: usize = req.items.iter().map(|p| p.tokens.len()).sum();
                        let slice: Vec<_> = iter.by_ref().take(count).collect();
                        results.push(Ok(EmbeddingOutput {
                            vectors: slice,
                            tokens,
                            base64: req.base64,
                            model_id: req.model_id,
                        }));
                    }
                }
                Err(_) => {
                    // Isolate failures per request when a coalesced batch errors.
                    for req in group {
                        results.push(execute_single(&mut self.model, req));
                    }
                }
            }
        }
        Ok(results)
    }

    fn format_response(output: Self::Output) -> Value {
        format_embedding_output(output)
    }

    fn health_metadata(frontend: &Self::Frontend) -> Value {
        let (family, modalities, images) = match &frontend.codec.mode {
            EmbeddingMode::Wemm { .. } => ("wemm", json!(["text", "image"]), true),
            EmbeddingMode::Nemotron { .. } => ("nemotron", json!(["text", "image"]), true),
            EmbeddingMode::TextOnly => ("qwen3", json!(["text"]), false),
        };
        json!({
            "task": "embedding",
            "embedding_family": family,
            "modalities": modalities,
            "images": images,
            "max_context": frontend.codec.context,
            "max_dimension": frontend.max_dimension,
            "dimensions": crate::ui::matryoshka_dimensions(frontend.max_dimension),
        })
    }
}

pub(crate) fn serve(settings: crate::ServerConfig) -> Result<()> {
    crate::encoder_service::serve::<EmbeddingExecutor, _>(
        settings,
        vec!["/v1/embeddings"],
        |settings| {
            let (codec, model) = crate::server::startup::load_parallel(
                || Codec::load(&settings.model_dir),
                || {
                    Model::load(
                        &settings.model_dir,
                        LoadOptions {
                            cuda_graph: settings.cuda_graph,
                            verify_weights: settings.verify_weights,
                            load_workers: settings.load_workers,
                            ..Default::default()
                        },
                    )
                },
            )?;
            if &codec.hashes != model.frontend_assets() {
                return Err("Embedding frontend changed during loading".into());
            }
            let max_dimension = model.spec().dimension;
            Ok((
                EmbeddingFrontend {
                    codec,
                    model_id: settings.model.clone(),
                    max_dimension,
                },
                EmbeddingExecutor { model },
            ))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn png(width: u32, height: u32) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb([255, 255, 255]));
        let mut output = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut output, image::ImageFormat::Png)
            .unwrap();
        output.into_inner()
    }
    #[test]
    fn pixtral_resize_and_channel_patch_order() {
        let image = preprocess(&png(301, 207), 6400).unwrap();
        assert_eq!((image.grid_height, image.grid_width), (16, 22));
        assert_eq!(image.pixels.len(), 16 * 22 * 588);
        for (channel, (mean, std)) in [
            (0.48145466, 0.26862954),
            (0.4578275, 0.261_302_6),
            (0.40821073, 0.275_777_1),
        ]
        .into_iter()
        .enumerate()
        {
            let expected = (1.0 - mean) / std;
            assert!(
                image.pixels[channel * 196..(channel + 1) * 196]
                    .iter()
                    .all(|v| (*v - expected).abs() < 1e-6)
            );
        }
        let resized = preprocess(&png(1600, 400), 6400).unwrap();
        assert_eq!((resized.grid_height, resized.grid_width), (20, 80));
        assert!(preprocess(&png(301, 207), 4).is_err());
    }
    #[test]
    fn image_inputs_enforce_transport_and_shape_limits() {
        assert!(load_image("file:///etc/passwd", false).is_err());
        assert!(load_image("data:text/plain;base64,aGVsbG8=", false).is_err());
        assert!(preprocess(b"invalid", 6400).is_err());
        let data = png(28, 28);
        let uri = format!("data:image/png;base64,{}", STANDARD.encode(&data));
        assert_eq!(load_image(&uri, false).unwrap(), data);
    }

    #[test]
    #[ignore = "Requires the original checkpoint tokenizer; CPU only"]
    fn checkpoint_token_ids_match_transformers_retrieval_template() {
        let root =
            std::path::PathBuf::from(std::env::var_os("ORINFER_REFERENCE_CHECKPOINT").unwrap());
        let codec = Codec {
            tokenizer: Tokenizer::from_file(root.join("tokenizer.json")).unwrap(),
            hashes: BTreeMap::new(),
            context: 32768,
            mode: EmbeddingMode::Nemotron { patches: 6400 },
        };
        let query = codec
            .prepare(&json!("Orin 有多少内存？"), "query", false)
            .unwrap();
        assert_eq!(
            query.tokens,
            [
                5272, 1058, 3247, 1259, 116533, 12379, 18092, 20759, 11000, 1719
            ]
        );
        let literal = codec
            .prepare(&json!("literal [IMG] <s>"), "document", false)
            .unwrap();
        assert!(!literal.tokens.contains(&10));
        assert!(literal.index.iter().all(|&i| i == -1));
        assert!(
            codec
                .prepare(&json!({"images":["unused"]}), "query", false)
                .is_err()
        );
    }

    #[test]
    fn text_only_codec_accepts_token_ids_and_truncates() {
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(
                [
                    ("hello".to_string(), 1u32),
                    ("world".to_string(), 2u32),
                    ("[UNK]".to_string(), 0u32),
                ]
                .into_iter()
                .collect(),
            )
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let codec = Codec {
            tokenizer: Tokenizer::new(model.clone()),
            hashes: BTreeMap::new(),
            context: 8,
            mode: EmbeddingMode::TextOnly,
        };
        let req = prepare_request(
            &codec,
            4096,
            json!({"model": "clm", "input": [10, 20, 30, 40], "truncate_prompt_tokens": 3}),
            "clm",
            false,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(req.items.len(), 1);
        assert_eq!(req.items[0].tokens, vec![10, 20, 30]);
        assert_eq!(req.items[0].index, vec![-1, -1, -1]);

        let batch = prepare_request(
            &codec,
            4096,
            json!({"model": "clm", "input": [[1, 2], [2, 1]]}),
            "clm",
            false,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(batch.items.len(), 2);
        assert_eq!(batch.items[0].tokens, vec![1, 2]);
        assert_eq!(batch.items[1].tokens, vec![2, 1]);

        assert!(
            prepare_request(
                &codec,
                4096,
                json!({"model": "clm", "input": {"text": "hello", "images": ["x"]}}),
                "clm",
                false,
                &HashMap::new(),
            )
            .is_err()
        );

        let text_only_frontend = EmbeddingFrontend {
            codec: Codec {
                tokenizer: Tokenizer::new(model.clone()),
                hashes: BTreeMap::new(),
                context: 8,
                mode: EmbeddingMode::TextOnly,
            },
            model_id: "clm".into(),
            max_dimension: 4096,
        };
        let remote_req = json!({"model": "clm", "input": {"text": "hello", "images": ["https://example.com/a.png"]}});
        assert!(
            <EmbeddingExecutor as crate::encoder_service::Pipeline>::remote_image_urls(
                &text_only_frontend,
                &remote_req
            )
            .is_empty()
        );

        let nemotron = Codec {
            tokenizer: Tokenizer::new(model),
            hashes: BTreeMap::new(),
            context: 8,
            mode: EmbeddingMode::Nemotron { patches: 64 },
        };
        assert!(
            prepare_request(
                &nemotron,
                2048,
                json!({"model": "n", "input": "hello", "truncate_prompt_tokens": 3}),
                "n",
                false,
                &HashMap::new(),
            )
            .is_err()
        );
        let nemotron_frontend = EmbeddingFrontend {
            codec: nemotron,
            model_id: "n".into(),
            max_dimension: 2048,
        };
        assert_eq!(
            <EmbeddingExecutor as crate::encoder_service::Pipeline>::remote_image_urls(
                &nemotron_frontend,
                &remote_req
            ),
            vec!["https://example.com/a.png".to_string()]
        );
    }
}
