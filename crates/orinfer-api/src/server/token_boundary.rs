//! Preserve template control-token provenance through rendering and encoding.
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use tokenizers::{AddedVocabulary, Tokenizer};
mod cache;
pub(super) use cache::Statistics as CacheStatistics;

type Result<T> = std::result::Result<T, String>;

fn encode_cached_regions(
    cache: &cache::Cache,
    tokenizer: &Tokenizer,
    regions: &[&str],
    controls: &[u32],
    skip_empty_lookup: bool,
) -> Result<Vec<u32>> {
    let mut encoded: Vec<Option<std::sync::Arc<[u32]>>> = regions
        .iter()
        .map(|text| {
            if skip_empty_lookup && text.is_empty() {
                Some(std::sync::Arc::from([] as [u32; 0]))
            } else {
                cache.get(text)
            }
        })
        .collect();
    let missing: Vec<usize> = encoded
        .iter()
        .enumerate()
        .filter_map(|(i, tokens)| tokens.is_none().then_some(i))
        .collect();
    if !missing.is_empty() {
        let multiple_long = missing
            .iter()
            .filter(|&&i| regions[i].len() >= cache::MIN_BYTES)
            .take(2)
            .count()
            > 1;
        let values = if multiple_long {
            tokenizer.encode_batch_fast(
                missing.iter().map(|&i| regions[i]).collect::<Vec<_>>(),
                false,
            )
        } else {
            missing
                .iter()
                .map(|&i| tokenizer.encode_fast(regions[i], false))
                .collect::<std::result::Result<Vec<_>, _>>()
        }
        .map_err(|e| e.to_string())?;
        for (index, value) in missing.into_iter().zip(values) {
            let tokens: std::sync::Arc<[u32]> = value.get_ids().into();
            cache.insert(regions[index], std::sync::Arc::clone(&tokens));
            encoded[index] = Some(tokens);
        }
    }
    let total = encoded
        .iter()
        .map(|r| r.as_ref().unwrap().len())
        .sum::<usize>()
        + controls.len();
    let mut ids = Vec::with_capacity(total);
    for (index, region) in encoded.iter().enumerate() {
        ids.extend_from_slice(region.as_ref().unwrap());
        if let Some(&id) = controls.get(index) {
            ids.push(id);
        }
    }
    if controls.len() > encoded.len() {
        ids.extend_from_slice(&controls[encoded.len()..]);
    }
    Ok(ids)
}

pub(super) struct Boundary {
    plain: Tokenizer,
    tokens: BTreeMap<String, u32>,
    token_ids: HashSet<u32>,
    prefix: String,
    output: BTreeMap<u32, &'static str>,
    cache: cache::Cache,
}

impl Boundary {
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let mut plain = tokenizer.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        plain.with_padding(None);
        plain.with_truncation(None).map_err(|e| e.to_string())?;
        let tokens: BTreeMap<String, u32> = tokenizer
            .get_added_vocabulary()
            .get_vocab()
            .clone()
            .into_iter()
            .collect();
        let token_ids: HashSet<u32> = tokens.values().copied().collect();
        Ok(Self {
            plain,
            cache: cache::Cache::new(64 << 20),
            tokens,
            token_ids,
            prefix: format!("__orinfer_control_{}_", hex::encode(nonce)),
            output: ["<think>", "</think>", "｜DSML｜"]
                .into_iter()
                .filter_map(|text| {
                    tokenizer
                        .get_added_vocabulary()
                        .get_vocab()
                        .get(text)
                        .map(|&id| (id, text))
                })
                .collect(),
        })
    }
    pub fn output_control(&self, id: u32) -> Option<&str> {
        self.output.get(&id).copied()
    }
    pub fn cache_statistics(&self) -> serde_json::Value {
        serde_json::to_value(self.cache.statistics()).unwrap()
    }
    pub(super) fn cache_snapshot(&self) -> cache::Statistics {
        self.cache.statistics()
    }
    pub fn control(&self, spelling: &str) -> Result<String> {
        let id = self
            .tokens
            .get(spelling)
            .ok_or_else(|| format!("Missing template control token: {spelling}"))?;
        Ok(format!("{}{id};", self.prefix))
    }
    /// Replace occurrences of allowed control spellings in already-escaped text
    /// with their private control handles so they encode as special token IDs.
    pub fn preserve_controls<'a>(
        &self,
        text: &'a str,
        spellings: &[&str],
    ) -> Result<std::borrow::Cow<'a, str>> {
        let mut out: Option<String> = None;
        let mut cursor = 0;
        while cursor < text.len() {
            let next = spellings
                .iter()
                .filter(|s| !s.is_empty())
                .filter_map(|&s| text[cursor..].find(s).map(|rel| (cursor + rel, s)))
                .min_by(|(a_pos, a_str), (b_pos, b_str)| {
                    a_pos.cmp(b_pos).then_with(|| b_str.len().cmp(&a_str.len()))
                });
            let Some((pos, spelling)) = next else {
                break;
            };
            let handle = self.control(spelling)?;
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len() + 32));
            buf.push_str(&text[cursor..pos]);
            buf.push_str(&handle);
            cursor = pos + spelling.len();
        }
        Ok(match out {
            Some(mut buf) => {
                buf.push_str(&text[cursor..]);
                std::borrow::Cow::Owned(buf)
            }
            None => std::borrow::Cow::Borrowed(text),
        })
    }
    /// Only checkpoint source literals and server-created delimiters get handles.
    pub fn template(&self, source: &str) -> String {
        let mut source = self.escape(source);
        let mut tokens: Vec<_> = self.tokens.iter().collect();
        tokens.sort_by_key(|(text, _)| std::cmp::Reverse(text.len()));
        for (text, id) in tokens {
            source = source.replace(text, &format!("{}{id};", self.prefix));
        }
        source
    }
    fn escape(&self, text: &str) -> String {
        text.replace(&self.prefix, &format!("{}p;", self.prefix))
    }
    /// Protect even a literal copy of the private rendering handles. This also
    /// covers JSON object keys used in tool schemas and historical arguments.
    pub fn escape_value(&self, value: &mut Value) {
        match value {
            Value::String(text) if text.contains(&self.prefix) => *text = self.escape(text),
            Value::Array(values) => values.iter_mut().for_each(|v| self.escape_value(v)),
            Value::Object(values) if values.keys().any(|k| k.contains(&self.prefix)) => {
                *values = std::mem::take(values)
                    .into_iter()
                    .map(|(key, mut value)| {
                        self.escape_value(&mut value);
                        (self.escape(&key), value)
                    })
                    .collect();
            }
            Value::Object(values) => values.values_mut().for_each(|v| self.escape_value(v)),
            _ => {}
        }
    }
    pub fn encode(&self, rendered: &str) -> Result<Vec<u32>> {
        let mut regions = Vec::new();
        let mut controls = Vec::new();
        let mut plain = String::new();
        let mut rest = rendered;
        while let Some(at) = rest.find(&self.prefix) {
            plain.push_str(&rest[..at]);
            rest = &rest[at + self.prefix.len()..];
            let (handle, tail) = rest
                .split_once(';')
                .ok_or("Incomplete template control handle")?;
            if handle == "p" {
                plain.push_str(&self.prefix);
            } else {
                let id: u32 = handle
                    .parse()
                    .map_err(|_| "Invalid template control handle")?;
                if !self.token_ids.contains(&id) {
                    return Err("Unknown template control handle".into());
                }
                regions.push(std::mem::take(&mut plain));
                controls.push(id);
            }
            rest = tail;
        }
        plain.push_str(rest);
        regions.push(plain);
        // Like Recipe's PromptTokenizer, plain regions are one tokenizer batch
        // without added vocabulary. Controls bypass text tokenization entirely.
        let refs: Vec<&str> = regions.iter().map(String::as_str).collect();
        encode_cached_regions(&self.cache, &self.plain, &refs, &controls, false)
    }
}

/// Bit-exact turn-region tokenization cache for standard chat tokenizers (e.g., Qwen)
/// that split rendered prompts at verified non-overlapping special turn delimiters.
pub(super) struct RegionTokenizer {
    delimiters: Vec<(String, u32)>,
    cache: cache::Cache,
}

impl RegionTokenizer {
    pub fn try_new(tokenizer: &Tokenizer) -> Option<Self> {
        const CANDIDATES: &[&str] = &["<|im_start|>", "<|im_end|>"];
        let decoder = tokenizer.get_added_tokens_decoder();
        let all_spellings: Vec<&str> = decoder.values().map(|t| t.content.as_str()).collect();
        let mut delimiters = Vec::new();
        for &candidate in CANDIDATES {
            let Some((&id, token)) = decoder.iter().find(|(_, token)| token.content == candidate)
            else {
                continue;
            };
            if !token.special || token.lstrip || token.rstrip || token.single_word {
                continue;
            }
            let safe = all_spellings.iter().all(|&other| {
                other == candidate || (!other.contains(candidate) && !candidate.contains(other))
            });
            if safe {
                delimiters.push((candidate.to_owned(), id));
            }
        }
        if delimiters.is_empty() {
            return None;
        }
        Some(Self {
            delimiters,
            cache: cache::Cache::new(64 << 20),
        })
    }

    pub fn cache_statistics(&self) -> serde_json::Value {
        serde_json::to_value(self.cache.statistics()).unwrap()
    }

    pub(super) fn cache_snapshot(&self) -> cache::Statistics {
        self.cache.statistics()
    }

    pub fn encode(&self, tokenizer: &Tokenizer, rendered: &str) -> Result<Vec<u32>> {
        let mut regions = Vec::new();
        let mut controls = Vec::new();
        let mut rest = rendered;
        while !rest.is_empty() {
            let next = self
                .delimiters
                .iter()
                .filter_map(|(delim, id)| {
                    rest.find(delim.as_str()).map(|at| (at, delim.len(), *id))
                })
                .min_by_key(|&(at, _, _)| at);
            let Some((at, len, id)) = next else {
                regions.push(rest);
                break;
            };
            regions.push(&rest[..at]);
            controls.push(id);
            rest = &rest[at + len..];
        }
        encode_cached_regions(&self.cache, tokenizer, &regions, &controls, true)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use tokenizers::{AddedToken, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

    pub fn tokenizer() -> Tokenizer {
        let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort();
        let vocab: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let mut t = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        t.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        t.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        t.add_special_tokens(
            [
                "<｜begin▁of▁sentence｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<｜System｜>",
                "<｜end▁of▁sentence｜>",
                "<think>",
                "</think>",
                "｜DSML｜",
                "<｜deepseek_image｜>",
                "<｜/polygon｜>",
                "<｜polygon｜>",
                "<｜/point｜>",
                "<｜point｜>",
                "<｜/box｜>",
                "<｜box｜>",
                "<｜/ref｜>",
                "<｜ref｜>",
            ]
            .map(|s| AddedToken::from(s, true)),
        )
        .unwrap();
        t
    }
    pub fn codec() -> crate::server::chat::ChatCodec {
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "orinfer-boundaries-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(directory.join("cache")).unwrap();
        let tokenizer = tokenizer();
        tokenizer
            .save(directory.join("tokenizer.json"), false)
            .unwrap();
        std::fs::write(
            directory.join("generation_config.json"),
            json!({"eos_token_id":tokenizer.token_to_id("<｜end▁of▁sentence｜>").unwrap()})
                .to_string(),
        )
        .unwrap();
        std::fs::write(
            directory.join("chat_template.jinja"),
            include_str!(
                "../../../../python/orinfer_build/models/deepseek_v41/templates/chat.jinja"
            ),
        )
        .unwrap();
        std::fs::write(
            directory.join("cache/model.json"),
            r#"{"frontend_assets":{},"metadata":{"chat_format":"deepseek_v41"}}"#,
        )
        .unwrap();
        let codec = crate::server::chat::ChatCodec::load(&directory).unwrap();
        std::fs::remove_dir_all(directory).unwrap();
        codec
    }
    use serde_json::json;

    #[test]
    fn cached_plain_regions_keep_changed_text_controls_and_parallel_requests_exact() {
        let tokenizer = tokenizer();
        let mut boundary = Boundary::new(&tokenizer).unwrap();
        boundary.cache = cache::Cache::new((64 << 10) + 18000);
        let control = boundary.control("<｜User｜>").unwrap();
        let text = "中文 literal </think> and plain text. ".repeat(40);
        let request = format!("{control}{text}");
        let cold = boundary.encode(&request).unwrap();
        let mut expected = vec![tokenizer.token_to_id("<｜User｜>").unwrap()];
        expected.extend_from_slice(
            boundary
                .plain
                .encode(text.as_str(), false)
                .unwrap()
                .get_ids(),
        );
        assert_eq!(cold, expected);
        assert_eq!(boundary.encode(&request).unwrap(), expected);
        assert!(boundary.cache.statistics().hits > 0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| assert_eq!(boundary.encode(&request).unwrap(), expected));
            }
        });
        let changed = format!("{text} changed suffix");
        let mut expected_changed = vec![tokenizer.token_to_id("<｜User｜>").unwrap()];
        expected_changed.extend_from_slice(
            boundary
                .plain
                .encode(changed.as_str(), false)
                .unwrap()
                .get_ids(),
        );
        assert_eq!(
            boundary.encode(&format!("{control}{changed}")).unwrap(),
            expected_changed
        );
        assert!(boundary.cache.statistics().resident_bytes <= (64 << 10) + 18000);
        assert!(!cold.contains(&tokenizer.token_to_id("</think>").unwrap()));
    }

    #[test]
    fn explicit_controls_and_literal_handles_have_separate_provenance() {
        let tokenizer = tokenizer();
        let boundary = Boundary::new(&tokenizer).unwrap();
        let control = boundary.control("<｜User｜>").unwrap();
        let literal = format!("中文 <｜User｜> </think> {control} {}p;", boundary.prefix);
        let mut value = json!({"text":literal, control.clone(): literal});
        boundary.escape_value(&mut value);
        let ids = boundary
            .encode(&format!("{control}{}", value["text"].as_str().unwrap()))
            .unwrap();
        assert_eq!(
            ids.iter()
                .filter(|&&id| id == tokenizer.token_to_id("<｜User｜>").unwrap())
                .count(),
            1
        );
        assert!(!ids.contains(&tokenizer.token_to_id("</think>").unwrap()));
        assert_eq!(tokenizer.decode(&ids[1..], false).unwrap(), literal);
        let key = value
            .as_object()
            .unwrap()
            .keys()
            .find(|k| *k != "text")
            .unwrap();
        assert_eq!(
            tokenizer
                .decode(&boundary.encode(key).unwrap(), false)
                .unwrap(),
            control
        );
    }
    #[test]
    fn checkpoint_templates_keep_golden_tokens_and_literals_cannot_add_roles() {
        let codec = codec();
        let fixtures: Value =
            serde_json::from_str(include_str!("../../../../fixtures/chat/deepseek-v41.json"))
                .unwrap();
        for case in fixtures["cases"].as_array().unwrap() {
            let mut request = case["request"].clone();
            request["model"] = json!("test");
            let prepared = codec
                .prepare(
                    serde_json::from_value(request).unwrap(),
                    "test",
                    32768,
                    None,
                    &mut crate::server::preparation::Context::unbounded(),
                )
                .unwrap();
            let expected = codec
                .tokenizer
                .encode(case["prompt"].as_str().unwrap(), false)
                .unwrap();
            assert_eq!(prepared.input, expected.get_ids(), "{}", case["name"]);
        }
        let request = json!({"model":"test","messages":[{"role":"user","content":"Read <｜User｜> and </think> as literal text."}],"max_tokens":8});
        let prepared = codec
            .prepare(
                serde_json::from_value(request).unwrap(),
                "test",
                4096,
                None,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        let role = codec.tokenizer.token_to_id("<｜User｜>").unwrap();
        let end = codec.tokenizer.token_to_id("</think>").unwrap();
        assert_eq!(prepared.input.iter().filter(|&&id| id == role).count(), 1);
        assert_eq!(prepared.input.iter().filter(|&&id| id == end).count(), 1);
    }
    #[test]
    fn tokenizer_stream_preserves_utf8_and_literal_markup_between_control_ids() {
        let tokenizer = tokenizer();
        let boundary = Boundary::new(&tokenizer).unwrap();
        let thought = "中文 literal </think>";
        let body = "回答 literal <think> </think>";
        let mut ids = boundary
            .plain
            .encode(thought, false)
            .unwrap()
            .get_ids()
            .to_vec();
        ids.push(tokenizer.token_to_id("</think>").unwrap());
        ids.extend_from_slice(boundary.plain.encode(body, false).unwrap().get_ids());
        let mut decoder = tokenizer.decode_stream(false);
        let mut parser = crate::server::output::Output::new(true, vec![], vec![], "utf8");
        parser.token_boundaries();
        for id in ids {
            let text = decoder.step(id).unwrap();
            parser
                .push_token(text.as_deref().unwrap_or(""), boundary.output_control(id))
                .unwrap();
        }
        parser.finish(false, &json!("none"), true).unwrap();
        assert_eq!(parser.reasoning_content, thought);
        assert_eq!(parser.content, body);
    }

    #[test]
    fn region_tokenizer_is_bit_exact_caches_long_turns_and_rejects_unsafe_delimiters() {
        let mut t = tokenizer();
        t.add_special_tokens(["<|im_start|>", "<|im_end|>"].map(|s| AddedToken::from(s, true)))
            .unwrap();
        let region = RegionTokenizer::try_new(&t).expect("qwen delimiters enabled");
        let system = "You are a helpful coding assistant. ".repeat(60);
        let turn1 = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nHello 世界<|im_end|>\n<|im_start|>assistant\n<think>reason</think>Hi!<|im_end|>\n"
        );
        let turn2 =
            format!("{turn1}<|im_start|>user\nFollow up<|im_end|>\n<|im_start|>assistant\n");
        let expected1 = t.encode(turn1.as_str(), false).unwrap().get_ids().to_vec();
        let expected2 = t.encode(turn2.as_str(), false).unwrap().get_ids().to_vec();
        assert_eq!(region.encode(&t, &turn1).unwrap(), expected1);
        assert_eq!(region.encode(&t, &turn2).unwrap(), expected2);
        let stats = region.cache_snapshot();
        assert!(stats.hits >= 1, "expected system turn cache hit: {stats:?}");
        assert!(stats.reused_tokens > 0);

        // Delimiter with lstrip=true must be excluded to preserve bit-exact tokenization.
        let mut unsafe_tok = tokenizer();
        let mut token = AddedToken::from("<|im_start|>", true);
        token.lstrip = true;
        unsafe_tok.add_special_tokens([token]).unwrap();
        assert!(RegionTokenizer::try_new(&unsafe_tok).is_none());
    }

    #[test]
    fn prepare_for_planning_matches_full_prepare_tokens_with_constraints() {
        let codec = codec();
        let req_json = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "Call tool"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "minLength": 1}},
                        "required": ["path"],
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": "required",
            "thinking_token_budget": 16,
            "max_tokens": 64
        });
        let full = codec
            .prepare(
                serde_json::from_value(req_json.clone()).unwrap(),
                "test",
                4096,
                None,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        let (planned_tokens, planned_max) = codec
            .prepare_for_planning(
                serde_json::from_value(req_json).unwrap(),
                "test",
                4096,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        assert_eq!(planned_tokens, full.input);
        assert_eq!(planned_max, full.max_tokens);
    }

    #[test]
    fn boundary_ignores_caller_padding_and_truncation() {
        let base = tokenizer();
        let mut configured = base.clone();
        configured.with_padding(Some(tokenizers::PaddingParams {
            strategy: tokenizers::PaddingStrategy::Fixed(16),
            pad_id: 0,
            ..Default::default()
        }));
        configured
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: 2,
                ..Default::default()
            }))
            .unwrap();
        let expected = Boundary::new(&base).unwrap();
        let actual = Boundary::new(&configured).unwrap();
        let prompt_base = format!(
            "{}one two three four five six{}",
            expected.control("<｜User｜>").unwrap(),
            expected.control("<｜Assistant｜>").unwrap()
        );
        let prompt_cfg = format!(
            "{}one two three four five six{}",
            actual.control("<｜User｜>").unwrap(),
            actual.control("<｜Assistant｜>").unwrap()
        );
        assert_eq!(
            actual.encode(&prompt_cfg).unwrap(),
            expected.encode(&prompt_base).unwrap()
        );
    }

    #[test]
    fn grounding_tokens_are_preserved_only_in_assistant_content_reasoning_and_tool_arguments() {
        let codec = codec();
        let literal_text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜";
        let request = json!({
            "model": "test",
            "enable_thinking": true,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find <｜ref｜>item<｜/ref｜>",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "regions": {"type": "array", "items": {"type": "string"}}
                        }
                    }
                }
            }],
            "messages": [
                {"role": "system", "content": format!("System {literal_text}")},
                {"role": "user", "content": literal_text},
                {
                    "role": "assistant",
                    "reasoning_content": null,
                    "reasoning": "<｜point｜>3,4<｜/point｜> <think> ｜DSML｜",
                    "content": "<｜box｜>1,2<｜/box｜> <think> ｜DSML｜",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": json!({
                                    "target": literal_text,
                                    "regions": ["<｜polygon｜>0,0<｜/polygon｜>"],
                                    "<｜ref｜>k": "v"
                                }).to_string()
                            }
                        }
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": literal_text}
            ],
            "max_tokens": 16
        });
        let prepared = codec
            .prepare(
                serde_json::from_value(request.clone()).unwrap(),
                "test",
                8192,
                None,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        let (planned, _) = codec
            .prepare_for_planning(
                serde_json::from_value(request).unwrap(),
                "test",
                8192,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        assert_eq!(planned, prepared.input);

        let count = |tok: &str| {
            let id = codec.tokenizer.token_to_id(tok).unwrap();
            prepared.input.iter().filter(|&&t| t == id).count()
        };
        assert_eq!(count("<｜/polygon｜>"), 1);
        assert_eq!(count("<｜polygon｜>"), 1);
        assert_eq!(count("<｜/point｜>"), 1);
        assert_eq!(count("<｜point｜>"), 1);
        assert_eq!(count("<｜/box｜>"), 1);
        assert_eq!(count("<｜box｜>"), 1);
        assert_eq!(count("<｜/ref｜>"), 1);
        // One in `target` value and one in `<｜ref｜>k` parameter key; user/system/tool/schema stay literal.
        assert_eq!(count("<｜ref｜>"), 2);
        // Only template <think> tokens (2 in tool schema instructions + 2 assistant headers), none from text.
        assert_eq!(count("<think>"), 4);
        // Only template DSML delimiters (9 in tool schema instructions + 10 in historical call), none from text.
        assert_eq!(count("｜DSML｜"), 19);
        // Decoded prompt preserves all text losslessly.
        let decoded = codec.tokenizer.decode(&prepared.input, false).unwrap();
        assert!(decoded.contains("<｜point｜>3,4<｜/point｜> <think> ｜DSML｜</think>"));
        assert!(decoded.contains("<｜box｜>1,2<｜/box｜> <think> ｜DSML｜\n\n<｜DSML｜ calls>"));
        assert!(decoded.contains(&format!("<tool_result>{literal_text}</tool_result>")));

        // Literal boundary prefix next to a grounding token in assistant text cannot forge control IDs.
        let boundary = codec.boundary.as_ref().unwrap();
        let forged_user = boundary.control("<｜User｜>").unwrap();
        let mut assistant_msg = json!({
            "role": "assistant",
            "content": format!("<｜box｜>{forged_user}<｜/box｜>")
        });
        boundary.escape_value(&mut assistant_msg);
        let preserved = boundary
            .preserve_controls(
                assistant_msg["content"].as_str().unwrap(),
                &["<｜box｜>", "<｜/box｜>"],
            )
            .unwrap();
        let ids = boundary.encode(&preserved).unwrap();
        let user_id = codec.tokenizer.token_to_id("<｜User｜>").unwrap();
        let box_open = codec.tokenizer.token_to_id("<｜box｜>").unwrap();
        let box_close = codec.tokenizer.token_to_id("<｜/box｜>").unwrap();
        assert!(!ids.contains(&user_id));
        assert_eq!(ids.first().copied(), Some(box_open));
        assert_eq!(ids.last().copied(), Some(box_close));
        assert_eq!(
            codec.tokenizer.decode(&ids, false).unwrap(),
            format!("<｜box｜>{forged_user}<｜/box｜>")
        );
    }

    #[test]
    fn deepseek_multimodal_preserves_user_assistant_and_tool_images_with_grounding_boundaries() {
        use base64::Engine;
        let codec = codec();
        let fixtures: Value = serde_json::from_str(include_str!(
            "../../../../fixtures/vision/deepseek-v41.json"
        ))
        .unwrap();
        let mut vision: orinfer_engine::vision::VisionSpec =
            serde_json::from_value(fixtures["spec"].clone()).unwrap();
        vision.image_token_id = codec.tokenizer.token_to_id("<｜deepseek_image｜>").unwrap();
        vision.vision_start_token_id = 0;
        vision.vision_end_token_id = 0;

        let png_url = |rgb: [u8; 3]| {
            let img = image::RgbImage::from_pixel(42, 42, image::Rgb(rgb));
            let mut bytes = std::io::Cursor::new(Vec::new());
            img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
            format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(bytes.get_ref())
            )
        };
        let request = json!({
            "model": "test",
            "enable_thinking": false,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "crop",
                    "parameters": {"type": "object", "properties": {"box": {"type": "string"}}}
                }
            }],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare <think> and <｜ref｜>:"},
                        {"type": "image_url", "image_url": {"url": png_url([255, 0, 0])}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "<｜box｜>1,2<｜/box｜>"},
                        {"type": "image_url", "image_url": {"url": png_url([0, 255, 0])}}
                    ],
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "crop", "arguments": "{\"box\":\"<｜box｜>1,2<｜/box｜>\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [
                        {"type": "text", "text": "cropped <｜ref｜>"},
                        {"type": "image_url", "image_url": {"url": png_url([0, 0, 255])}}
                    ]
                }
            ],
            "max_tokens": 16
        });
        let prepared = codec
            .prepare(
                serde_json::from_value(request).unwrap(),
                "test",
                16384,
                Some(&vision),
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        assert_eq!(prepared.images.len(), 3);
        let expected_image_tokens: usize = prepared
            .images
            .iter()
            .map(|img| vision.feature_count(img).unwrap())
            .sum();
        let img_id = vision.image_token_id;
        assert_eq!(
            prepared.input.iter().filter(|&&id| id == img_id).count(),
            expected_image_tokens
        );
        let box_open = codec.tokenizer.token_to_id("<｜box｜>").unwrap();
        let box_close = codec.tokenizer.token_to_id("<｜/box｜>").unwrap();
        let ref_open = codec.tokenizer.token_to_id("<｜ref｜>").unwrap();
        // Assistant content + assistant tool argument both preserve <｜box｜>/<｜/box｜>;
        // user and tool <｜ref｜> stay literal.
        assert_eq!(
            prepared.input.iter().filter(|&&id| id == box_open).count(),
            2
        );
        assert_eq!(
            prepared.input.iter().filter(|&&id| id == box_close).count(),
            2
        );
        assert!(!prepared.input.contains(&ref_open));
    }

    #[test]
    fn grounding_tokens_roundtrip_through_stream_decoder_and_parallel_dsml_output() {
        let codec = codec();
        let boundary = codec.boundary.as_ref().unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "locate",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "poly": {"type": "array", "items": {"type": "string"}}
                    }
                }
            }
        })];
        let id = |tok: &str| codec.tokenizer.token_to_id(tok).unwrap();
        let mut output_ids = Vec::new();
        let push_plain = |out: &mut Vec<u32>, s: &str| {
            out.extend_from_slice(boundary.plain.encode(s, false).unwrap().get_ids());
        };
        push_plain(&mut output_ids, "Check ");
        output_ids.push(id("<｜point｜>"));
        push_plain(&mut output_ids, "3,4");
        output_ids.push(id("<｜/point｜>"));
        output_ids.push(id("</think>"));
        push_plain(&mut output_ids, "Found ");
        output_ids.push(id("<｜box｜>"));
        push_plain(&mut output_ids, "1,2");
        output_ids.push(id("<｜/box｜>"));
        push_plain(&mut output_ids, "\n\n<");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " calls>\n<");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " invoke name=\"locate\">\n<");
        output_ids.push(id("｜DSML｜"));
        push_plain(
            &mut output_ids,
            " parameter name=\"label\" string=\"true\">",
        );
        output_ids.push(id("<｜ref｜>"));
        push_plain(&mut output_ids, "cat");
        output_ids.push(id("<｜/ref｜>"));
        push_plain(&mut output_ids, "</");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " parameter>\n</");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " invoke>\n<");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " invoke name=\"locate\">\n<");
        output_ids.push(id("｜DSML｜"));
        push_plain(
            &mut output_ids,
            " parameter name=\"poly\" string=\"false\">[\"",
        );
        output_ids.push(id("<｜polygon｜>"));
        push_plain(&mut output_ids, "0,0");
        output_ids.push(id("<｜/polygon｜>"));
        push_plain(&mut output_ids, "\"]</");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " parameter>\n</");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " invoke>\n</");
        output_ids.push(id("｜DSML｜"));
        push_plain(&mut output_ids, " calls>");

        let mut decoder = codec.tokenizer.decode_stream(false);
        let mut parser = crate::server::output::Output::new(true, tools.clone(), vec![], "rt");
        parser.tool_format(crate::server::output::ToolFormat::DeepSeekV41);
        parser.token_boundaries();
        for token in output_ids {
            let text = decoder.step(token).unwrap();
            parser
                .push_token(
                    text.as_deref().unwrap_or(""),
                    boundary.output_control(token),
                )
                .unwrap();
        }
        parser.finish(false, &json!("auto"), true).unwrap();
        assert_eq!(parser.finish_reason(false), "tool_calls");
        assert_eq!(parser.reasoning_content, "Check <｜point｜>3,4<｜/point｜>");
        assert_eq!(parser.content, "Found <｜box｜>1,2<｜/box｜>");
        assert_eq!(parser.calls.len(), 2);

        let assistant_msg = parser.message();
        let next_request = json!({
            "model": "test",
            "enable_thinking": true,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Locate objects"},
                assistant_msg,
                {"role": "tool", "tool_call_id": parser.calls[1]["id"], "content": "poly ok"},
                {"role": "tool", "tool_call_id": parser.calls[0]["id"], "content": "cat ok"}
            ],
            "max_tokens": 16
        });
        let prepared = codec
            .prepare(
                serde_json::from_value(next_request).unwrap(),
                "test",
                8192,
                None,
                &mut crate::server::preparation::Context::unbounded(),
            )
            .unwrap();
        for tok in [
            "<｜/polygon｜>",
            "<｜polygon｜>",
            "<｜/point｜>",
            "<｜point｜>",
            "<｜/box｜>",
            "<｜box｜>",
            "<｜/ref｜>",
            "<｜ref｜>",
        ] {
            let tid = id(tok);
            assert_eq!(
                prepared.input.iter().filter(|&&t| t == tid).count(),
                1,
                "expected {tok} preserved once on roundtrip"
            );
        }
    }

    #[test]
    fn deepseek_prefix_hints_cover_system_latest_assistant_and_non_preserved_thinking() {
        let codec = codec();
        let user_id = codec.tokenizer.token_to_id("<｜User｜>").unwrap();
        let eos_id = codec
            .tokenizer
            .token_to_id("<｜end▁of▁sentence｜>")
            .unwrap();
        let think_id = codec.tokenizer.token_to_id("<think>").unwrap();
        let prep = |body: serde_json::Value| {
            codec
                .prepare(
                    serde_json::from_value(body).unwrap(),
                    "test",
                    8192,
                    None,
                    &mut crate::server::preparation::Context::unbounded(),
                )
                .unwrap()
        };

        // 1. First turn with explicit system prompt hints exact `<｜User｜>` boundary.
        let sys_only = prep(json!({
            "model": "test",
            "enable_thinking": false,
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Hello"}
            ],
            "max_tokens": 16
        }));
        let sys_end = sys_only.input.iter().position(|&id| id == user_id).unwrap();
        assert_eq!(sys_only.prefix_hints, vec![sys_end]);

        // 2. First turn with tools (and no explicit system message) hints end of tool catalog.
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }
            }
        })];
        let tools_first = prep(json!({
            "model": "test",
            "enable_thinking": true,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Open README"}
            ],
            "max_tokens": 16
        }));
        let tools_end = tools_first
            .input
            .iter()
            .position(|&id| id == user_id)
            .unwrap();
        // With tools, `preserve_thinking` defaults to true so no pre-`<think>` hint is added.
        assert_eq!(tools_first.prefix_hints, vec![tools_end]);

        // 3. Multi-turn with tools hints BOTH system+tools boundary AND latest assistant EOS
        // (not the stale second-to-last assistant turn).
        let multi_tools = prep(json!({
            "model": "test",
            "enable_thinking": true,
            "tools": tools,
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "reasoning_content": "r1", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2"},
                {"role": "assistant", "reasoning_content": "r2", "content": "Reply 2"},
                {"role": "user", "content": "Turn 3"}
            ],
            "max_tokens": 16
        }));
        let first_user = multi_tools
            .input
            .iter()
            .position(|&id| id == user_id)
            .unwrap();
        let eos_positions: Vec<_> = multi_tools
            .input
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == eos_id)
            .map(|(i, _)| i + 1)
            .collect();
        assert_eq!(eos_positions.len(), 2);
        assert_eq!(
            multi_tools.prefix_hints,
            vec![first_user, *eos_positions.last().unwrap()]
        );

        // 4. Thinking without tools (`preserve_thinking=false` default) hints pre-`<think>`
        // so turn N+1 (which replaces historical `<think>` with `</think>`) hits turn N's prompt.
        let turn1 = prep(json!({
            "model": "test",
            "enable_thinking": true,
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Question one"}
            ],
            "max_tokens": 16
        }));
        let t1_sys = turn1.input.iter().position(|&id| id == user_id).unwrap();
        let t1_think = turn1.input.iter().rposition(|&id| id == think_id).unwrap();
        assert_eq!(turn1.prefix_hints, vec![t1_sys, t1_think]);

        let turn2 = prep(json!({
            "model": "test",
            "enable_thinking": true,
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Question one"},
                {"role": "assistant", "reasoning_content": "thought", "content": "Answer one"},
                {"role": "user", "content": "Question two"}
            ],
            "max_tokens": 16
        }));
        assert!(
            turn2.input.starts_with(&turn1.input[..t1_think]),
            "turn 2 must match turn 1 up to the pre-<think> hint"
        );
        assert!(!turn2.input.starts_with(&turn1.input));
    }
}
