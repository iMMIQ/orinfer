use minijinja::{Environment, context, value::Serde};
use orinfer_engine::sampling::Options;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};
use tokenizers::Tokenizer;
mod deepseek;
#[cfg(test)]
mod defaults_test;
mod dialect;
mod generation_defaults;
mod template_options;
use super::output::ToolFormat;
pub(super) use template_options::{BUDGET_FIELDS, THINKING_FIELDS};
#[cfg(test)]
mod tool_generation_test;

fn nullable_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

type Result<T> = std::result::Result<T, String>;

fn normalize_top_k(value: i64) -> Result<usize> {
    match value {
        -1 | 0 => Ok(0),
        1..=2_147_483_647 => Ok(value as usize),
        _ => Err("top_k: Expected -1 or 0 (disabled), or 1..=2147483647".into()),
    }
}

#[cfg(test)]
mod mtp_fixture_export {
    use super::*;
    #[test]
    #[ignore = "Offline export of native chat-template code fixtures for the GPU MTP test"]
    fn export_mtp_chat_fixture() {
        let source = std::env::var("ORINFER_MTP_FIXTURE_SPEC").unwrap();
        let raw: Value = serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
        let codec = ChatCodec::load(Path::new(raw["tokenizer"].as_str().unwrap())).unwrap();
        let descriptor: Value = serde_json::from_slice(
            &std::fs::read(Path::new(raw["model"].as_str().unwrap()).join("cache/model.json"))
                .unwrap(),
        )
        .unwrap();
        let vision: Option<orinfer_engine::vision::VisionSpec> =
            serde_json::from_value(descriptor["metadata"]["vision"].clone()).unwrap();
        let mut cases = vec![];
        for case in raw["cases"].as_array().unwrap() {
            let request: ChatRequest = serde_json::from_value(case["request"].clone()).unwrap();
            let model = request.model.clone();
            let prepared = codec
                .prepare(
                    request,
                    &model,
                    descriptor["metadata"]["max_context"].as_u64().unwrap() as usize,
                    vision.as_ref(),
                    &mut crate::server::preparation::Context::unbounded(),
                )
                .unwrap();
            cases.push(json!({"id":case["id"],"input_tokens":prepared.input,
                "max_new_tokens":prepared.max_tokens,"sampling":prepared.sampling,
                "images":prepared.images,"audios":prepared.audios,"stop_after":case["stop_after"]}));
        }
        let fixture = json!({"model":raw["model"],"output":raw["result"],
            "cases":cases,"eos":codec.eos,"repetitions":raw["repetitions"],
            "cuda_graph":raw.get("cuda_graph").cloned().unwrap_or(json!("decode_only"))});
        let output = Path::new(raw["fixture"].as_str().unwrap());
        assert!(!output.exists());
        std::fs::write(output, serde_json::to_vec_pretty(&fixture).unwrap()).unwrap();
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
    #[serde(default)]
    include_obfuscation: bool,
}

impl StreamOptions {
    fn optional<'de, D>(deserializer: D) -> std::result::Result<Option<Self>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Option::<serde_json::Map<String, Value>>::deserialize(deserializer)?
            .map(|map| serde_json::from_value(Value::Object(map)).map_err(serde::de::Error::custom))
            .transpose()
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default, deserialize_with = "nullable_default")]
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub seed: Option<i64>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default, deserialize_with = "nullable_default")]
    pub stream: bool,
    #[serde(default, deserialize_with = "StreamOptions::optional")]
    pub(super) stream_options: Option<StreamOptions>,
    pub stop: Option<Value>,
    pub n: Option<usize>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub logit_bias: Option<std::collections::BTreeMap<u32, f64>>,
    pub response_format: Option<Value>,
    pub enable_thinking: Option<bool>,
    #[serde(default, deserialize_with = "nullable_default")]
    pub chat_template_kwargs: serde_json::Map<String, Value>,
    pub asr_language: Option<String>,
    #[serde(default)]
    pub image_processing: super::image::ImageProcessing,
    pub reasoning_effort: Option<String>,
    pub thinking_token_budget: Option<usize>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_retention: Option<String>,
    pub user: Option<String>,
    pub store: Option<bool>,
    pub metadata: Option<std::collections::BTreeMap<String, String>>,
    pub safety_identifier: Option<String>,
    pub service_tier: Option<String>,
}

pub struct Prepared {
    pub tool_format: ToolFormat,
    pub input: Vec<u32>,
    pub prefix_hints: Vec<usize>,
    pub images: Vec<orinfer_engine::vision::ImageInput>,
    pub audios: Vec<orinfer_engine::audio::AudioInput>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    pub sampling: Options,
    pub tools: Vec<Value>,
    pub tool_schemas: Option<super::output::CompiledSchemas>,
    pub tool_choice: Value,
    pub parallel: bool,
    pub stops: Vec<String>,
    pub thinking: bool,
    pub structured: bool,
    pub constrained_tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub constraint: Option<Box<dyn orinfer_engine::sampling::Constraint>>,
}

pub struct ChatCodec {
    pub boundary: Option<super::token_boundary::Boundary>,
    region_tokenizer: Option<super::token_boundary::RegionTokenizer>,
    dialect: &'static dyn dialect::Dialect,
    pub tool_format: ToolFormat,
    pub tools_supported: bool,
    pub audio: Option<orinfer_engine::audio::AudioSpec>,
    pub tokenizer: Tokenizer,
    pub asset_hashes: std::collections::BTreeMap<String, String>,
    template: Environment<'static>,
    qwen4_effort: bool,
    preserves_historical_thinking: bool,
    pub eos: BTreeSet<u32>,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
    pub newline_id: Option<u32>,
    defaults: generation_defaults::Defaults,
    pub grammar: super::grammar::Factory,
}
impl ChatCodec {
    #[cfg(test)]
    pub fn load(directory: &Path) -> Result<Self> {
        let descriptor = match std::fs::read(directory.join("cache/model.json")) {
            Ok(raw) => Some(serde_json::from_slice(&raw).map_err(|e| e.to_string())?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        Self::load_with_descriptor(directory, descriptor)
    }

    pub fn load_with_descriptor(directory: &Path, descriptor: Option<Value>) -> Result<Self> {
        let mut assets = std::collections::BTreeMap::new();
        // These are deployment identities, verified by validate-model before serving.
        // Standalone tokenizer fixtures need no deployment descriptor.
        let descriptor = descriptor.unwrap_or(Value::Null);
        let asset_hashes = if descriptor.is_null() {
            Default::default()
        } else {
            serde_json::from_value(descriptor["frontend_assets"].clone())
                .map_err(|e| e.to_string())?
        };
        for name in [
            "tokenizer.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            let bytes = std::fs::read(directory.join(name)).map_err(|e| e.to_string())?;
            assets.insert(name, bytes);
        }
        let mut tokenizer =
            Tokenizer::from_bytes(&assets["tokenizer.json"]).map_err(|e| e.to_string())?;
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        let template = String::from_utf8(assets.remove("chat_template.jinja").unwrap())
            .map_err(|e| e.to_string())?;
        let generation: Value =
            serde_json::from_slice(&assets["generation_config.json"]).map_err(|e| e.to_string())?;
        let ids = &generation["eos_token_id"];
        let eos: BTreeSet<u32> = if let Some(id) = ids.as_u64() {
            [u32::try_from(id).map_err(|e| e.to_string())?]
                .into_iter()
                .collect()
        } else {
            ids.as_array()
                .ok_or("Missing eos_token_id")?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| "Invalid EOS ID".into())
                })
                .collect::<Result<_>>()?
        };
        if eos.is_empty() || eos.iter().any(|id| tokenizer.id_to_token(*id).is_none()) {
            return Err("EOS outside tokenizer vocabulary".into());
        }
        let mut environment = Environment::new();
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // Transformers uses Unicode-preserving JSON with Python separators, not HTML escaping.
        environment.add_filter("tojson", template_json);
        environment.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        let grammar = super::grammar::Factory::new(
            assets.remove("tokenizer.json").unwrap(),
            eos.iter().copied().collect(),
        );
        let audio: Option<orinfer_engine::audio::AudioSpec> = descriptor["metadata"]
            .get("audio")
            .filter(|v| !v.is_null())
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| e.to_string())?;
        let tool_format = match descriptor["metadata"]["chat_format"].as_str() {
            Some("deepseek_v41") => ToolFormat::DeepSeekV41,
            Some(other) => return Err(format!("Unsupported chat format: {other}")),
            None => ToolFormat::Qwen,
        };
        let boundary = (tool_format == ToolFormat::DeepSeekV41)
            .then(|| super::token_boundary::Boundary::new(&tokenizer))
            .transpose()?;
        let template = template
            .replace("{%- generation -%}", "")
            .replace("{%- generation %}", "")
            .replace("{% generation -%}", "")
            .replace("{% generation %}", "")
            .replace("{%- endgeneration -%}", "")
            .replace("{%- endgeneration %}", "")
            .replace("{% endgeneration -%}", "")
            .replace("{% endgeneration %}", "");
        environment
            .add_template_owned(
                "chat",
                boundary
                    .as_ref()
                    .map_or_else(|| template.clone(), |b| b.template(&template)),
            )
            .map_err(|e| e.to_string())?;
        if tool_format == ToolFormat::DeepSeekV41 {
            // Serving prepares the frontend alongside model loading. Share one
            // trie instead of building it on the first constrained request.
            grammar.prepare()?;
        }
        let qwen4_effort = template.contains("('xhigh', 'high', 'low', 'off')");
        let preserves_historical_thinking = tool_format == ToolFormat::Qwen
            && tokenizer.token_to_id("<think>").is_some()
            && Self::probe_historical_thinking(&environment, qwen4_effort);
        let defaults = generation_defaults::Defaults::load(directory, &descriptor, &generation)?;
        let think_start_id = tokenizer.token_to_id("<think>");
        let think_end_id = tokenizer.token_to_id("</think>");
        let newline_id = tokenizer.token_to_id("Ċ");
        let region_tokenizer = boundary
            .is_none()
            .then(|| super::token_boundary::RegionTokenizer::try_new(&tokenizer))
            .flatten();
        let dialect = dialect::for_format(tool_format);
        Ok(Self {
            boundary,
            region_tokenizer,
            dialect,
            tool_format,
            tools_supported: tool_format == ToolFormat::DeepSeekV41
                || descriptor["metadata"]["target"] != "ascend910b",
            audio,
            defaults,
            tokenizer,
            asset_hashes,
            template: environment,
            qwen4_effort,
            preserves_historical_thinking,
            eos,
            think_start_id,
            think_end_id,
            newline_id,
            grammar,
        })
    }
    pub(super) fn tokenization_cache_statistics(&self) -> Option<Value> {
        self.boundary
            .as_ref()
            .map(super::token_boundary::Boundary::cache_statistics)
            .or_else(|| {
                self.region_tokenizer
                    .as_ref()
                    .map(super::token_boundary::RegionTokenizer::cache_statistics)
            })
    }
    pub(super) fn tokenization_cache_snapshot(
        &self,
    ) -> Option<super::token_boundary::CacheStatistics> {
        self.boundary
            .as_ref()
            .map(super::token_boundary::Boundary::cache_snapshot)
            .or_else(|| {
                self.region_tokenizer
                    .as_ref()
                    .map(super::token_boundary::RegionTokenizer::cache_snapshot)
            })
    }
    fn probe_historical_thinking(environment: &Environment<'_>, qwen4_effort: bool) -> bool {
        let messages = json!([
            {"role":"user","content":"a"},
            {"role":"assistant","reasoning_content":"r","content":"b"},
            {"role":"user","content":"c"}
        ]);
        let probe_effort = if qwen4_effort { "high" } else { "medium" };
        environment
            .get_template("chat")
            .and_then(|template| {
                template.render(context! {
                    messages => Serde(&messages), tools => Serde(&[] as &[Value]),
                    add_generation_prompt => false, enable_thinking => true, thinking => true,
                    preserve_thinking => true, reasoning_effort => probe_effort,
                })
            })
            .is_ok_and(|rendered| {
                rendered.split("<think>").skip(1).any(|tail| {
                    tail.split_once("</think>")
                        .is_some_and(|(reasoning, _)| reasoning.trim() == "r")
                })
            })
    }
    fn thinking(&self, request: &ChatRequest) -> bool {
        request.enable_thinking.unwrap_or(
            request
                .reasoning_effort
                .as_ref()
                .map_or(self.defaults.thinking, |s| s != "none" && s != "off"),
        )
    }

    /// Resolve after template aliases and deployment defaults, before admission.
    pub fn max_tokens(&self, request: &ChatRequest) -> usize {
        request
            .max_completion_tokens
            .or(request.max_tokens)
            .unwrap_or_else(|| {
                self.defaults
                    .max_tokens(self.thinking(request), request.reasoning_effort.as_deref())
            })
    }

    pub fn prepare(
        &self,
        request: ChatRequest,
        model: &str,
        context_limit: usize,
        vision: Option<&orinfer_engine::vision::VisionSpec>,
        preparation: &mut super::preparation::Context,
    ) -> Result<Prepared> {
        self.prepare_inner(request, model, context_limit, vision, preparation, true)
    }

    /// Lightweight prompt preparation for offline batch planning: renders and
    /// tokenizes identically to `prepare`, skipping grammar and schema compilation.
    pub fn prepare_for_planning(
        &self,
        request: ChatRequest,
        model: &str,
        context_limit: usize,
        preparation: &mut super::preparation::Context,
    ) -> Result<(Vec<u32>, usize)> {
        let prepared =
            self.prepare_inner(request, model, context_limit, None, preparation, false)?;
        Ok((prepared.input, prepared.max_tokens))
    }

    fn prepare_inner(
        &self,
        mut request: ChatRequest,
        model: &str,
        context_limit: usize,
        vision: Option<&orinfer_engine::vision::VisionSpec>,
        preparation: &mut super::preparation::Context,
        compile_constraints: bool,
    ) -> Result<Prepared> {
        let normalize_started = std::time::Instant::now();
        preparation.checkpoint(0)?;
        request.resolve_template_options()?;
        let preserve_thinking_override = request.template_bool("preserve_thinking")?;
        let validated = self.validate_request_options(&request, model)?;
        let mut max_tokens = validated.max_tokens;
        let sampling = self.resolve_sampling(&mut request, validated.thinking)?;
        let stops = parse_stops(request.stop.take())?;
        let (mut tools, compiled_schemas, choice) = self.resolve_tools(
            std::mem::take(&mut request.tools),
            request.tool_choice.take(),
            compile_constraints,
        )?;
        let (mut messages, images, audios) = self.prepare_messages_and_media(
            std::mem::take(&mut request.messages),
            &request.image_processing,
            vision,
            preparation,
        )?;
        let parallel = request.parallel_tool_calls.unwrap_or(true);
        let (grammar, native_tools) = super::grammar::recipe_for_validated(
            self.tool_format,
            validated.schema.as_ref(),
            &tools,
            &choice,
            parallel,
            validated.thinking,
            compile_constraints,
        )?;
        if grammar.is_some() && !stops.is_empty() {
            return Err("stop: Cannot interrupt constrained JSON or tool output".into());
        }
        let has_grammar = grammar.is_some();
        let mut constraint = if compile_constraints {
            grammar
                .map(|g| {
                    self.grammar.compile(
                        g,
                        if validated.schema.is_some() {
                            "response_format"
                        } else {
                            "tools"
                        },
                    )
                })
                .transpose()?
        } else {
            None
        };
        if has_grammar && !native_tools {
            inject_fallback_grammar_instruction(&mut messages, validated.schema.as_ref(), &tools);
        }
        self.dialect.canonicalize_tools(&mut tools);
        self.dialect
            .inject_required_tool_instruction(&mut messages, &choice);
        preparation.checkpoint(0)?;
        let escaped_tools = self.escape_boundary_inputs(
            &mut messages,
            &tools,
            &mut request.chat_template_kwargs,
            !images.is_empty(),
        )?;
        let render_tools = escaped_tools.as_deref().unwrap_or(&tools);
        let (messages, tool_schemas) =
            self.dialect
                .prepare_template_inputs(messages, render_tools, self.boundary.as_ref())?;
        let preserve_thinking = preserve_thinking_override
            .unwrap_or_else(|| self.dialect.default_preserve_thinking(!tools.is_empty()));
        let input = self.render_and_tokenize(
            &messages,
            render_tools,
            &tool_schemas,
            &request,
            &validated,
            preserve_thinking,
            !native_tools && has_grammar && !tools.is_empty(),
            &images,
            &audios,
            vision,
            context_limit,
            normalize_started,
            preparation,
        )?;
        if !validated.explicit_limit {
            max_tokens = max_tokens.min(context_limit.saturating_sub(input.len()));
        }
        if input.is_empty()
            || max_tokens == 0
            || input
                .len()
                .checked_add(max_tokens)
                .is_none_or(|n| n > context_limit)
        {
            return Err(format!(
                "max_completion_tokens: Request exceeds the context window of {context_limit} tokens: {} prompt tokens + {max_tokens} output tokens",
                input.len()
            ));
        }
        validate_cache_hints(&request)?;
        // One local worker needs no affinity routing. Exact token/media identity
        // still governs reuse; retention hints cannot reserve memory or prevent
        // eviction. Neither field changes the prompt or sampling identity.
        let constrained_tools = has_grammar;
        constraint = self.wrap_thinking_budget(
            constraint,
            request.thinking_token_budget,
            validated.thinking,
            max_tokens,
            compile_constraints,
        )?;
        let include_usage = request
            .stream_options
            .as_ref()
            .is_some_and(|v| v.include_usage);
        let prefix_hints =
            self.collect_prefix_hints(&input, &messages, validated.thinking, preserve_thinking);
        let _ = request.user; // Attribution only; it does not alter sampling identity.
        Ok(Prepared {
            tool_format: self.dialect.output_tool_format(
                native_tools,
                has_grammar,
                !tools.is_empty(),
            ),
            input,
            prefix_hints,
            images,
            audios,
            max_tokens,
            ignore_eos: request.ignore_eos,
            sampling,
            tools,
            tool_schemas: compiled_schemas,
            tool_choice: choice,
            parallel,
            stops,
            thinking: validated.thinking,
            structured: validated.schema.is_some(),
            constrained_tools,
            stream: request.stream,
            include_usage,
            constraint,
        })
    }

    fn validate_request_options(
        &self,
        request: &ChatRequest,
        model: &str,
    ) -> Result<ValidatedRequest> {
        if request.model != model {
            return Err(format!(
                "model: Unknown model {}; expected {model}",
                request.model
            ));
        }
        if request.n.is_some_and(|n| n != 1) {
            return Err("n: Only n=1 is supported".into());
        }
        if request.top_logprobs.is_some() && request.logprobs != Some(true) {
            return Err("top_logprobs: Requires logprobs=true".into());
        }
        if request.store == Some(true) {
            return Err("store: Stored completions are unsupported; use false".into());
        }
        if request
            .service_tier
            .as_deref()
            .is_some_and(|t| !["auto", "default"].contains(&t))
        {
            return Err("service_tier: Only auto/default are available locally".into());
        }
        if request.metadata.as_ref().is_some_and(|m| {
            m.len() > 16
                || m.iter()
                    .any(|(k, v)| k.chars().count() > 64 || v.chars().count() > 512)
        }) {
            return Err(
                "metadata: At most 16 entries; keys <=64 and values <=512 characters".into(),
            );
        }
        if request
            .safety_identifier
            .as_ref()
            .is_some_and(|s| s.chars().count() > 128)
        {
            return Err("safety_identifier: At most 128 characters".into());
        }
        if let Some(options) = &request.stream_options {
            if !request.stream {
                return Err("stream_options: Requires stream=true".into());
            }
            if options.include_obfuscation {
                return Err("stream_options.include_obfuscation: Only false is supported".into());
            }
        }
        let schema = super::grammar::output_schema(request.response_format.as_ref())?;
        if request.max_tokens.is_some() && request.max_completion_tokens.is_some() {
            return Err("max_completion_tokens: Specify only one output-token limit".into());
        }
        let explicit_limit =
            request.max_completion_tokens.is_some() || request.max_tokens.is_some();
        let max_tokens = self.max_tokens(request);
        if max_tokens == 0 {
            return Err("max_completion_tokens: Output-token limit must be positive".into());
        }
        if matches!(request.reasoning_effort.as_deref(), Some("none" | "off"))
            && request.enable_thinking == Some(true)
        {
            return Err("enable_thinking: Conflicts with reasoning_effort=none".into());
        }
        let thinking = self.thinking(request);
        let effort = if self.qwen4_effort {
            if !thinking {
                if !matches!(
                    request.reasoning_effort.as_deref(),
                    None | Some("none" | "off")
                ) {
                    return Err("enable_thinking: Conflicts with explicit reasoning_effort".into());
                }
                "off"
            } else {
                match request.reasoning_effort.as_deref() {
                    None | Some("high" | "medium") => "high",
                    Some("xhigh" | "max") => "xhigh",
                    Some("minimal" | "low") => "low",
                    Some("none" | "off") => "off",
                    _ => {
                        return Err(
                            "reasoning_effort: Expected none/off/minimal/low/medium/high/xhigh/max"
                                .into(),
                        );
                    }
                }
            }
        } else {
            match request.reasoning_effort.as_deref() {
                None | Some("high" | "xhigh" | "max") => "xhigh",
                Some("minimal" | "low") => "low",
                Some("medium") => "medium",
                Some("none") => "xhigh",
                _ => {
                    return Err(
                        "reasoning_effort: Expected none/minimal/low/medium/high/xhigh/max".into(),
                    );
                }
            }
        };
        Ok(ValidatedRequest {
            schema,
            explicit_limit,
            max_tokens,
            effort,
            thinking,
        })
    }

    fn resolve_sampling(&self, request: &mut ChatRequest, thinking: bool) -> Result<Options> {
        let sampling_defaults = self.defaults.sampling(thinking);
        let sampling = Options {
            temperature: request.temperature.unwrap_or(sampling_defaults.temperature),
            top_p: request.top_p.unwrap_or(sampling_defaults.top_p),
            top_k: request
                .top_k
                .map(normalize_top_k)
                .transpose()?
                .unwrap_or(sampling_defaults.top_k),
            repetition_penalty: request
                .repetition_penalty
                .unwrap_or(sampling_defaults.repetition_penalty),
            presence_penalty: request
                .presence_penalty
                .unwrap_or(sampling_defaults.presence_penalty),
            frequency_penalty: request
                .frequency_penalty
                .unwrap_or(sampling_defaults.frequency_penalty),
            // Resolve once into Prepared; target, draft, retry and prefix
            // restoration retain this request's sampling identity.
            seed: match request.seed {
                Some(seed) => seed as u64,
                None => {
                    let mut bytes = [0; 8];
                    getrandom::fill(&mut bytes)
                        .map_err(|e| format!("Generate sampling seed: {e}"))?;
                    u64::from_ne_bytes(bytes)
                }
            },
            logit_bias: request.logit_bias.take().unwrap_or_default(),
            top_logprobs: request
                .logprobs
                .unwrap_or(false)
                .then_some(request.top_logprobs.unwrap_or(0)),
        };
        sampling.validate()?;
        for &id in sampling.logit_bias.keys() {
            if self.tokenizer.id_to_token(id).is_none() {
                return Err(format!("logit_bias.{id}: Invalid token"));
            }
        }
        if sampling.top_logprobs.is_some() {
            self.grammar
                .token_bytes(0)
                .map_err(|e| format!("logprobs: {e}"))?;
        }
        Ok(sampling)
    }

    fn resolve_tools(
        &self,
        raw_tools: Vec<Value>,
        tool_choice: Option<Value>,
        compile_constraints: bool,
    ) -> Result<(Vec<Value>, Option<super::output::CompiledSchemas>, Value)> {
        let mut names = BTreeSet::new();
        if raw_tools.len() > 128 {
            return Err("tools: At most 128 functions".into());
        }
        for (index, tool) in raw_tools.iter().enumerate() {
            let function = &tool["function"];
            let name = function["name"].as_str().ok_or("Tool name missing")?;
            if tool["type"] != "function" || !valid_name(name) || !names.insert(name.to_owned()) {
                return Err("Tools need unique, valid function names".into());
            }
            if !function["parameters"].is_null() && !function["parameters"].is_object() {
                return Err(format!(
                    "tools[{index}].function.parameters: Expected JSON schema object"
                ));
            }
            if function
                .get("strict")
                .is_some_and(|s| !s.is_null() && !s.is_boolean())
            {
                return Err(format!("tools[{index}].function.strict: Expected boolean"));
            }
        }
        let compiled_schemas = if !compile_constraints || raw_tools.is_empty() {
            None
        } else {
            Some(self.grammar.compile_tool_schemas(&raw_tools)?)
        };
        let choice = tool_choice.unwrap_or(if raw_tools.is_empty() {
            json!("none")
        } else {
            json!("auto")
        });
        let tools = match choice.as_str() {
            Some("none") => vec![],
            Some("auto") => raw_tools,
            Some("required") if !raw_tools.is_empty() => raw_tools,
            None if choice["type"] == "function" => {
                let name = choice["function"]["name"]
                    .as_str()
                    .ok_or("Forced tool name missing")?;
                if self.dialect.forced_tool_keeps_full_catalog() {
                    if !raw_tools.iter().any(|v| v["function"]["name"] == name) {
                        return Err("Forced tool was not declared".into());
                    }
                    raw_tools
                } else {
                    vec![
                        raw_tools
                            .into_iter()
                            .find(|v| v["function"]["name"] == name)
                            .ok_or("Forced tool was not declared")?,
                    ]
                }
            }
            _ => return Err("Invalid tool_choice".into()),
        };
        Ok((tools, compiled_schemas, choice))
    }

    fn prepare_messages_and_media(
        &self,
        mut raw_messages: Vec<Value>,
        image_processing: &super::image::ImageProcessing,
        vision: Option<&orinfer_engine::vision::VisionSpec>,
        preparation: &mut super::preparation::Context,
    ) -> Result<(
        Vec<Value>,
        Vec<orinfer_engine::vision::ImageInput>,
        Vec<orinfer_engine::audio::AudioInput>,
    )> {
        self.dialect.preprocess_messages(&mut raw_messages)?;
        let (messages_with_audio, audios) =
            super::audio::messages(raw_messages, self.audio.as_ref(), preparation)?;
        let (messages_with_images, images) = super::image::messages_with_options(
            messages_with_audio,
            vision,
            image_processing,
            preparation,
        )?;
        let mut messages = normalize_messages_for(messages_with_images, self.tool_format)?;
        if self.audio.is_some() {
            for message in &mut messages {
                if message["role"] == "user"
                    && message["content"]
                        .as_str()
                        .is_some_and(|s| s.contains("<|audio_pad|>"))
                {
                    message["content"] = json!([{"type":"audio"}]);
                }
            }
        }
        Ok((messages, images, audios))
    }

    fn escape_boundary_inputs(
        &self,
        messages: &mut [Value],
        tools: &[Value],
        kwargs: &mut serde_json::Map<String, Value>,
        has_images: bool,
    ) -> Result<Option<Vec<Value>>> {
        let Some(boundary) = &self.boundary else {
            return Ok(None);
        };
        for message in messages.iter_mut() {
            boundary.escape_value(message);
        }
        let mut cloned = tools.to_vec();
        for tool in &mut cloned {
            boundary.escape_value(tool);
        }
        for value in kwargs.values_mut() {
            boundary.escape_value(value);
        }
        if has_images {
            let marker = boundary.control("<｜deepseek_image｜>")?;
            for message in messages.iter_mut() {
                if let Some(text) = message["content"].as_str() {
                    message["content"] = json!(text.replace("<｜deepseek_image｜>", &marker));
                }
            }
        }
        Ok(Some(cloned))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_and_tokenize(
        &self,
        messages: &[Value],
        render_tools: &[Value],
        tool_schemas: &[String],
        request: &ChatRequest,
        validated: &ValidatedRequest,
        preserve_thinking: bool,
        canonical_tools: bool,
        images: &[orinfer_engine::vision::ImageInput],
        audios: &[orinfer_engine::audio::AudioInput],
        vision: Option<&orinfer_engine::vision::VisionSpec>,
        context_limit: usize,
        normalize_started: std::time::Instant,
        preparation: &mut super::preparation::Context,
    ) -> Result<Vec<u32>> {
        let deepseek_effort = match request.reasoning_effort.as_deref() {
            Some("minimal" | "low") => 50,
            Some("max" | "xhigh") => 100,
            _ => 75,
        };
        let controlled = context! {
            messages => Serde(messages), tools => Serde(render_tools), add_generation_prompt => true,
            enable_thinking => validated.thinking, thinking => validated.thinking,
            reasoning_effort => validated.effort, preserve_thinking => preserve_thinking,
            tool_schemas => Serde(tool_schemas), deepseek_effort => deepseek_effort,
            canonical_tools => canonical_tools,
        };
        preparation.timing.normalize_s += normalize_started.elapsed().as_secs_f64();
        let render_started = std::time::Instant::now();
        let mut rendered = self
            .template
            .get_template("chat")
            .map_err(|e| e.to_string())?
            .render(context! { ..controlled, ..Serde(&request.chat_template_kwargs) })
            .map_err(|e| format!("Chat template: {e}"))?;
        preparation.checkpoint(0)?;
        if let Some(language) = &request.asr_language {
            if self.audio.is_none() {
                return Err("asr_language requires an ASR model".into());
            }
            rendered.push_str(&format!(
                "language {}<asr_text>",
                super::audio::language(language)?
            ));
        }
        preparation.timing.render_s += render_started.elapsed().as_secs_f64();
        let tokenize_started = std::time::Instant::now();
        let input = if let Some(boundary) = &self.boundary {
            boundary.encode(&rendered)?
        } else if let Some(region) = &self.region_tokenizer {
            region.encode(&self.tokenizer, &rendered)?
        } else {
            self.tokenizer
                .encode_fast(rendered, false)
                .map_err(|e| e.to_string())?
                .get_ids()
                .to_vec()
        };
        preparation.timing.tokenize_s += tokenize_started.elapsed().as_secs_f64();
        let input = if let Some(v) = vision {
            v.expand(&input, images, context_limit)?
        } else {
            input
        };
        if let Some(audio) = &self.audio {
            audio.expand(&input, audios, context_limit)
        } else {
            Ok(input)
        }
    }

    fn wrap_thinking_budget(
        &self,
        constraint: Option<Box<dyn orinfer_engine::sampling::Constraint>>,
        budget: Option<usize>,
        thinking: bool,
        max_tokens: usize,
        compile_constraints: bool,
    ) -> Result<Option<Box<dyn orinfer_engine::sampling::Constraint>>> {
        let (true, true, Some(budget)) = (compile_constraints, thinking, budget) else {
            return Ok(constraint);
        };
        if max_tokens < 2 {
            return Err("max_completion_tokens: Thinking budget needs room for </think> and an answer token".into());
        }
        let close = self
            .think_end_id
            .ok_or("thinking_token_budget: Tokenizer has no </think> token")?;
        Ok(Some(Box::new(
            super::thinking::Budget::new(
                constraint,
                budget.min(max_tokens - 2),
                close,
                self.grammar.token_table()?,
                self.eos.iter().copied().collect(),
            )
            .with_token_boundaries(self.boundary.is_some()),
        )))
    }

    fn collect_prefix_hints(
        &self,
        input: &[u32],
        messages: &[Value],
        thinking: bool,
        preserve_thinking: bool,
    ) -> Vec<usize> {
        // Hint at actual template token boundaries; never alter or pad the prompt.
        let ends: Vec<_> = input
            .iter()
            .enumerate()
            .filter(|(_, id)| self.eos.contains(id))
            .map(|(i, _)| i + 1)
            .collect();
        let mut prefix_hints = vec![];
        if messages.first().is_some_and(|m| m["role"] == "system")
            && let Some(&p) = ends.first()
        {
            prefix_hints.push(p);
        }
        if ends.len() >= 2 {
            prefix_hints.push(ends[ends.len() - 2]);
        }
        self.dialect.append_prefix_hints(
            &dialect::PrefixHintInput {
                input,
                ends: &ends,
                thinking,
                preserve_thinking,
                preserves_historical_thinking: self.preserves_historical_thinking,
                think_start_id: self.think_start_id,
                newline_id: self.newline_id,
            },
            &mut prefix_hints,
        );
        prefix_hints.sort_unstable();
        prefix_hints.dedup();
        prefix_hints
    }
}

struct ValidatedRequest {
    schema: Option<Value>,
    explicit_limit: bool,
    max_tokens: usize,
    effort: &'static str,
    thinking: bool,
}

fn parse_stops(stop: Option<Value>) -> Result<Vec<String>> {
    let stops = match stop {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(v)) => v
            .into_iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "stop must contain strings".into())
            })
            .collect::<Result<_>>()?,
        _ => return Err("stop must be a string or array".into()),
    };
    if stops.len() > 4 || stops.iter().any(String::is_empty) {
        return Err("stop allows at most four nonempty strings".into());
    }
    Ok(stops)
}

fn inject_fallback_grammar_instruction(
    messages: &mut Vec<Value>,
    schema: Option<&Value>,
    tools: &[Value],
) {
    let instruction = if tools.is_empty() {
        format!(
            "Return only JSON conforming to this schema: {}",
            schema.unwrap()
        )
    } else {
        "When calling a tool, output <tool_call>{\"name\":\"FUNCTION_NAME\",\"arguments\":{...}}</tool_call>. Use valid JSON inside the tags.".into()
    };
    if messages[0]["role"] == "system" {
        let existing = messages[0]["content"].as_str().unwrap_or("");
        messages[0]["content"] = json!(format!("{instruction}\n\n{existing}"));
    } else {
        messages.insert(0, json!({"role":"system","content":instruction}));
    }
}

fn validate_cache_hints(request: &ChatRequest) -> Result<()> {
    if let Some(key) = &request.prompt_cache_key
        && (key.is_empty() || key.chars().count() > 64)
    {
        return Err("prompt_cache_key: Expected 1–64 characters".into());
    }
    if request
        .prompt_cache_retention
        .as_deref()
        .is_some_and(|v| !["in-memory", "24h"].contains(&v))
    {
        return Err("prompt_cache_retention: Expected in-memory or 24h".into());
    }
    Ok(())
}
struct PythonJsonFormatter;
impl serde_json::ser::Formatter for PythonJsonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            writer.write_all(b", ")?;
        }
        Ok(())
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            writer.write_all(b", ")?;
        }
        Ok(())
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}
fn template_json(
    value: minijinja::Value,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let serialize = || -> std::result::Result<String, serde_json::Error> {
        let mut value = serde_json::to_value(&value)?;
        canonical(&mut value);
        let mut bytes = Vec::new();
        let mut serializer =
            serde_json::Serializer::with_formatter(&mut bytes, PythonJsonFormatter);
        serde::Serialize::serialize(&value, &mut serializer)?;
        // serde_json always writes UTF-8, including unescaped Unicode.
        Ok(String::from_utf8(bytes).expect("JSON serializer produces UTF-8"))
    };
    serialize()
        .map(minijinja::Value::from_safe_string)
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
}
fn canonical(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.sort_keys();
            for value in map.values_mut() {
                canonical(value);
            }
        }
        Value::Array(values) => {
            for value in values {
                canonical(value);
            }
        }
        _ => {}
    }
}
fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn text_content(v: &Value, separator: &str) -> Result<String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|v| {
                if v["type"] == "text" {
                    v["text"]
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| "Text part needs text".into())
                } else {
                    Err("Only text message parts are supported".into())
                }
            })
            .collect::<Result<Vec<_>>>()
            .map(|v| v.join(separator)),
        _ => Err("Invalid message content".into()),
    }
}
#[cfg(test)]
fn normalize_messages(messages: Vec<Value>) -> Result<Vec<Value>> {
    normalize_messages_for(messages, ToolFormat::Qwen)
}
fn normalize_messages_for(mut messages: Vec<Value>, format: ToolFormat) -> Result<Vec<Value>> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let mut pending = BTreeSet::new();
    let mut all_ids = BTreeSet::new();
    let mut user = false;
    let mut dialogue = false;
    for message in &mut messages {
        let role = message["role"]
            .as_str()
            .ok_or("Message role missing")?
            .to_owned();
        if !["system", "developer", "user", "assistant", "tool"].contains(&role.as_str()) {
            return Err("Unsupported message role".into());
        }
        if role == "system" || role == "developer" {
            if dialogue && format != ToolFormat::DeepSeekV41 {
                return Err("System/developer messages must precede the dialogue".into());
            }
            if format != ToolFormat::DeepSeekV41 {
                message["role"] = json!("system");
            }
        } else {
            dialogue = true;
        }
        if role == "user" {
            user = true;
        }
        if role != "tool" && !pending.is_empty() {
            return Err("Missing response for preceding tool call".into());
        }
        message["content"] = json!(text_content(
            &message["content"],
            if format == ToolFormat::DeepSeekV41 {
                "\n\n"
            } else {
                ""
            }
        )?);
        if format == ToolFormat::DeepSeekV41
            && message.get("reasoning_content").is_none()
            && let Some(reasoning) = message.get("reasoning").cloned()
        {
            message["reasoning_content"] = reasoning;
        }
        if role == "tool" {
            let id = message["tool_call_id"]
                .as_str()
                .ok_or("Tool response needs tool_call_id")?;
            if !pending.remove(id) {
                return Err("Unknown or duplicate tool_call_id".into());
            }
        }
        if let Some(calls) = message.get_mut("tool_calls") {
            if role != "assistant" {
                return Err("Only assistant messages can contain tool_calls".into());
            }
            for call in calls.as_array_mut().ok_or("tool_calls must be an array")? {
                let id = call["id"].as_str().ok_or("Tool call needs id")?.to_owned();
                if id.is_empty() || !all_ids.insert(id.clone()) {
                    return Err("Duplicate/empty tool call id".into());
                }
                if call["type"] != "function"
                    || !call["function"]["name"].as_str().is_some_and(valid_name)
                {
                    return Err("Invalid assistant tool call".into());
                }
                let arguments = call["function"]["arguments"]
                    .as_str()
                    .ok_or("Tool arguments must be a JSON string")?;
                // Preserve failed/truncated calls for client error recovery. The
                // native template requires a parameter map, so retain raw input
                // under an explicit marker instead of guessing missing values.
                let raw = serde_json::from_str::<Value>(arguments);
                let raw = if format == ToolFormat::DeepSeekV41 {
                    raw.and_then(|v| {
                        if let Some(s) = v.as_str() {
                            serde_json::from_str(s)
                        } else {
                            Ok(v)
                        }
                    })
                } else {
                    raw
                };
                let parsed = match raw {
                    Ok(value) if value.is_object() => value,
                    _ if format == ToolFormat::DeepSeekV41 => json!({"arguments":arguments}),
                    _ => json!({"__orinfer_raw_arguments":arguments}),
                };
                call["function"]["arguments"] = parsed;
                pending.insert(id);
            }
        }
    }
    if !pending.is_empty() || !user {
        return Err("Need a user query and responses to all tool calls".into());
    }
    let mut normalized: Vec<Value> = vec![];
    for message in messages {
        if format != ToolFormat::DeepSeekV41
            && message["role"] == "system"
            && normalized.first().is_some_and(|m| m["role"] == "system")
        {
            let current = normalized[0]["content"].as_str().unwrap_or("");
            normalized[0]["content"] = json!(format!(
                "{current}\n\n{}",
                message["content"].as_str().unwrap_or("")
            ));
        } else {
            normalized.push(message);
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests;
