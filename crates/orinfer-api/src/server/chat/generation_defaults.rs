//! Model defaults follow official model cards and clients. Request/deployment
//! values are applied afterwards; model identity never comes from the API alias.
use super::{Options, Result, Value, normalize_top_k};
use std::path::Path;

pub(super) struct Defaults {
    sampling: Options,
    non_thinking: Option<Options>,
    pub thinking: bool,
    max_tokens: usize,
    thinking_max_tokens: Option<usize>,
    max_effort_tokens: Option<usize>,
}

fn apply_sampling_overrides(options: &mut Options, table: &Value) -> Result<()> {
    if let Some(v) = table["temperature"].as_f64() {
        options.temperature = v;
    }
    if let Some(v) = table["top_p"].as_f64() {
        options.top_p = v;
    }
    if let Some(v) = table["top_k"].as_i64() {
        options.top_k = normalize_top_k(v)?;
    }
    if let Some(v) = table["repetition_penalty"].as_f64() {
        options.repetition_penalty = v;
    }
    if let Some(v) = table["presence_penalty"].as_f64() {
        options.presence_penalty = v;
    }
    if let Some(v) = table["frequency_penalty"].as_f64() {
        options.frequency_penalty = v;
    }
    Ok(())
}

impl Defaults {
    pub fn load(directory: &Path, descriptor: &Value, generation: &Value) -> Result<Self> {
        let config: Value = match std::fs::read(directory.join("config.json")) {
            Ok(raw) => serde_json::from_slice(&raw).map_err(|e| e.to_string())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Value::Null,
            Err(e) => return Err(e.to_string()),
        };
        let source = config["quantization_config"]["source"]
            .as_str()
            .or_else(|| descriptor["metadata"]["model"].as_str())
            .or_else(|| config["_name_or_path"].as_str())
            .unwrap_or("")
            .rsplit('/')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let qwen4 = source.starts_with("qwen4-");
        let qwen38 = source.starts_with("qwen3.8-");
        let qwen35 = source == "qwen3.5-4b" || source.starts_with("qwen3.5-4b-");
        let index = source.starts_with("index-translate-");
        let qwen = qwen4 || qwen38 || qwen35;
        let deepseek = descriptor["metadata"]["chat_format"] == "deepseek_v41";
        let mut sampling = Options::default();
        if qwen {
            // Qwen3.8 / Qwen3.5-4B model cards: general-task thinking defaults.
            sampling.top_p = 0.95;
            sampling.top_k = 20;
            sampling.presence_penalty = if qwen35 { 1.5 } else { 0.0 };
        }
        apply_sampling_overrides(&mut sampling, generation)?;
        if index {
            // IndexTeam's translate.py defaults to greedy for all three sizes.
            sampling.temperature = 0.0;
        }
        if deepseek {
            // Match DeepInfer, including checkpoints exported with legacy greedy defaults.
            sampling = Options::default();
        }
        let mut non_thinking = qwen.then(|| Options {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.5,
            ..sampling.clone()
        });
        if generation["do_sample"] == false && !deepseek {
            sampling.temperature = 0.0;
            if let Some(instruct) = &mut non_thinking {
                instruct.temperature = 0.0;
            }
        }
        let mut thinking = qwen;
        let mut max_tokens = if index { 1024 } else { 8192 };
        let mut thinking_max_tokens = deepseek.then_some(65536);
        let mut max_effort_tokens = deepseek.then_some(131072);

        // Optional declarative `metadata.frontend_profile` overrides model-name heuristics.
        if let Some(profile) = descriptor["metadata"]["frontend_profile"].as_object() {
            if let Some(v) = profile.get("thinking").and_then(Value::as_bool) {
                thinking = v;
            }
            if let Some(v) = profile.get("max_tokens").and_then(Value::as_u64)
                && v > 0
            {
                max_tokens = v as usize;
            }
            if let Some(v) = profile.get("thinking_max_tokens").and_then(Value::as_u64)
                && v > 0
            {
                thinking_max_tokens = Some(v as usize);
            }
            if let Some(v) = profile.get("max_effort_tokens").and_then(Value::as_u64)
                && v > 0
            {
                max_effort_tokens = Some(v as usize);
            }
            if let Some(table) = profile.get("sampling") {
                apply_sampling_overrides(&mut sampling, table)?;
            }
            if let Some(table) = profile.get("non_thinking_sampling") {
                let mut opts = non_thinking.clone().unwrap_or_else(|| sampling.clone());
                apply_sampling_overrides(&mut opts, table)?;
                non_thinking = Some(opts);
            }
        }
        sampling.validate()?;
        if let Some(instruct) = &non_thinking {
            instruct.validate()?;
        }
        Ok(Self {
            sampling,
            non_thinking,
            thinking,
            max_tokens,
            thinking_max_tokens,
            max_effort_tokens,
        })
    }

    pub fn max_tokens(&self, thinking: bool, effort: Option<&str>) -> usize {
        if thinking {
            if effort == Some("max")
                && let Some(limit) = self.max_effort_tokens
            {
                return limit;
            }
            if let Some(limit) = self.thinking_max_tokens {
                return limit;
            }
        }
        self.max_tokens
    }

    pub fn sampling(&self, thinking: bool) -> &Options {
        if !thinking && let Some(instruct) = &self.non_thinking {
            instruct
        } else {
            &self.sampling
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn declarative_frontend_profile_overrides_name_heuristics() {
        let dir = std::env::temp_dir().join(format!("orinfer-profile-test-{}", std::process::id()));
        let descriptor = json!({
            "metadata": {
                "model": "custom-model-v1",
                "frontend_profile": {
                    "thinking": true,
                    "max_tokens": 4096,
                    "thinking_max_tokens": 32768,
                    "max_effort_tokens": 65536,
                    "sampling": {"temperature": 0.6, "top_p": 0.9, "top_k": 40},
                    "non_thinking_sampling": {"temperature": 0.2, "top_p": 0.8}
                }
            }
        });
        let defaults = Defaults::load(&dir, &descriptor, &Value::Null).unwrap();
        assert!(defaults.thinking);
        assert_eq!(defaults.max_tokens(false, None), 4096);
        assert_eq!(defaults.max_tokens(true, None), 32768);
        assert_eq!(defaults.max_tokens(true, Some("max")), 65536);
        assert!((defaults.sampling(true).temperature - 0.6).abs() < 1e-9);
        assert_eq!(defaults.sampling(true).top_k, 40);
        assert!((defaults.sampling(false).temperature - 0.2).abs() < 1e-9);
    }
}
