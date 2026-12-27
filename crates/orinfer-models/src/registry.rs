//! Architecture registry and data-driven configuration signature validation.
use crate::{CreateRequest, CreatedPlan, adapter::Adapter, artifact::Result};
use orinfer_model_sdk::{architecture::BatchSegment, packet};
use serde_json::{Value, json};

pub(crate) type Built = (Box<dyn Adapter>, CreatedPlan);

const COMPUTE_POLICY: &str = "int8_quality";

struct StaticAdapter(&'static str);

impl Adapter for StaticAdapter {
    fn batch(&self, _: &[BatchSegment], _: bool) -> Result<packet::BatchPlan> {
        Err(self.0.into())
    }
}

fn check_contract_object(actual: &Value, expected: &Value, label: &str) -> Result<()> {
    let Some(map) = expected.as_object() else {
        return Ok(());
    };
    for (key, want) in map {
        if &actual[key] != want {
            return Err(format!("Unsupported {label}.{key}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_config_signature(
    architecture: &str,
    config: &Value,
    expected: &Value,
    has_vision: bool,
) -> Result<()> {
    match architecture {
        "nemotron_embed" | "qwen3_embed" | "qwen3_reranker" | "qwen35_decision" | "wemm_embed" => {
            let mut actual = config
                .as_object()
                .ok_or_else(|| format!("Invalid {architecture} config"))?
                .clone();
            actual.remove("quantization_config");
            if Value::Object(actual) != *expected {
                return Err(format!("{architecture} configuration signature differs"));
            }
            Ok(())
        }
        "qwen3_5" | "qwen3_asr" | "qwen4" => {
            let contract: Value =
                serde_json::from_str(include_str!("../../../configs/architecture-contract.json"))
                    .map_err(|e| e.to_string())?;
            let family = &contract["families"][architecture];
            let text_value = config.get("text_config").unwrap_or(config);
            check_contract_object(text_value, &family["supported_text"], architecture)?;
            if family["supported_rope"].is_object() {
                check_contract_object(
                    &text_value["rope_parameters"],
                    &family["supported_rope"],
                    architecture,
                )?;
            }
            if has_vision && family["supported_vision"].is_object() {
                check_contract_object(
                    &config["vision_config"],
                    &family["supported_vision"],
                    architecture,
                )?;
            }
            let text_keys = family["text_keys"]
                .as_array()
                .ok_or("Missing architecture signature contract")?;
            let text_signature: serde_json::Map<String, Value> = text_keys
                .iter()
                .filter_map(|k| k.as_str())
                .filter_map(|k| text_value.get(k).map(|v| (k.into(), v.clone())))
                .collect();
            let mut signature = json!({
                "text": text_signature,
                "vision": config.get("vision_config").cloned().unwrap_or(Value::Null),
            });
            if architecture == "qwen3_asr" {
                signature["audio"] = config["audio_config"].clone();
            }
            if signature != *expected {
                return Err(format!("{architecture} configuration signature mismatch"));
            }
            Ok(())
        }
        "flash_next" => {
            let contract: Value =
                serde_json::from_str(include_str!("../../../configs/architecture-contract.json"))
                    .map_err(|e| e.to_string())?;
            let family = &contract["families"]["flash_next"];
            let text = &config["text_config"];
            check_contract_object(text, &family["supported_text"], "flash_next text_config")?;
            check_contract_object(
                &text["rope_parameters"],
                &family["supported_rope"],
                "flash_next RoPE",
            )?;
            if has_vision {
                check_contract_object(
                    &config["vision_config"],
                    &family["supported_vision"],
                    "flash_next vision_config",
                )?;
            }
            let mut signature = json!({
                "text": text,
                "quantization": config["quantization_config"],
            });
            if has_vision {
                signature["vision"] = config["vision_config"].clone();
                signature["image_tokens"] = json!([
                    config["image_token_id"],
                    config["vision_start_token_id"],
                    config["vision_end_token_id"],
                ]);
            }
            if signature != *expected {
                return Err("Flash package arithmetic/checkpoint signature mismatch".into());
            }
            Ok(())
        }
        _ => Err(format!("Unregistered model architecture: {architecture}")),
    }
}

fn create_static(request: CreateRequest, message: &'static str) -> Result<Built> {
    if let Some(spec) = &request.metadata.embedding {
        spec.validate(&request.metadata)?;
    }
    if let Some(spec) = &request.metadata.reranking {
        spec.validate(&request.metadata)?;
    }
    if let Some(spec) = &request.metadata.decision {
        spec.validate(&request.metadata)?;
    }
    Ok((
        Box::new(StaticAdapter(message)),
        CreatedPlan {
            expert_banks: request.expert_banks,
            metadata: request.metadata,
        },
    ))
}

pub(crate) fn create(request: CreateRequest) -> Result<Built> {
    if request.compute_policy != COMPUTE_POLICY {
        return Err(format!(
            "Unsupported compute policy: {}",
            request.compute_policy
        ));
    }
    validate_config_signature(
        &request.architecture,
        &request.config,
        &request.expected_signature,
        request.metadata.vision.is_some(),
    )?;
    match request.architecture.as_str() {
        "nemotron_embed" => create_static(
            request,
            "Embedding requests execute complete bidirectional sequences independently",
        ),
        "qwen3_embed" => create_static(
            request,
            "Qwen3-8B embedding requests execute complete causal sequences independently",
        ),
        "wemm_embed" => create_static(
            request,
            "WeMM multimodal embedding requests execute complete causal sequences independently",
        ),
        "qwen3_reranker" => create_static(
            request,
            "Reranking executes independent complete causal sequences",
        ),
        "qwen35_decision" => create_static(
            request,
            "Decision models execute complete independent readout sequences",
        ),
        "qwen3_5" | "qwen3_asr" | "qwen4" => crate::qwen_rows::create(request),
        "flash_next" => crate::flash_next::create(request),
        other => Err(format!("Unregistered model architecture: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_and_policy_are_validated_as_separate_axes() {
        let qwen_cfg = json!({"model_type":"qwen3_5_text","hidden_size":8,"intermediate_size":16,
            "vocab_size":16,"num_hidden_layers":2,"layer_types":["linear_attention","full_attention"]});
        let sig = json!({
            "text": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "vocab_size": 16,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"]
            },
            "vision": null
        });
        assert!(validate_config_signature("qwen3_5", &qwen_cfg, &sig, false).is_ok());
        assert!(validate_config_signature("unknown", &qwen_cfg, &sig, false).is_err());

        // Checkpoint provenance (quantization_config, dtype) does not invalidate qwen3_5 signature.
        let mut with_provenance = qwen_cfg.clone();
        with_provenance["quantization_config"] = json!({"source": "another checkpoint"});
        with_provenance["dtype"] = json!("float16");
        assert!(validate_config_signature("qwen3_5", &with_provenance, &sig, false).is_ok());

        // Math-affecting parameter change is rejected.
        let mut changed = qwen_cfg;
        changed["rms_norm_eps"] = json!(0.1);
        assert!(validate_config_signature("qwen3_5", &changed, &sig, false).is_err());
    }

    #[test]
    fn encoder_signature_strips_quantization_config() {
        let cfg =
            json!({"model_type": "qwen3", "hidden_size": 1024, "quantization_config": {"a": 1}});
        let expected = json!({"model_type": "qwen3", "hidden_size": 1024});
        assert!(validate_config_signature("qwen3_reranker", &cfg, &expected, false).is_ok());
        assert!(validate_config_signature("nemotron_embed", &cfg, &expected, false).is_ok());
        assert!(validate_config_signature("qwen3_embed", &cfg, &expected, false).is_ok());
        assert!(validate_config_signature("wemm_embed", &cfg, &expected, true).is_ok());
    }
}
