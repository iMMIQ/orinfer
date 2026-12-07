//! Qwen4 MoE configuration semantics and compiled arithmetic signature.
use crate::artifact::Result;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize)]
pub(crate) struct TextConfig {
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub layer_types: Vec<String>,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
}

impl TextConfig {
    pub fn qkv(&self) -> usize {
        (2 * self.linear_num_key_heads + self.linear_num_value_heads) * self.linear_key_head_dim
    }
    pub fn mixer(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }
    pub fn full_q(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn kv(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn hc_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }
    pub fn ple_layer(&self) -> usize {
        self.ple_layer_ids[0] - 1
    }
    pub fn ple_history(&self) -> usize {
        (self.ple_conv_kernel_size - 1) * self.ngram_size
    }
}

pub(crate) struct Configuration {
    text: TextConfig,
    pub vision_depth: usize,
    pub signature: Value,
}

impl Configuration {
    pub(super) fn text(&self) -> &TextConfig {
        &self.text
    }

    pub fn parse(config: Value) -> Result<Self> {
        if !matches!(
            config["model_type"].as_str(),
            Some("qwen4_moe" | "qwen4_moe_text")
        ) {
            return Err("Unsupported Qwen4 model_type".into());
        }
        let text_value = config.get("text_config").unwrap_or(&config);
        let contract: Value = serde_json::from_str(include_str!(
            "../../../../configs/architecture-contract.json"
        ))
        .map_err(|e| e.to_string())?;
        let family = &contract["families"]["qwen4"];
        for (key, expected) in family["supported_text"]
            .as_object()
            .ok_or("Missing Qwen4 supported_text contract")?
        {
            if &text_value[key] != expected {
                return Err(format!("Unsupported Qwen4 text_config.{key}"));
            }
        }
        for (key, expected) in family["supported_rope"]
            .as_object()
            .ok_or("Missing Qwen4 supported_rope contract")?
        {
            if &text_value["rope_parameters"][key] != expected {
                return Err(format!("Unsupported Qwen4 rope_parameters.{key}"));
            }
        }
        if let Some(vision) = config.get("vision_config").filter(|v| !v.is_null()) {
            for (key, expected) in family["supported_vision"]
                .as_object()
                .ok_or("Missing Qwen4 supported_vision contract")?
            {
                if &vision[key] != expected {
                    return Err(format!("Unsupported Qwen4 vision_config.{key}"));
                }
            }
        }
        let text: TextConfig =
            serde_json::from_value(text_value.clone()).map_err(|e| format!("Text config: {e}"))?;
        if text.ple_layer_ids != [2]
            || text.hc_count != 4
            || text.hc_lowrank != 256
            || text.num_hidden_layers != text.layer_types.len()
            || text.num_experts_per_tok != 8
            || text.linear_conv_kernel_dim != 4
            || text.ple_conv_kernel_size != 4
            || text.ple_embed_dim != text.hidden_size
            || text.ngram_size != 3
            || text.heads_per_ngram != 8
            || text.max_position_embeddings < 4096
            || text.tie_word_embeddings
            || text.indexer_budget != 2048
            || text.indexer_compress_ratio != 4
            || text.indexer_head_dim != 128
            || text.indexer_n_heads != 4
            || text.indexer_kv_heads != 1
        {
            return Err("Unsupported Qwen4 PLE/HC/QSA geometry".into());
        }
        let text_keys = family["text_keys"]
            .as_array()
            .ok_or("Missing Qwen4 architecture signature contract")?;
        let text_signature: serde_json::Map<String, Value> = text_keys
            .iter()
            .filter_map(|k| k.as_str())
            .filter_map(|k| text_value.get(k).map(|v| (k.into(), v.clone())))
            .collect();
        let vision_depth = config["vision_config"]["depth"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0);
        let signature = serde_json::json!({
            "text": text_signature,
            "vision": config.get("vision_config").cloned().unwrap_or(Value::Null),
        });
        Ok(Self {
            text,
            vision_depth,
            signature,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Value {
        let contract: Value = serde_json::from_str(include_str!(
            "../../../../configs/architecture-contract.json"
        ))
        .unwrap();
        let family = &contract["families"]["qwen4"];
        let mut text = family["supported_text"].clone();
        text["rope_parameters"] = family["supported_rope"].clone();
        text["max_position_embeddings"] = serde_json::json!(262144);
        serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": text,
            "vision_config": family["supported_vision"].clone(),
        })
    }

    #[test]
    fn parses_qwen4_35b_contract_and_rejects_mismatches() {
        let cfg = Configuration::parse(sample_config()).unwrap();
        let t = cfg.text();
        assert_eq!(t.qkv(), 8192);
        assert_eq!(t.mixer(), 4096);
        assert_eq!(t.full_q(), 4096);
        assert_eq!(t.kv(), 512);
        assert_eq!(t.hc_width(), 8192);
        assert_eq!(t.ple_layer(), 1);
        assert_eq!(t.ple_history(), 9);
        assert_eq!(cfg.vision_depth, 27);

        let mut bad_type = sample_config();
        bad_type["model_type"] = serde_json::json!("qwen3_5_moe");
        assert!(Configuration::parse(bad_type).is_err());

        let mut bad_tied = sample_config();
        bad_tied["text_config"]["tie_word_embeddings"] = serde_json::json!(true);
        assert!(Configuration::parse(bad_tied).is_err());

        let mut bad_ple = sample_config();
        bad_ple["text_config"]["ple_layer_ids"] = serde_json::json!([3]);
        assert!(Configuration::parse(bad_ple).is_err());
    }
}
