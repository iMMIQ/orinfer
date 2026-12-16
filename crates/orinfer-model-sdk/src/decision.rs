//! Independent complete-sequence decision readout (d3-code-readout-v1).
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub program: String,
    pub length: String,
    pub output: String,
    pub classes: usize,
    pub codes: Vec<String>,
    pub temperature: f64,
    pub attention_mode: String,
}

impl Spec {
    pub fn validate(&self, m: &crate::model::Manifest) -> crate::artifact::Result<()> {
        use crate::artifact::{Access, Dtype};
        let unique_codes: BTreeSet<&str> = self.codes.iter().map(String::as_str).collect();
        if !(2..=255).contains(&self.classes)
            || self.codes.len() != self.classes
            || unique_codes.len() != self.classes
            || self.codes.iter().any(String::is_empty)
            || !self.temperature.is_finite()
            || self.temperature <= 0.0
            || !matches!(
                self.attention_mode.as_str(),
                "causal" | "noncausal_full_attention"
            )
            || m.kv_cache.is_some()
            || m.mtp.is_some()
            || m.audio.is_some()
            || m.embedding.is_some()
            || m.reranking.is_some()
            || m.programs.get(&self.program).is_none_or(Vec::is_empty)
        {
            return Err("Invalid independent decision contract".into());
        }
        for (name, dtype, shape) in [
            (&self.output, Dtype::F32, vec![self.classes]),
            (&self.length, Dtype::I32, vec![1]),
        ] {
            let buffer = m
                .buffers
                .iter()
                .find(|b| b.name == *name)
                .ok_or("Missing decision buffer")?;
            if buffer.dtype != dtype
                || buffer.shape != shape
                || buffer.access == Access::Read
                || buffer.data.is_some()
            {
                return Err(format!("Invalid decision buffer {name}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    fn manifest() -> crate::model::Manifest {
        let buffers: Vec<_> = [
            ("Input", "i32", vec![512]),
            ("Control", "i32", vec![1]),
            ("SeqLength", "i32", vec![1]),
            ("DecisionLogits", "f32", vec![3]),
        ]
        .into_iter()
        .map(|(name, dtype, shape)| {
            json!({
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "layout": "native_contiguous",
                "alignment": 256,
                "access": "read_write"
            })
        })
        .collect();
        serde_json::from_value(json!({
            "schema_version": 2,
            "target": "sm_87",
            "model": "decision-test",
            "chunk_tokens": 512,
            "max_context": 512,
            "vocab": 16,
            "toolchain": {"test": "1"},
            "buffers": buffers,
            "reset_buffers": [],
            "input": "Input",
            "token": "Control",
            "status": "Control",
            "position": "Control",
            "logits": "DecisionLogits",
            "weight_bytes": 0,
            "weight_parameters": 1,
            "weight_scope": "test",
            "programs": {
                "decision": [{"kind": "zero", "destination": "DecisionLogits", "bytes": 12}]
            },
            "decision": {
                "program": "decision",
                "length": "SeqLength",
                "output": "DecisionLogits",
                "classes": 3,
                "codes": ["A", "B", "C"],
                "temperature": 1.0,
                "attention_mode": "noncausal_full_attention"
            }
        }))
        .unwrap()
    }

    #[test]
    fn decision_manifest_validates_and_rejects_bad_contracts() {
        let m = manifest();
        m.validate().unwrap();
        let mut bad_temp = m.clone();
        bad_temp.decision.as_mut().unwrap().temperature = 0.0;
        assert!(bad_temp.validate().is_err());
        let mut bad_codes = m.clone();
        bad_codes.decision.as_mut().unwrap().codes = vec!["A".into(), "A".into(), "C".into()];
        assert!(bad_codes.validate().is_err());
        let mut bad_mode = m;
        bad_mode.decision.as_mut().unwrap().attention_mode = "bidirectional".into();
        assert!(bad_mode.validate().is_err());
    }
}
