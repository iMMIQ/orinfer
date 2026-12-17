//! Independent complete-sequence decision readout (d3-code-readout-v1).
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixSplitSpec {
    pub prefix_program: String,
    pub suffix_program: String,
    pub tail_program: String,
    pub merge_source: String,
    pub split_layers: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<crate::encoder_rows::Spec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_split: Option<PrefixSplitSpec>,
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
        let output_shape = if let Some(rows) = &self.rows {
            rows.validate(m)?;
            vec![rows.max_sequences, self.classes]
        } else {
            vec![self.classes]
        };
        for (name, dtype, shape) in [
            (&self.output, Dtype::F32, output_shape),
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
        if let Some(ps) = &self.prefix_split {
            if self.rows.is_none()
                || ps.split_layers == 0
                || m.programs.get(&ps.prefix_program).is_none_or(Vec::is_empty)
                || m.programs.get(&ps.suffix_program).is_none_or(Vec::is_empty)
                || m.programs.get(&ps.tail_program).is_none_or(Vec::is_empty)
            {
                return Err("Invalid decision prefix_split contract".into());
            }
            let merge = m
                .buffers
                .iter()
                .find(|b| b.name == ps.merge_source)
                .ok_or("Missing decision prefix_split merge_source buffer")?;
            if merge.dtype != Dtype::I32
                || merge.shape != vec![m.chunk_tokens]
                || merge.access == Access::Read
                || merge.data.is_some()
            {
                return Err("Invalid decision prefix_split merge_source buffer".into());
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

    #[test]
    fn packed_and_prefix_split_decision_manifest_validates() {
        let buffers: Vec<_> = [
            ("Input", "i32", vec![512]),
            ("Control", "i32", vec![1]),
            ("SeqLength", "i32", vec![1]),
            ("RowRanges", "i32", vec![512, 2]),
            ("Segments", "i32", vec![16, 2]),
            ("SequenceCount", "i32", vec![1]),
            ("MergeSource", "i32", vec![512]),
            ("DecisionLogits", "f32", vec![16, 3]),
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
        let m: crate::model::Manifest = serde_json::from_value(json!({
            "schema_version": 2,
            "target": "sm_87",
            "model": "decision-packed-test",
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
                "decision": [{"kind": "zero", "destination": "DecisionLogits", "bytes": 192}],
                "decision_prefix": [{"kind": "zero", "destination": "DecisionLogits", "bytes": 192}],
                "decision_suffix": [{"kind": "zero", "destination": "DecisionLogits", "bytes": 192}],
                "decision_tail": [{"kind": "zero", "destination": "DecisionLogits", "bytes": 192}]
            },
            "decision": {
                "rows": {
                    "ranges": "RowRanges",
                    "segments": "Segments",
                    "count": "SequenceCount",
                    "max_sequences": 16,
                    "alignment": 32
                },
                "prefix_split": {
                    "prefix_program": "decision_prefix",
                    "suffix_program": "decision_suffix",
                    "tail_program": "decision_tail",
                    "merge_source": "MergeSource",
                    "split_layers": 3
                },
                "program": "decision",
                "length": "SeqLength",
                "output": "DecisionLogits",
                "classes": 3,
                "codes": ["A", "B", "C"],
                "temperature": 1.0,
                "attention_mode": "noncausal_full_attention"
            }
        }))
        .unwrap();
        m.validate().unwrap();

        let mut bad_split = m.clone();
        bad_split.decision.as_mut().unwrap().rows = None;
        assert!(bad_split.validate().is_err());

        let mut bad_layers = m;
        bad_layers
            .decision
            .as_mut()
            .unwrap()
            .prefix_split
            .as_mut()
            .unwrap()
            .split_layers = 0;
        assert!(bad_layers.validate().is_err());
    }
}
