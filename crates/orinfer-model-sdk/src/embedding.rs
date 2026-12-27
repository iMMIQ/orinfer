//! Independent bidirectional embedding requests; no autoregressive state.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<crate::encoder_rows::Spec>,
    pub dimension: usize,
    pub output: String,
    pub program: String,
    pub length: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matryoshka_dimensions: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub feature_index: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vision_program: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pixels: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub grid: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vision_length: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub vision_output: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub features: String,
    #[serde(default)]
    pub image_token_id: u32,
    #[serde(default)]
    pub max_patches: usize,
    #[serde(default)]
    pub patch_size: usize,
    #[serde(default)]
    pub merge_size: usize,
}

impl Spec {
    pub fn validate(&self, manifest: &crate::model::Manifest) -> crate::artifact::Result<()> {
        use crate::artifact::{Access, Dtype};
        if let Some(rows) = &self.rows {
            rows.validate(manifest)?;
        }
        if self.dimension == 0
            || self.dimension > 16384
            || manifest.kv_cache.is_some()
            || manifest.mtp.is_some()
            || manifest.audio.is_some()
            || manifest.reranking.is_some()
            || manifest.decision.is_some()
        {
            return Err("Invalid independent embedding contract".into());
        }
        if let Some(dims) = &self.matryoshka_dimensions
            && (dims.is_empty()
                || dims.iter().any(|&d| d == 0 || d > self.dimension)
                || !dims.windows(2).all(|w| w[0] < w[1]))
        {
            return Err("Invalid embedding matryoshka_dimensions".into());
        }
        let check_buffer =
            |name: &str, dtype: Dtype, elements: usize| -> crate::artifact::Result<()> {
                let buffer = manifest
                    .buffers
                    .iter()
                    .find(|b| b.name == name)
                    .ok_or("Missing embedding buffer")?;
                if buffer.dtype != dtype
                    || buffer.bytes()? != elements * dtype.bytes()
                    || buffer.access == Access::Read
                    || buffer.data.is_some()
                {
                    return Err(format!("Invalid embedding buffer {name}"));
                }
                Ok(())
            };
        check_buffer(
            &self.output,
            Dtype::F32,
            self.dimension * self.rows.as_ref().map_or(1, |r| r.max_sequences),
        )?;
        check_buffer(&self.length, Dtype::I32, 1)?;
        if manifest
            .programs
            .get(&self.program)
            .is_none_or(Vec::is_empty)
        {
            return Err("Missing embedding execution program".into());
        }
        if let Some(v) = &manifest.vision {
            if v.hidden != self.dimension {
                return Err(
                    "Embedding vision hidden width differs from embedding dimension".into(),
                );
            }
            return Ok(());
        }
        if self.max_patches == 0 {
            if !self.feature_index.is_empty()
                || !self.vision_program.is_empty()
                || !self.pixels.is_empty()
                || !self.grid.is_empty()
                || !self.vision_length.is_empty()
                || !self.vision_output.is_empty()
                || !self.features.is_empty()
            {
                return Err(
                    "Text-only embedding contract must not declare vision buffers or programs"
                        .into(),
                );
            }
            return Ok(());
        }
        if !(1..=64).contains(&self.patch_size)
            || !(1..=8).contains(&self.merge_size)
            || !(4..=32768).contains(&self.max_patches)
            || !self.max_patches.is_multiple_of(self.merge_size.pow(2))
            || self.image_token_id as usize >= manifest.vocab
        {
            return Err("Invalid independent embedding contract".into());
        }
        for (name, dtype, elements) in [
            (&self.feature_index, Dtype::I32, manifest.chunk_tokens),
            (&self.grid, Dtype::I32, 2),
            (&self.vision_length, Dtype::I32, 1),
            (
                &self.features,
                Dtype::F16,
                manifest.chunk_tokens * self.dimension,
            ),
            (
                &self.vision_output,
                Dtype::F16,
                self.max_patches / self.merge_size.pow(2) * self.dimension,
            ),
            (
                &self.pixels,
                Dtype::F16,
                self.max_patches * 3 * self.patch_size.pow(2),
            ),
        ] {
            check_buffer(name, dtype, elements)?;
        }
        if manifest
            .programs
            .get(&self.vision_program)
            .is_none_or(Vec::is_empty)
        {
            return Err("Missing embedding execution program".into());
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
            ("Output", "f32", vec![8]),
            ("Length", "i32", vec![1]),
            ("Index", "i32", vec![512]),
            ("Grid", "i32", vec![2]),
            ("VisionLength", "i32", vec![1]),
            ("Features", "f16", vec![512, 8]),
            ("VisionOutput", "f16", vec![1, 8]),
            ("Pixels", "f16", vec![4, 588]),
        ]
        .into_iter()
        .map(|(name, dtype, shape)| {
            json!({"name":name,"dtype":dtype,"shape":shape,
            "layout":"native_contiguous","alignment":256,"access":"read_write"})
        })
        .collect();
        serde_json::from_value(json!({
            "schema_version":2,"target":"sm_87","model":"embedding-test","chunk_tokens":512,
            "max_context":512,"vocab":16,"toolchain":{"test":"1"},"buffers":buffers,
            "reset_buffers":[],"input":"Input","token":"Control","status":"Control",
            "position":"Control","logits":"Output","weight_bytes":0,"weight_parameters":1,"weight_scope":"test",
            "programs":{"embed":[{"kind":"zero","destination":"Output","bytes":32}],
                        "vision":[{"kind":"zero","destination":"VisionOutput","bytes":16}]},
            "embedding":{"dimension":8,"output":"Output","program":"embed","length":"Length",
                "feature_index":"Index","vision_program":"vision","pixels":"Pixels","grid":"Grid",
                "vision_length":"VisionLength","vision_output":"VisionOutput","features":"Features",
                "image_token_id":10,"max_patches":4,"patch_size":14,"merge_size":2}
        })).unwrap()
    }
    #[test]
    fn embedding_outputs_and_workspace_have_no_autoregressive_reset_requirement() {
        let m = manifest();
        m.validate().unwrap();
        let mut generation = m.clone();
        generation.embedding = None;
        assert!(
            generation
                .validate()
                .unwrap_err()
                .contains("full-vocabulary")
        );
        generation.vocab = 8;
        for name in ["prefill", "head", "decode"] {
            generation
                .programs
                .insert(name.into(), generation.programs["embed"].clone());
        }
        assert!(
            generation
                .validate()
                .unwrap_err()
                .contains("Position must reset")
        );
    }
    #[test]
    fn image_and_output_extents_are_validated() {
        for name in ["Output", "Features", "Pixels", "Grid", "Index"] {
            let mut m = manifest();
            m.buffers.iter_mut().find(|b| b.name == name).unwrap().shape[0] += 1;
            assert!(m.validate().is_err(), "{name}");
        }
    }
    #[test]
    fn packed_encoders_require_complete_owner_tables_and_batch_outputs() {
        let mut m = manifest();
        m.embedding.as_mut().unwrap().rows = Some(crate::encoder_rows::Spec {
            ranges: "Ranges".into(),
            segments: "Segments".into(),
            count: "Count".into(),
            max_sequences: 128,
            alignment: 32,
        });
        m.buffers
            .iter_mut()
            .find(|b| b.name == "Output")
            .unwrap()
            .shape = vec![128, 8];
        for (name, shape) in [
            ("Ranges", vec![512, 2]),
            ("Segments", vec![128, 2]),
            ("Count", vec![1]),
        ] {
            m.buffers.push(
                serde_json::from_value(json!({"name":name,"dtype":"i32",
                "shape":shape,"layout":"native_contiguous","alignment":256,"access":"read_write"}))
                .unwrap(),
            );
        }
        m.validate().unwrap();
        for name in ["Ranges", "Segments", "Count", "Output"] {
            let mut wrong = m.clone();
            wrong
                .buffers
                .iter_mut()
                .find(|b| b.name == name)
                .unwrap()
                .shape[0] += 1;
            assert!(wrong.validate().is_err(), "{name}");
        }
        m.embedding
            .as_mut()
            .unwrap()
            .rows
            .as_mut()
            .unwrap()
            .alignment = 16;
        assert!(m.validate().is_err());
    }

    #[test]
    fn qwen_vision_embedding_uses_shared_vision_spec_and_matryoshka_dims() {
        let buffers: Vec<_> = [
            ("Input", "i32", vec![512]),
            ("Control", "i32", vec![1]),
            ("Output", "f32", vec![128, 8]),
            ("Length", "i32", vec![1]),
            ("Ranges", "i32", vec![512, 2]),
            ("Segments", "i32", vec![128, 2]),
            ("Count", "i32", vec![1]),
            ("FeatureIndex", "i32", vec![512]),
            ("MRope", "i32", vec![512, 3]),
            ("VGrid", "i32", vec![2]),
            ("VLength", "i32", vec![1]),
            ("Features", "f16", vec![512, 8]),
            ("VOutput", "f16", vec![1, 8]),
            ("VPixels", "f16", vec![4, 1536]),
        ]
        .into_iter()
        .map(|(name, dtype, shape)| {
            json!({"name":name,"dtype":dtype,"shape":shape,
            "layout":"native_contiguous","alignment":256,"access":"read_write"})
        })
        .collect();
        let vision = json!({
            "dtype":"f16","hidden":8,"patch_size":16,"temporal_patch_size":2,"merge_size":2,
            "max_patches":4,"max_features":512,"pixels":"VPixels","grid":"VGrid",
            "length":"VLength","output":"VOutput","features":"Features",
            "feature_index":"FeatureIndex","mrope_positions":"MRope",
            "image_token_id":10,"vision_start_token_id":11,"vision_end_token_id":12,
            "plans":[{"patches":4,"min_patches":0,"program":"vision"}]
        });
        let embedding = json!({
            "rows":{"ranges":"Ranges","segments":"Segments","count":"Count","max_sequences":128,"alignment":32},
            "dimension":8,"output":"Output","program":"embed","length":"Length",
            "matryoshka_dimensions":[2,4,8]
        });
        let mut m: crate::model::Manifest = serde_json::from_value(json!({
            "schema_version":2,"target":"sm_87","model":"wemm-test","chunk_tokens":512,
            "max_context":512,"vocab":16,"toolchain":{"test":"1"},"buffers":buffers,
            "reset_buffers":[],"input":"Input","token":"Control","status":"Control",
            "logits":"Output","position":"Control","weight_bytes":0,"weight_parameters":1,
            "weight_scope":"test","kernels":[],
            "programs":{"embed":[{"kind":"zero","destination":"Output","bytes":32}],
                        "vision":[{"kind":"zero","destination":"VOutput","bytes":16}]},
            "vision":vision,
            "embedding":embedding
        }))
        .unwrap();
        m.validate().unwrap();
        m.embedding.as_mut().unwrap().matryoshka_dimensions = Some(vec![8, 4]);
        assert!(m.validate().is_err());
    }

    #[test]
    fn text_only_embedding_validates_without_vision_buffers() {
        let buffers: Vec<_> = [
            ("Input", "i32", vec![512]),
            ("Control", "i32", vec![1]),
            ("Output", "f32", vec![128, 8]),
            ("Length", "i32", vec![1]),
            ("Ranges", "i32", vec![512, 2]),
            ("Segments", "i32", vec![128, 2]),
            ("Count", "i32", vec![1]),
        ]
        .into_iter()
        .map(|(name, dtype, shape)| {
            json!({"name":name,"dtype":dtype,"shape":shape,
            "layout":"native_contiguous","alignment":256,"access":"read_write"})
        })
        .collect();
        let mut m: crate::model::Manifest = serde_json::from_value(json!({
            "schema_version":2,"target":"sm_87","model":"qwen3-embed-test","chunk_tokens":512,
            "max_context":512,"vocab":16,"toolchain":{"test":"1"},"buffers":buffers,
            "reset_buffers":[],"input":"Input","token":"Control","status":"Control",
            "logits":"Output","position":"Control","weight_bytes":0,"weight_parameters":1,
            "weight_scope":"test","kernels":[],
            "programs":{"embed":[{"kind":"zero","destination":"Output","bytes":32}]},
            "embedding":{
                "rows":{"ranges":"Ranges","segments":"Segments","count":"Count","max_sequences":128,"alignment":32},
                "dimension":8,"output":"Output","program":"embed","length":"Length",
                "max_patches":0,"patch_size":1,"merge_size":1
            }
        }))
        .unwrap();
        m.validate().unwrap();
        m.embedding.as_mut().unwrap().vision_program = "vision".into();
        assert!(m.validate().is_err());
    }
}
