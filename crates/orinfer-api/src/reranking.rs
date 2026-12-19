//! Qwen3 yes/no scoring and the document reranking protocol.
use orinfer_engine::{
    execution::LoadOptions,
    reranking::{Model, Score},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, String>;
const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";
struct Codec {
    tokenizer: Tokenizer,
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    hashes: BTreeMap<String, String>,
    context: usize,
    ids: [u32; 2],
}
impl Codec {
    fn load(root: &Path) -> Result<Self> {
        let frontend = crate::encoder_service::load_frontend_descriptor(root)?;
        Self::new(frontend.tokenizer, frontend.hashes, frontend.context)
    }
    fn new(tokenizer: Tokenizer, hashes: BTreeMap<String, String>, context: usize) -> Result<Self> {
        let tokenizer = crate::encoder_service::unbounded_tokenizer(tokenizer)?;
        let ids = [
            tokenizer.token_to_id("no").ok_or("Missing no token")?,
            tokenizer.token_to_id("yes").ok_or("Missing yes token")?,
        ];
        let encode = |text: &str| {
            tokenizer
                .encode(text, false)
                .map(|e| e.get_ids().to_vec())
                .map_err(|e| e.to_string())
        };
        let (prefix, suffix) = (encode(PREFIX)?, encode(SUFFIX)?);
        Ok(Self {
            tokenizer,
            prefix,
            suffix,
            hashes,
            context,
            ids,
        })
    }
    fn prepare_batch(
        &self,
        instruction: &str,
        query: &str,
        documents: &[Value],
    ) -> Result<Vec<Vec<u32>>> {
        let mut bodies = Vec::with_capacity(documents.len());
        for doc in documents {
            let document = document_text(doc)?;
            bodies.push(format!(
                "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
            ));
        }
        let encodings = self
            .tokenizer
            .encode_batch_fast(bodies, false)
            .map_err(|e| e.to_string())?;
        let mut inputs = Vec::with_capacity(encodings.len());
        for encoded in encodings {
            let total_len = self.prefix.len() + encoded.len() + self.suffix.len();
            if total_len > self.context {
                return Err("Reranking pair exceeds model context".into());
            }
            let mut ids = Vec::with_capacity(total_len);
            ids.extend_from_slice(&self.prefix);
            ids.extend_from_slice(encoded.get_ids());
            ids.extend_from_slice(&self.suffix);
            inputs.push(ids);
        }
        Ok(inputs)
    }
    #[cfg(test)]
    fn prepare(&self, instruction: &str, query: &str, document: &str) -> Result<Vec<u32>> {
        Ok(self
            .prepare_batch(instruction, query, &[json!(document)])?
            .into_iter()
            .next()
            .expect("single prepared rerank"))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default, deserialize_with = "present")]
    model: Option<String>,
    query: String,
    documents: Vec<Value>,
    #[serde(default, deserialize_with = "present")]
    instruction: Option<String>,
    #[serde(default, deserialize_with = "present")]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: bool,
}
struct PreparedRerank {
    request: Request,
    inputs: Vec<Vec<u32>>,
    total_tokens: usize,
    model_id: String,
}
struct RerankOutput {
    request: Request,
    scores: Vec<Score>,
    total_tokens: usize,
    model_id: String,
}
fn present<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}
fn request(value: Value, model_id: &str) -> Result<Request> {
    if !value.is_object() {
        return Err("Rerank request must be an object".into());
    }
    let request: Request = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if request.model.as_deref().is_some_and(|m| m != model_id) {
        return Err("Unknown reranking model".into());
    }
    if request.query.trim().is_empty() || request.query.len() > 1024 * 1024 {
        return Err("Rerank query must be nonempty text within 1 MiB".into());
    }
    if !(1..=128).contains(&request.documents.len()) {
        return Err("Rerank documents must contain 1..128 items".into());
    }
    if request
        .instruction
        .as_ref()
        .is_some_and(|s| s.len() > 1024 * 1024)
    {
        return Err("Rerank instruction exceeds 1 MiB".into());
    }
    for document in &request.documents {
        let text = document_text(document)?;
        if text.trim().is_empty() || text.len() > 4 * 1024 * 1024 {
            return Err("Rerank document is empty or exceeds 4 MiB".into());
        }
    }
    if request.top_n.is_some_and(|n| !(1..=128).contains(&n)) {
        return Err("top_n must be in 1..128".into());
    }
    Ok(request)
}
fn document_text(document: &Value) -> Result<&str> {
    document
        .as_str()
        .or_else(|| document.get("text").and_then(Value::as_str))
        .ok_or_else(|| "Rerank document must be text or an object with text".into())
}
fn ranked(request: &Request, scores: &[Score]) -> Value {
    let mut indices: Vec<_> = (0..scores.len()).collect();
    indices.sort_by(|&a, &b| {
        scores[b]
            .logit_difference
            .total_cmp(&scores[a].logit_difference)
            .then(a.cmp(&b))
    });
    let results: Vec<_> = indices
        .into_iter()
        .take(request.top_n.unwrap_or(scores.len()))
        .map(|index| {
            let mut row = json!({"index":index,"relevance_score":scores[index].relevance_score});
            if request.return_documents {
                row["document"] = if request.documents[index].is_string() {
                    json!({"text":request.documents[index]})
                } else {
                    request.documents[index].clone()
                };
            }
            row
        })
        .collect();
    json!({"results":results})
}
fn prepare_rerank(codec: &Codec, value: Value, id: &str) -> Result<PreparedRerank> {
    let req = request(value, id)?;
    let inputs = codec.prepare_batch(
        req.instruction.as_deref().unwrap_or(INSTRUCTION),
        &req.query,
        &req.documents,
    )?;
    let total_tokens: usize = inputs.iter().map(Vec::len).sum();
    Ok(PreparedRerank {
        request: req,
        inputs,
        total_tokens,
        model_id: id.to_owned(),
    })
}
fn execute_single(model: &mut Model, prepared: PreparedRerank) -> Result<RerankOutput> {
    let refs: Vec<&[u32]> = prepared.inputs.iter().map(Vec::as_slice).collect();
    let scores = model.score_many(&refs)?;
    Ok(RerankOutput {
        request: prepared.request,
        scores,
        total_tokens: prepared.total_tokens,
        model_id: prepared.model_id,
    })
}
fn format_rerank_output(output: &RerankOutput) -> Value {
    let mut result = ranked(&output.request, &output.scores);
    result["model"] = json!(output.model_id);
    result["usage"] =
        json!({"prompt_tokens":output.total_tokens,"total_tokens":output.total_tokens});
    result
}
fn load(root: &Path, options: LoadOptions) -> Result<(Codec, Model)> {
    let (codec, model) =
        crate::server::startup::load_parallel(|| Codec::load(root), || Model::load(root, options))?;
    if &codec.hashes != model.frontend_assets()
        || codec.ids != [model.spec().false_token_id, model.spec().true_token_id]
    {
        return Err("Reranker frontend identity changed during loading".into());
    }
    Ok((codec, model))
}
pub fn run_model(root: &Path, requests: &Path, options: LoadOptions) -> Result<Value> {
    let request: Value =
        serde_json::from_slice(&std::fs::read(requests).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let (codec, mut model) = load(root, options)?;
    let id = request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("qwen3-reranker-0.6b")
        .to_owned();
    let started = Instant::now();
    let prepared = prepare_rerank(&codec, request, &id)?;
    let output = execute_single(&mut model, prepared)?;
    let response = format_rerank_output(&output);
    Ok(
        json!({"response":response,"scores":output.scores,"inference_s":started.elapsed().as_secs_f64(),"load":model.statistics()}),
    )
}
struct RerankFrontend {
    codec: Codec,
    model_id: String,
}
struct RerankExecutor {
    model: Model,
}
impl crate::encoder_service::Pipeline for RerankExecutor {
    type Frontend = RerankFrontend;
    type Prepared = PreparedRerank;
    type Output = RerankOutput;

    fn prepare(
        frontend: &Self::Frontend,
        request: Value,
        _prefetched: &HashMap<String, Result<Vec<u8>>>,
    ) -> Result<Self::Prepared> {
        prepare_rerank(&frontend.codec, request, &frontend.model_id)
    }

    fn item_count(prepared: &Self::Prepared) -> usize {
        prepared.inputs.len()
    }

    fn execute_batch(&mut self, batch: Vec<Self::Prepared>) -> Result<Vec<Result<Self::Output>>> {
        if batch.len() == 1 {
            let prepared = batch.into_iter().next().expect("single rerank");
            return Ok(vec![execute_single(&mut self.model, prepared)]);
        }
        let flat_refs: Vec<&[u32]> = batch
            .iter()
            .flat_map(|req| req.inputs.iter().map(Vec::as_slice))
            .collect();
        match self.model.score_many(&flat_refs) {
            Ok(scores) => {
                let mut iter = scores.into_iter();
                let mut outputs = Vec::with_capacity(batch.len());
                for req in batch {
                    let count = req.inputs.len();
                    let slice: Vec<_> = iter.by_ref().take(count).collect();
                    outputs.push(Ok(RerankOutput {
                        request: req.request,
                        scores: slice,
                        total_tokens: req.total_tokens,
                        model_id: req.model_id,
                    }));
                }
                Ok(outputs)
            }
            Err(_) => {
                // Isolate per-request failures if the coalesced GPU batch errors.
                Ok(batch
                    .into_iter()
                    .map(|req| execute_single(&mut self.model, req))
                    .collect())
            }
        }
    }

    fn format_response(output: Self::Output) -> Value {
        format_rerank_output(&output)
    }

    fn health_metadata(frontend: &Self::Frontend) -> Value {
        json!({
            "task": "rerank",
            "modalities": ["text"],
            "images": false,
            "max_context": frontend.codec.context,
        })
    }
}
pub(crate) fn serve(settings: crate::ServerConfig) -> Result<()> {
    crate::encoder_service::serve::<RerankExecutor, _>(
        settings,
        vec!["/v1/rerank", "/rerank"],
        |settings| {
            let (codec, model) = load(
                &settings.model_dir,
                LoadOptions {
                    cuda_graph: settings.cuda_graph,
                    verify_weights: settings.verify_weights,
                    load_workers: settings.load_workers,
                    ..Default::default()
                },
            )?;
            Ok((
                RerankFrontend {
                    codec,
                    model_id: settings.model.clone(),
                },
                RerankExecutor { model },
            ))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_uses_unsaturated_logits_and_stable_input_indices() {
        let value = json!({"query":"q","documents":["a",{"text":"b","id":4},"a"],"return_documents":true,"top_n":2});
        let r = request(value, "m").unwrap();
        let scores = [1000.0, 1001.0, 1000.0].map(|logit_difference| Score {
            no_logit: 0.0,
            yes_logit: logit_difference as f32,
            logit_difference,
            relevance_score: 1.0,
        });
        let result = ranked(&r, &scores);
        assert_eq!(result["results"][0]["index"], 1);
        assert_eq!(result["results"][0]["document"]["id"], 4);
        assert_eq!(result["results"][1]["index"], 0);
    }
    #[test]
    fn invalid_requests_fail_before_gpu_execution() {
        for value in [
            json!({"query":"","documents":["d"]}),
            json!({"query":"q","documents":[]}),
            json!({"query":"q","documents":["d"],"top_n":0}),
            json!({"query":"q","documents":[{}]}),
            json!({"query":"q","documents":["d"],"model":"other"}),
            json!({"query":"q","documents":["d"],"model":null}),
            json!({"query":"q","documents":["d"],"top_n":null}),
            json!({"query":"q","documents":["d"],"instruction":null}),
            json!({"query":"q","documents":["d"],"return_documents":null}),
            json!({"query":"q","documents":["d"],"unexpected":true}),
            json!(["m", "q", ["d"]]),
        ] {
            assert!(request(value, "m").is_err());
        }
    }
    #[test]
    #[ignore = "Requires the original Qwen3-Reranker tokenizer; CPU only"]
    fn checkpoint_reranker_token_ids_match_transformers() {
        let root =
            std::path::PathBuf::from(std::env::var_os("ORINFER_REFERENCE_CHECKPOINT").unwrap());
        let codec = Codec::new(
            Tokenizer::from_file(root.join("tokenizer.json")).unwrap(),
            BTreeMap::new(),
            32768,
        )
        .unwrap();
        let expected: Value =
            serde_json::from_slice(&std::fs::read(root.join("reference-token-ids.json")).unwrap())
                .unwrap();
        assert_eq!(
            codec
                .prepare(
                    INSTRUCTION,
                    "What is the capital of China?",
                    "The capital of China is Beijing."
                )
                .unwrap(),
            serde_json::from_value::<Vec<u32>>(expected["tokens"].clone()).unwrap()
        );
        assert_eq!(
            codec.ids,
            serde_json::from_value::<[u32; 2]>(expected["ids"].clone()).unwrap()
        );
    }
}
