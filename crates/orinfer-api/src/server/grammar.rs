//! Shared tokenizer trie and request-private llguidance grammars. No tokenizer,
//! grammar state or sampled history is stored in the GPU prefix cache.
use llguidance::{
    Matcher, ParserFactory,
    api::TopLevelGrammar,
    toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie},
};
use orinfer_engine::sampling::Constraint;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, OnceLock},
};

type Result<T> = std::result::Result<T, String>;
const MAX_CACHED_GRAMMARS: usize = 64;
const MAX_CACHED_SCHEMAS: usize = 128;

struct CachedMatcher {
    matcher: Matcher,
    used: u64,
}
#[derive(Default)]
struct GrammarCache {
    entries: HashMap<([u8; 32], String), CachedMatcher>,
    clock: u64,
}
struct CachedSchema {
    validator: Arc<jsonschema::ValidatorMap>,
    used: u64,
}
#[derive(Default)]
struct SchemaCache {
    entries: HashMap<[u8; 32], CachedSchema>,
    clock: u64,
}

pub struct Factory {
    raw: Vec<u8>,
    eos: Vec<u32>,
    bytes: OnceLock<Result<Arc<Vec<Vec<u8>>>>>,
    parser: OnceLock<Result<ParserFactory>>,
    grammars: Mutex<GrammarCache>,
    schemas: Mutex<SchemaCache>,
}
impl Factory {
    pub fn new(raw: Vec<u8>, eos: Vec<u32>) -> Self {
        Self {
            raw,
            eos,
            bytes: OnceLock::new(),
            parser: OnceLock::new(),
            grammars: Mutex::new(GrammarCache::default()),
            schemas: Mutex::new(SchemaCache::default()),
        }
    }
    fn token_table_ref(&self) -> Result<&[Vec<u8>]> {
        self.bytes
            .get_or_init(|| {
                let raw = serde_json::from_slice(&self.raw).map_err(|e| e.to_string())?;
                let tokens =
                    llguidance::token_bytes_from_tokenizer_json(&raw).map_err(|e| e.to_string())?;
                Ok(Arc::new(tokens))
            })
            .as_deref()
            .map(Vec::as_slice)
            .map_err(Clone::clone)
    }
    pub fn token_table(&self) -> Result<Arc<Vec<Vec<u8>>>> {
        let _ = self.token_table_ref()?;
        self.bytes
            .get()
            .expect("initialized")
            .as_ref()
            .cloned()
            .map_err(Clone::clone)
    }
    pub fn token_bytes_slice(&self, id: u32) -> Result<&[u8]> {
        let tokens = self.token_table_ref()?;
        let bytes = tokens.get(id as usize).ok_or("Token outside tokenizer")?;
        Ok(bytes
            .strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER])
            .unwrap_or(bytes))
    }
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        Ok(self.token_bytes_slice(id)?.to_vec())
    }
    fn factory(&self) -> Result<&ParserFactory> {
        self.parser
            .get_or_init(|| {
                let bytes = self.token_table()?;
                let info = TokRxInfo::new(bytes.len() as u32, self.eos[0]);
                let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &bytes)));
                let mut factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
                factory.quiet();
                factory.limits_mut().verbose_errors = false;
                factory.limits_mut().max_lexer_states = 64_000;
                factory.limits_mut().max_grammar_size = 100_000;
                Ok(factory)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
    pub fn compile(&self, grammar: String, param: &str) -> Result<Box<dyn Constraint>> {
        let digest: [u8; 32] = Sha256::digest(grammar.as_bytes()).into();
        let key = (digest, grammar);
        {
            let mut cache = self.grammars.lock().unwrap_or_else(|e| e.into_inner());
            cache.clock = cache.clock.saturating_add(1);
            let clock = cache.clock;
            if let Some(entry) = cache.entries.get_mut(&key) {
                entry.used = clock;
                return Ok(Box::new(Grammar {
                    matcher: entry.matcher.deep_clone(),
                    eos: self.eos.clone(),
                }));
            }
        }
        let matcher = compile_matcher(self.factory()?, key.1.clone(), param)?;
        let cloned = matcher.deep_clone();
        {
            let mut cache = self.grammars.lock().unwrap_or_else(|e| e.into_inner());
            cache.clock = cache.clock.saturating_add(1);
            let clock = cache.clock;
            if !cache.entries.contains_key(&key) {
                while cache.entries.len() >= MAX_CACHED_GRAMMARS {
                    let victim = cache
                        .entries
                        .iter()
                        .min_by_key(|(_, entry)| entry.used)
                        .map(|(k, _)| k.clone())
                        .expect("nonempty grammar cache");
                    cache.entries.remove(&victim);
                }
                cache.entries.insert(
                    key,
                    CachedMatcher {
                        matcher,
                        used: clock,
                    },
                );
            }
        }
        Ok(Box::new(Grammar {
            matcher: cloned,
            eos: self.eos.clone(),
        }))
    }
    /// Validate and compile tool parameter ValidatorMaps once on the CPU prep pool
    /// with LRU caching by schema content digest, avoiding GPU-thread compilation.
    pub fn compile_tool_schemas(
        &self,
        tools: &[Value],
    ) -> Result<Arc<BTreeMap<String, Arc<jsonschema::ValidatorMap>>>> {
        let mut compiled = BTreeMap::new();
        for (index, tool) in tools.iter().enumerate() {
            let name = tool["function"]["name"]
                .as_str()
                .ok_or("Tool name missing")?;
            let schema = &tool["function"]["parameters"];
            let schema = if schema.is_null() {
                &Value::Bool(true)
            } else {
                schema
            };
            let param = format!("tools[{index}].function.parameters");
            let raw = serde_json::to_vec(schema).map_err(|e| format!("{param}: {e}"))?;
            if raw.len() > 128 * 1024 {
                return Err(format!("{param}: Schema exceeds 128 KiB"));
            }
            let digest: [u8; 32] = Sha256::digest(&raw).into();
            let validator = {
                let mut cache = self.schemas.lock().unwrap_or_else(|e| e.into_inner());
                cache.clock = cache.clock.saturating_add(1);
                let clock = cache.clock;
                if let Some(entry) = cache.entries.get_mut(&digest) {
                    entry.used = clock;
                    Some(Arc::clone(&entry.validator))
                } else {
                    None
                }
            };
            let validator = match validator {
                Some(v) => v,
                None => {
                    check_schema(schema, 0).map_err(|e| format!("{param}: {e}"))?;
                    let built = Arc::new(
                        jsonschema::options()
                            .offline()
                            .build_map(schema)
                            .map_err(|e| format!("{param}: {e}"))?,
                    );
                    let mut cache = self.schemas.lock().unwrap_or_else(|e| e.into_inner());
                    cache.clock = cache.clock.saturating_add(1);
                    let clock = cache.clock;
                    if !cache.entries.contains_key(&digest) {
                        while cache.entries.len() >= MAX_CACHED_SCHEMAS {
                            let victim = *cache
                                .entries
                                .iter()
                                .min_by_key(|(_, entry)| entry.used)
                                .expect("nonempty schema cache")
                                .0;
                            cache.entries.remove(&victim);
                        }
                        cache.entries.insert(
                            digest,
                            CachedSchema {
                                validator: Arc::clone(&built),
                                used: clock,
                            },
                        );
                    }
                    built
                }
            };
            compiled.insert(name.to_owned(), validator);
        }
        Ok(Arc::new(compiled))
    }
    pub fn prepare(&self) -> Result<()> {
        self.factory().map(|_| ())
    }
}
fn compile_matcher(factory: &ParserFactory, grammar: String, param: &str) -> Result<Matcher> {
    let mut parser = factory
        .create_parser(TopLevelGrammar::from_lark(grammar))
        .map_err(|e| format!("{param}: {e}"))?;
    let warnings = parser.grammar_warnings();
    if !warnings.is_empty() {
        return Err(format!(
            "{param}: Unsupported schema constraints: {}",
            warnings.join("; ")
        ));
    }
    let mut matcher = Matcher::new(Ok(parser));
    matcher
        .compute_mask()
        .map_err(|e| format!("{param}: {e}"))?;
    Ok(matcher)
}
#[cfg(test)]
fn compile(
    factory: &ParserFactory,
    grammar: String,
    eos: &[u32],
    param: &str,
) -> Result<Box<dyn Constraint>> {
    Ok(Box::new(Grammar {
        matcher: compile_matcher(factory, grammar, param)?,
        eos: eos.to_vec(),
    }))
}
struct Grammar {
    matcher: Matcher,
    eos: Vec<u32>,
}
impl Constraint for Grammar {
    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(Self {
            matcher: self.matcher.deep_clone(),
            eos: self.eos.clone(),
        })
    }
    fn mask(&mut self) -> Result<Vec<u32>> {
        let mut mask = self
            .matcher
            .compute_mask_or_eos()
            .map_err(|e| e.to_string())?;
        if mask.is_allowed(self.eos[0]) {
            for &eos in &self.eos {
                mask.allow_token(eos);
            }
        }
        Ok(mask.as_slice().to_vec())
    }
    fn consume(&mut self, token: u32) -> Result<()> {
        let token = if self.eos.contains(&token) {
            self.eos[0]
        } else {
            token
        };
        self.matcher.consume_token(token).map_err(|e| e.to_string())
    }
    fn finished(&self) -> bool {
        self.matcher.is_stopped()
    }
}

/// Regular language excluding a delimiter, including text containing partial
/// delimiter prefixes. No lookaround or regex backtracking is required.
fn text_without(marker: &str) -> String {
    let mut branches = vec![];
    let mut tails = vec![];
    let mut prefix = String::new();
    for ch in marker.chars() {
        if !prefix.is_empty() {
            tails.push(prefix.clone());
        }
        let escaped = match ch {
            '/' => "\\/".into(),
            '\\' => "\\\\".into(),
            c => c.to_string(),
        };
        branches.push(format!("{prefix}[^{escaped}]"));
        prefix.push_str(&escaped);
    }
    format!("({})*({})?", branches.join("|"), tails.join("|"))
}
fn check_schema(schema: &Value, depth: usize) -> Result<()> {
    if depth > 64 {
        return Err("Schema nesting exceeds 64".into());
    }
    match schema {
        Value::Bool(_) => Ok(()),
        Value::Object(obj) => {
            if let Some(reference) = obj.get("$ref").and_then(Value::as_str)
                && !reference.starts_with('#')
            {
                return Err("Only local schema references are supported".into());
            }
            if obj.contains_key("x-guidance") {
                return Err("x-guidance schema extensions are unsupported".into());
            }
            for key in ["properties", "$defs", "definitions", "patternProperties"] {
                if let Some(children) = obj.get(key) {
                    for child in children
                        .as_object()
                        .ok_or("Schema properties/definitions must be objects")?
                        .values()
                    {
                        check_schema(child, depth + 1)?;
                    }
                }
            }
            for key in ["items", "additionalProperties", "not", "if", "then", "else"] {
                if let Some(child) = obj.get(key) {
                    check_schema(child, depth + 1)?;
                }
            }
            for key in ["anyOf", "allOf", "oneOf", "prefixItems"] {
                if let Some(children) = obj.get(key) {
                    for child in children
                        .as_array()
                        .ok_or("Schema alternatives must be arrays")?
                    {
                        check_schema(child, depth + 1)?;
                    }
                }
            }
            Ok(())
        }
        _ => Err("Schema must be an object or boolean".into()),
    }
}
pub fn output_schema(format: Option<&Value>) -> Result<Option<Value>> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type":"object"}))),
        Some("json_schema") => {
            let spec = &format["json_schema"];
            let name = spec["name"]
                .as_str()
                .ok_or("response_format.json_schema.name: Missing schema name")?;
            if name.is_empty()
                || name.len() > 64
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                return Err("response_format.json_schema.name: Invalid schema name".into());
            }
            let schema = spec
                .get("schema")
                .ok_or("response_format.json_schema.schema: Missing schema")?;
            validate_schema(schema, "response_format.json_schema.schema")?;
            if spec
                .get("strict")
                .is_some_and(|s| !s.is_null() && !s.is_boolean())
            {
                return Err("response_format.json_schema.strict: Expected boolean".into());
            }
            Ok(Some(schema.clone()))
        }
        _ => Err("response_format.type: Expected text, json_object or json_schema".into()),
    }
}
pub fn validate_schema(schema: &Value, param: &str) -> Result<()> {
    if schema.to_string().len() > 128 * 1024 {
        return Err(format!("{param}: Schema exceeds 128 KiB"));
    }
    check_schema(schema, 0).map_err(|e| format!("{param}: {e}"))?;
    jsonschema::options()
        .offline()
        .build(schema)
        .map_err(|e| format!("{param}: {e}"))?;
    Ok(())
}

#[cfg(test)]
pub fn recipe(
    schema: Option<&Value>,
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    thinking: bool,
) -> Result<Option<String>> {
    recipe_inner(schema, tools, choice, parallel, thinking, true, false)
}
fn recipe_inner(
    schema: Option<&Value>,
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    thinking: bool,
    head_text: bool,
    tools_validated: bool,
) -> Result<Option<String>> {
    let forced = choice == "required" || choice.is_object();
    let strict = tools.iter().any(|t| t["function"]["strict"] == true);
    if schema.is_none() && !(forced || strict || !parallel && !tools.is_empty()) {
        return Ok(None);
    }
    let mut grammar = String::from("ws: /[ \\t\\r\\n]*/\n");
    let mut content = String::new();
    if let Some(schema) = schema {
        grammar.push_str(&format!("json: %json {}\n", schema));
        content.push_str("json");
    } else {
        grammar.push_str(&format!("plain: /{}/\n", text_without("<tool_call>")));
        content.push_str("plain");
    }
    if !tools.is_empty() {
        let mut calls = vec![];
        for (i, t) in tools.iter().enumerate() {
            let function = &t["function"];
            let mut params = function
                .get("parameters")
                .filter(|p| !p.is_null())
                .cloned()
                .unwrap_or(json!({"type":"object","properties":{},"additionalProperties":false}));
            if !tools_validated {
                validate_schema(&params, &format!("tools[{i}].function.parameters"))?;
            }
            if params.get("type").is_some_and(|t| {
                t != "object"
                    && !t
                        .as_array()
                        .is_some_and(|a| a.iter().any(|t| t == "object"))
            }) {
                return Err(format!(
                    "tools[{i}].function.parameters: Arguments must be an object"
                ));
            }
            params["type"] = json!("object");
            // Keep each parameter schema at its own root, so local $ref/$defs
            // retain their meaning instead of resolving against the envelope.
            let name = serde_json::to_string(&function["name"].to_string()).unwrap();
            grammar.push_str(&format!(
                r#"call{i}: head ws "{{" ws "\"name\"" ws ":" ws {name} ws "," ws "\"arguments\"" ws ":" ws args{i} ws "}}" ws "</tool_call>"
args{i}: %json {params}
"#
            ));
            calls.push(format!("call{i}"));
        }
        grammar.push_str(if schema.is_some() || !head_text {
            "head: \"<tool_call>\"\n"
        } else {
            "head[lazy]: /(?s:.*)/ \"<tool_call>\"\n"
        });
        grammar.push_str(&format!(
            "call: {}\ncalls: call{}\n",
            calls.join(" | "),
            if parallel { " call*" } else { "" }
        ));
        content = if schema.is_some() {
            if forced {
                "calls".into()
            } else {
                "(json | calls)".into()
            }
        } else if forced {
            format!("call{} plain", if parallel { "+" } else { "" })
        } else {
            format!("call{} plain", if parallel { "*" } else { "?" })
        };
    }
    if thinking {
        grammar.push_str("thought[suffix=\"</think>\"]: /(?s:.*)/\n");
        grammar.push_str(&format!("start: thought ws {content}\n"));
    } else {
        grammar.push_str(&format!("start: {content}\n"));
    }
    Ok(Some(grammar))
}

/// Native DSML for representable property schemas; general JSON Schema keeps
/// the shared JSON envelope rather than weakening cross-property constraints.
#[cfg(test)]
pub fn recipe_for(
    format: super::output::ToolFormat,
    schema: Option<&Value>,
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    thinking: bool,
) -> Result<(Option<String>, bool)> {
    recipe_for_validated(format, schema, tools, choice, parallel, thinking, false)
}

pub fn recipe_for_validated(
    format: super::output::ToolFormat,
    schema: Option<&Value>,
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    thinking: bool,
    tools_validated: bool,
) -> Result<(Option<String>, bool)> {
    if format == super::output::ToolFormat::Qwen {
        return Ok((
            recipe_inner(
                schema,
                tools,
                choice,
                parallel,
                thinking,
                true,
                tools_validated,
            )?,
            false,
        ));
    }
    if format == super::output::ToolFormat::DeepSeekV41 && schema.is_none() {
        let constrained = choice == "required"
            || choice.is_object()
            || tools.iter().any(|t| t["function"]["strict"] == true)
            || !parallel && !tools.is_empty();
        if !constrained {
            return Ok((None, true));
        }
        if let Some(grammar) = dsml::recipe(tools, choice, parallel, thinking)? {
            return Ok((Some(grammar), true));
        }
    }
    let selected: Vec<_> = tools
        .iter()
        .filter(|t| {
            choice["function"]["name"]
                .as_str()
                .is_none_or(|name| t["function"]["name"] == name)
        })
        .cloned()
        .collect();
    Ok((
        recipe_inner(
            schema,
            &selected,
            choice,
            parallel,
            thinking,
            false,
            tools_validated,
        )?,
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_dsml_constraints_keep_types_bounds_and_call_count() {
        let tools = vec![
            json!({"type":"function","function":{"name":"write","strict":true,"parameters":{"type":"object","properties":{"text":{"type":"string","minLength":2,"maxLength":4},"count":{"type":"integer","minimum":1,"maximum":3}},"required":["text","count"],"additionalProperties":false}}}),
        ];
        let (grammar, native) = recipe_for(
            super::super::output::ToolFormat::DeepSeekV41,
            None,
            &tools,
            &json!("required"),
            false,
            false,
        )
        .unwrap();
        assert!(native);
        let grammar = grammar.unwrap();
        let raw = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"text\" string=\"true\">中文</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"count\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        check(grammar.clone(), raw).unwrap();
        assert!(check(grammar.clone(), &raw.replace("中文", "x")).is_err());
        assert!(check(grammar, &raw.replace(">2</", ">9</")).is_err());
    }
    #[test]
    fn complex_tool_schema_uses_full_shared_json_constraints() {
        let tools = vec![
            json!({"type":"function","function":{"name":"write","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string","pattern":"^a+$","minLength":3}},"required":["x"],"additionalProperties":false}}}),
        ];
        let (grammar, native) = recipe_for(
            super::super::output::ToolFormat::DeepSeekV41,
            None,
            &tools,
            &json!("required"),
            false,
            false,
        )
        .unwrap();
        assert!(!native);
        check(
            grammar.unwrap(),
            "<tool_call>{\"name\":\"write\",\"arguments\":{\"x\":\"aaa\"}}</tool_call>",
        )
        .unwrap();
    }
    #[test]
    fn dsml_union_with_sibling_assertion_keeps_full_schema() {
        let tools = vec![
            json!({"type":"function","function":{"name":"write","strict":true,"parameters":{"type":"object","properties":{"x":{"anyOf":[{"type":"integer"},{"type":"string"}],"enum":[2,"ok"]}},"required":["x"],"additionalProperties":false}}}),
        ];
        let (grammar, native) = recipe_for(
            super::super::output::ToolFormat::DeepSeekV41,
            None,
            &tools,
            &json!("required"),
            false,
            false,
        )
        .unwrap();
        assert!(!native);
        let grammar = grammar.unwrap();
        check(
            grammar.clone(),
            "<tool_call>{\"name\":\"write\",\"arguments\":{\"x\":2}}</tool_call>",
        )
        .unwrap();
        assert!(
            check(
                grammar,
                "<tool_call>{\"name\":\"write\",\"arguments\":{\"x\":3}}</tool_call>"
            )
            .is_err()
        );
    }
    fn check(grammar: String, text: &str) -> Result<()> {
        let factory = ParserFactory::new_simple(&ApproximateTokEnv::single_byte_env()).unwrap();
        let mut c = compile(&factory, grammar, &[261], "test")?;
        for b in text.bytes() {
            let mask = c.mask()?;
            if mask[b as usize / 32] & (1 << (b % 32)) == 0 {
                return Err(format!("Forbidden byte {b}"));
            }
            c.consume(b as u32)?;
        }
        let mask = c.mask()?;
        if mask[261 / 32] & (1 << (261 % 32)) == 0 {
            return Err("Not accepting EOS".into());
        }
        Ok(())
    }
    #[test]
    fn json_schema_nested_values_and_thinking() {
        let schema = json!({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false});
        let g = recipe(Some(&schema), &[], &json!("auto"), true, false)
            .unwrap()
            .unwrap();
        assert!(check(g.clone(), "{\"x\":3}").is_ok());
        assert!(check(g.clone(), "{\"x\":\"bad\"}").is_err());
        assert!(check(g, "{\"y\":3}").is_err());
        let g = recipe(Some(&schema), &[], &json!("auto"), true, true)
            .unwrap()
            .unwrap();
        let result = check(g, "I should reason <about> this. </think>{\"x\":3}");
        assert!(result.is_ok(), "{result:?}");
    }
    #[test]
    fn tool_choice_parallel_and_optional_text_are_constrained() {
        let tools = vec![
            json!({"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"city":{"enum":["北京"]}},"required":["city"],"additionalProperties":false}}}),
        ];
        let call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"北京\"}}</tool_call>";
        let g = recipe(None, &tools, &json!("required"), false, false)
            .unwrap()
            .unwrap();
        assert!(check(g.clone(), call).is_ok());
        assert!(check(g.clone(), "plain text").is_err());
        assert!(check(g.clone(), &format!("{call}{call}")).is_err());
        assert!(check(g, &call.replace("北京", "bad")).is_err());
        let g = recipe(None, &tools, &json!("auto"), false, false)
            .unwrap()
            .unwrap();
        assert!(check(g.clone(), "Here is code <div>hello</div>").is_ok());
        assert!(check(g.clone(), "Ends in a partial marker <tool_").is_ok());
        let result = check(g.clone(), &format!("Looking up. {call} Done."));
        assert!(result.is_ok(), "{result:?}");
        assert!(check(g, &call.replace("lookup", "invalid")).is_err());
    }
    #[test]
    fn tool_local_references_resolve_against_parameter_schema() {
        let tools = vec![
            json!({"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","$defs":{"city":{"type":"string","enum":["北京"]}},
            "properties":{"city":{"$ref":"#/$defs/city"}},"required":["city"],"additionalProperties":false}}}),
        ];
        let g = recipe(None, &tools, &json!("required"), false, false)
            .unwrap()
            .unwrap();
        let call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"北京\"}}</tool_call>";
        assert!(check(g.clone(), call).is_ok());
        assert!(check(g, &call.replace("北京", "bad")).is_err());
    }
    #[test]
    fn grammar_and_schema_caches_return_independent_reusable_instances() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "count": {"type": "integer", "minimum": 1, "maximum": 10}
                    },
                    "required": ["path", "count"],
                    "additionalProperties": false
                }
            }
        })];
        let factory = Factory {
            raw: Vec::new(),
            eos: vec![261],
            bytes: OnceLock::new(),
            parser: OnceLock::from(Ok(ParserFactory::new_simple(
                &ApproximateTokEnv::single_byte_env(),
            )
            .unwrap())),
            grammars: Mutex::new(GrammarCache::default()),
            schemas: Mutex::new(SchemaCache::default()),
        };
        let compiled_a = factory.compile_tool_schemas(&tools).unwrap();
        let compiled_b = factory.compile_tool_schemas(&tools).unwrap();
        assert!(Arc::ptr_eq(
            &compiled_a["write_file"],
            &compiled_b["write_file"]
        ));
        assert!(
            compiled_a["write_file"]
                .get("#")
                .unwrap()
                .validate(&json!({"path": "a.rs", "count": 3}))
                .is_ok()
        );
        assert!(
            compiled_b["write_file"]
                .get("#")
                .unwrap()
                .validate(&json!({"path": "", "count": 99}))
                .is_err()
        );

        let (g, _) = recipe_for_validated(
            super::super::output::ToolFormat::Qwen,
            None,
            &tools,
            &json!("required"),
            false,
            false,
            true,
        )
        .unwrap();
        let g = g.unwrap();
        let mut c1 = factory.compile(g.clone(), "test").unwrap();
        let mut c2 = factory.compile(g, "test").unwrap();
        assert_eq!(factory.grammars.lock().unwrap().entries.len(), 1);
        let call = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"x\",\"count\":2}}</tool_call>";
        for b in call.bytes() {
            let m1 = c1.mask().unwrap();
            let m2 = c2.mask().unwrap();
            assert_ne!(m1[b as usize / 32] & (1 << (b % 32)), 0);
            assert_ne!(m2[b as usize / 32] & (1 << (b % 32)), 0);
            c1.consume(b as u32).unwrap();
            c2.consume(b as u32).unwrap();
        }
        assert_ne!(c1.mask().unwrap()[261 / 32] & (1 << (261 % 32)), 0);
        assert_ne!(c2.mask().unwrap()[261 / 32] & (1 << (261 % 32)), 0);
    }
}
mod dsml;
