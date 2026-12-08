//! Incremental model tool/reasoning formats into shared Chat Completions deltas.
mod dsml;
mod qwen;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolFormat {
    #[default]
    Qwen,
    DeepSeekV41,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputDelta {
    Content(String),
    Reasoning(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        arguments: String,
    },
}
impl OutputDelta {
    #[cfg(test)]
    pub fn into_value(self) -> Value {
        match self {
            Self::Content(text) => json!({"content": text}),
            Self::Reasoning(text) => json!({"reasoning_content": text}),
            Self::ToolCallStart { index, id, name } => {
                json!({"tool_calls":[{"index":index,"id":id,"type":"function","function":{"name":name,"arguments":""}}]})
            }
            Self::ToolCallArgs { index, arguments } => {
                json!({"tool_calls":[{"index":index,"function":{"arguments":arguments}}]})
            }
        }
    }
}

pub type CompiledSchemas = Arc<BTreeMap<String, Arc<jsonschema::ValidatorMap>>>;

#[derive(Default)]
pub struct Schemas {
    compiled: OnceLock<Result<CompiledSchemas>>,
}
impl Schemas {
    pub fn precompiled(compiled: CompiledSchemas) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(Ok(compiled));
        Self { compiled: cell }
    }
    fn get(
        &self,
        tools: &[Value],
        name: &str,
        pointer: &str,
    ) -> Result<Option<&jsonschema::Validator>> {
        let compiled = self.compiled.get_or_init(|| {
            let map = tools
                .iter()
                .map(|tool| {
                    let name = tool["function"]["name"]
                        .as_str()
                        .ok_or("Tool name missing")?;
                    let schema = &tool["function"]["parameters"];
                    let schema = if schema.is_null() {
                        &Value::Bool(true)
                    } else {
                        schema
                    };
                    let compiled = jsonschema::options()
                        .offline()
                        .build_map(schema)
                        .map_err(|e| e.to_string())?;
                    Ok((name.to_owned(), Arc::new(compiled)))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            Ok(Arc::new(map))
        });
        let compiled = compiled.as_ref().map_err(Clone::clone)?;
        Ok(compiled.get(name).and_then(|map| map.get(pointer)))
    }
    fn validate(&self, tools: &[Value], name: &str, arguments: &Value) -> Result<()> {
        self.get(tools, name, "#")?
            .ok_or("Missing tool schema")?
            .validate(arguments)
            .map_err(|e| e.to_string())
    }
}

type Result<T> = std::result::Result<T, String>;
type Controls<'a> = Option<&'a [std::ops::Range<usize>]>;

fn marker_at(controls: Controls<'_>, at: usize, marker: &str) -> bool {
    let Some(controls) = controls else {
        return true;
    };
    let range = if let Some(offset) = marker.find("｜DSML｜") {
        at + offset..at + offset + "｜DSML｜".len()
    } else if matches!(marker, "<think>" | "</think>") {
        at..at + marker.len()
    } else {
        return true;
    };
    controls
        .binary_search_by_key(&range.start, |r| r.start)
        .is_ok_and(|i| controls[i] == range)
}
fn find_marker(input: &str, controls: Controls<'_>, marker: &str) -> Option<usize> {
    input
        .match_indices(marker)
        .map(|(at, _)| at)
        .find(|&at| marker_at(controls, at, marker))
}
fn is_dsml_calls_prefix(text: &str, controls: Controls<'_>) -> bool {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if !(dsml::CLOSE.starts_with(trimmed) || dsml::INVOKE.starts_with(trimmed)) {
        return false;
    }
    if let Some(offset) = trimmed.find("｜DSML｜") {
        let Some(controls) = controls else {
            return true;
        };
        let start = text.len() - trimmed.len();
        let range = start + offset..start + offset + "｜DSML｜".len();
        controls
            .binary_search_by_key(&range.start, |r| r.start)
            .is_ok_and(|i| controls[i] == range)
    } else {
        true
    }
}
fn suffix_hold<'a>(input: &str, needles: impl IntoIterator<Item = &'a str>) -> usize {
    needles
        .into_iter()
        .flat_map(|s| {
            (1..s.len())
                .filter(|&n| s.is_char_boundary(n))
                .map(move |n| &s[..n])
        })
        .filter(|prefix| input.ends_with(prefix))
        .map(str::len)
        .max()
        .unwrap_or(0)
}

pub struct Output {
    format: ToolFormat,
    dsml_calls: bool,
    dsml_call: Option<dsml::Call>,
    qwen_call: Option<qwen::Call>,
    schemas: Schemas,
    pending: String,
    controls: Option<Vec<std::ops::Range<usize>>>,
    reasoning: bool,
    in_tool: bool,
    pub stopped: bool,
    pub incomplete_call: bool,
    pub content: String,
    pub reasoning_content: String,
    pub calls: Vec<Value>,
    tools: Vec<Value>,
    stops: Vec<String>,
    call_prefix: String,
    streamed_call: Option<(String, String)>,
    cursor: usize,
    content_spans: VecDeque<std::ops::Range<usize>>,
    structured: bool,
    json_started: bool,
    constrained_tools: bool,
}
impl Output {
    pub fn new(thinking: bool, tools: Vec<Value>, stops: Vec<String>, id: &str) -> Self {
        Self {
            format: ToolFormat::Qwen,
            dsml_calls: false,
            dsml_call: None,
            qwen_call: None,
            schemas: Schemas::default(),
            pending: String::new(),
            controls: None,
            reasoning: thinking,
            in_tool: false,
            stopped: false,
            incomplete_call: false,
            content: String::new(),
            reasoning_content: String::new(),
            calls: vec![],
            tools,
            stops,
            call_prefix: id.into(),
            streamed_call: None,
            cursor: 0,
            content_spans: VecDeque::new(),
            structured: false,
            json_started: false,
            constrained_tools: false,
        }
    }
    pub fn precompiled_schemas(&mut self, schemas: CompiledSchemas) {
        self.schemas = Schemas::precompiled(schemas);
    }
    pub fn structured_json(&mut self, enabled: bool) {
        self.structured = enabled;
    }
    pub fn tool_format(&mut self, format: ToolFormat) {
        self.format = format;
    }
    pub fn constrained_tools(&mut self, enabled: bool) {
        self.constrained_tools = enabled;
    }
    pub fn token_boundaries(&mut self) {
        self.controls = Some(Vec::new());
    }
    #[cfg(test)]
    pub fn push_token(&mut self, text: &str, special: Option<&str>) -> Result<Vec<Value>> {
        Ok(self
            .push_token_typed(text, special)?
            .into_iter()
            .map(OutputDelta::into_value)
            .collect())
    }
    pub fn push_token_typed(
        &mut self,
        text: &str,
        special: Option<&str>,
    ) -> Result<Vec<OutputDelta>> {
        if let (Some(controls), Some(spelling)) = (&mut self.controls, special) {
            let start = text
                .strip_suffix(spelling)
                .ok_or("Decoded control token does not end at its token boundary")?
                .len();
            controls.push(self.pending.len() + start..self.pending.len() + text.len());
        }
        self.push_typed(text, false)
    }
    #[cfg(test)]
    pub fn push(&mut self, text: &str, final_chunk: bool) -> Result<Vec<Value>> {
        Ok(self
            .push_typed(text, final_chunk)?
            .into_iter()
            .map(OutputDelta::into_value)
            .collect())
    }
    pub fn push_typed(&mut self, text: &str, final_chunk: bool) -> Result<Vec<OutputDelta>> {
        // Fast path: plain text with no pending prefix, no stops, no markers, no tool state.
        if !self.stopped
            && !self.in_tool
            && !self.dsml_calls
            && self.stops.is_empty()
            && self.pending.is_empty()
            && self.controls.as_ref().is_none_or(Vec::is_empty)
            && !text.is_empty()
            && !(self.structured && !self.reasoning && !self.json_started)
            && (self.json_started
                || (!text.contains('<')
                    && (self.format != ToolFormat::DeepSeekV41 || !text.contains('\n'))))
        {
            let mut deltas = Vec::with_capacity(1);
            self.emit_text(text, &mut deltas);
            self.cursor += text.len();
            return Ok(deltas);
        }
        self.pending.push_str(text);
        let mut deltas = vec![];
        loop {
            if self.stopped {
                self.pending.clear();
                break;
            }
            let stop = self
                .stops
                .iter()
                .filter_map(|s| self.pending.find(s).map(|at| (at, s.len())))
                .min_by_key(|x| x.0);
            let stop_limit = match stop {
                Some((at, _)) => at,
                None if final_chunk => self.pending.len(),
                None => {
                    self.pending.len()
                        - suffix_hold(&self.pending, self.stops.iter().map(String::as_str))
                }
            };
            // Once a constrained JSON body starts, all tags inside its strings
            // are data. Thinking and tool envelopes are parsed before that body.
            if self.structured
                && !self.reasoning
                && !self.in_tool
                && (self.json_started || self.pending.trim_start().starts_with(|c: char| c != '<'))
            {
                self.json_started = true;
                let text = self.pending[..stop_limit].to_owned();
                self.emit_text(&text, &mut deltas);
                if stop.is_some() {
                    self.pending.clear();
                    self.stopped = true;
                } else {
                    self.drain(text.len());
                }
                break;
            }
            if let Some(dsml_call) = self.dsml_call.as_mut() {
                let limit = stop_limit;
                let flush = final_chunk || stop.is_some();
                let (consumed, event) =
                    dsml_call.advance(&self.pending[..limit], self.controls.as_deref(), flush)?;
                let waiting = event.is_none();
                self.drain(consumed);
                match event {
                    Some(dsml::Event::Begin(name)) => self.stream_call(&name, "", &mut deltas)?,
                    Some(dsml::Event::Arguments(fragment)) => {
                        self.argument_delta(&fragment, &mut deltas)?
                    }
                    Some(dsml::Event::End) => {
                        let (name, arguments) = self
                            .streamed_call
                            .as_ref()
                            .ok_or("DSML tool call ended before function name")?;
                        if self.constrained_tools {
                            let value: Value =
                                serde_json::from_str(arguments).map_err(|e| e.to_string())?;
                            self.schemas.validate(&self.tools, name, &value)?;
                        }
                        self.calls.push(json!({"id":format!("call_{}_{}",self.call_prefix,self.calls.len()),"type":"function","function":{"name":name,"arguments":arguments}}));
                        self.streamed_call = None;
                        self.dsml_call = None;
                        self.in_tool = false;
                    }
                    None => {}
                }
                if consumed == 0 && waiting {
                    if stop.is_some() {
                        self.pending.clear();
                        self.stopped = true;
                    }
                    break;
                }
                continue;
            }
            if self.in_tool {
                let limit = stop_limit;
                let qwen_call = self.qwen_call.get_or_insert_with(qwen::Call::default);
                let event = qwen_call.advance(
                    &self.pending,
                    limit,
                    &self.tools,
                    &self.schemas,
                    self.constrained_tools,
                )?;
                match event {
                    Some(qwen::Event::Begin(name)) => {
                        self.stream_call(&name, "", &mut deltas)?;
                        continue;
                    }
                    Some(qwen::Event::Arguments(fragment)) => {
                        self.argument_delta(&fragment, &mut deltas)?;
                        continue;
                    }
                    Some(qwen::Event::End {
                        raw_end,
                        validated_json,
                    }) => {
                        let (name, arguments) = self
                            .streamed_call
                            .as_ref()
                            .ok_or("Tool call ended before function name")?;
                        let final_args = validated_json.as_deref().unwrap_or(arguments.as_str());
                        if self.constrained_tools && validated_json.is_none() {
                            let value: Value =
                                serde_json::from_str(final_args).map_err(|e| e.to_string())?;
                            self.schemas.validate(&self.tools, name, &value)?;
                        }
                        self.calls.push(json!({
                            "id": format!("call_{}_{}", self.call_prefix, self.calls.len()),
                            "type": "function",
                            "function": {"name": name, "arguments": final_args}
                        }));
                        self.drain(raw_end + "</tool_call>".len());
                        self.in_tool = false;
                        self.qwen_call = None;
                        self.streamed_call = None;
                        continue;
                    }
                    None => {
                        if stop.is_some() {
                            self.pending.clear();
                            self.qwen_call = None;
                            self.stopped = true;
                        }
                        break;
                    }
                }
            }
            let markers: &[&str] = if self.format == ToolFormat::DeepSeekV41
                && !self.tools.is_empty()
                && !self.reasoning
            {
                if self.dsml_calls {
                    &[dsml::INVOKE, dsml::CLOSE]
                } else if self.constrained_tools {
                    &[
                        "\n\n<｜DSML｜ calls>",
                        dsml::OPEN,
                        "<tool_call>",
                        "<think>",
                        "</think>",
                    ]
                } else {
                    &["\n\n<｜DSML｜ calls>", dsml::OPEN, "<think>", "</think>"]
                }
            } else if self.tools.is_empty() || self.format == ToolFormat::DeepSeekV41 {
                &["<think>", "</think>"]
            } else {
                &["<tool_call>", "<think>", "</think>"]
            };
            let marker = markers
                .iter()
                .filter_map(|tag| {
                    find_marker(&self.pending, self.controls.as_deref(), tag).map(|at| (at, *tag))
                })
                .min_by_key(|x| x.0);
            if let Some((at, _)) = stop.filter(|(at, _)| marker.is_none_or(|(m, _)| *at <= m)) {
                let before = self.pending[..at].to_owned();
                if self.dsml_calls {
                    if !is_dsml_calls_prefix(&before, self.controls.as_deref()) {
                        return Err("Unexpected text inside DSML calls".into());
                    }
                } else {
                    self.emit_text(&before, &mut deltas);
                }
                self.pending.clear();
                self.stopped = true;
                break;
            }
            if let Some((at, tag)) = marker.filter(|(at, _)| *at < stop_limit) {
                let before = self.pending[..at].to_owned();
                if self.dsml_calls {
                    if !before.trim().is_empty() {
                        return Err("Unexpected text inside DSML calls".into());
                    }
                } else {
                    self.emit_text(&before, &mut deltas);
                }
                self.drain(at + tag.len());
                match tag {
                    dsml::OPEN | "\n\n<｜DSML｜ calls>" => self.dsml_calls = true,
                    dsml::CLOSE => self.dsml_calls = false,
                    dsml::INVOKE => {
                        self.dsml_call = Some(dsml::Call::default());
                        self.in_tool = true;
                    }
                    "<tool_call>" if self.reasoning => {
                        return Err("Tool call inside reasoning".into());
                    }
                    "<tool_call>" => {
                        self.qwen_call = Some(qwen::Call::default());
                        self.in_tool = true;
                    }
                    "<think>" => self.reasoning = true,
                    "</think>" => self.reasoning = false,
                    _ => unreachable!(),
                }
                continue;
            }
            // Withhold the longest suffix which might become a marker or stop.
            let hold = if final_chunk {
                0
            } else {
                suffix_hold(
                    &self.pending,
                    markers
                        .iter()
                        .copied()
                        .chain(self.stops.iter().map(String::as_str)),
                )
            };
            let n = self.pending.len() - hold;
            let text = self.pending[..n].to_owned();
            if self.dsml_calls {
                let allowed = if final_chunk {
                    is_dsml_calls_prefix(&text, self.controls.as_deref())
                } else {
                    text.trim().is_empty()
                };
                if !allowed {
                    return Err("Unexpected text inside DSML calls".into());
                }
            } else {
                self.emit_text(&text, &mut deltas);
            }
            self.drain(n);
            break;
        }
        Ok(deltas)
    }
    fn emit_text(&mut self, text: &str, deltas: &mut Vec<OutputDelta>) {
        if text.is_empty() {
            return;
        }
        if self.reasoning {
            self.reasoning_content.push_str(text);
            deltas.push(OutputDelta::Reasoning(text.to_owned()));
        } else {
            self.content_spans
                .push_back(self.cursor..self.cursor + text.len());
            self.content.push_str(text);
            deltas.push(OutputDelta::Content(text.to_owned()));
        }
    }
    fn drain(&mut self, bytes: usize) {
        if let Some(controls) = &mut self.controls {
            controls.retain(|r| r.end > bytes);
            for range in controls {
                range.start = range.start.saturating_sub(bytes);
                range.end -= bytes;
            }
        }
        self.pending.drain(..bytes);
        self.cursor += bytes;
    }
    pub fn take_content_span(&mut self) -> Option<std::ops::Range<usize>> {
        self.content_spans.pop_front()
    }
    pub fn is_reasoning(&self) -> bool {
        let mut reasoning = self.reasoning;
        if !self.pending.is_empty() && !self.in_tool && !self.dsml_calls && !self.json_started {
            let mut offset = 0;
            let controls = self.controls.as_deref();
            while offset < self.pending.len() {
                let next = ["<think>", "</think>"]
                    .into_iter()
                    .filter_map(|tag| {
                        self.pending[offset..]
                            .match_indices(tag)
                            .map(|(at, _)| offset + at)
                            .find(|&at| marker_at(controls, at, tag))
                            .map(|at| (at, tag))
                    })
                    .min_by_key(|x| x.0);
                let Some((at, tag)) = next else {
                    break;
                };
                reasoning = tag == "<think>";
                offset = at + tag.len();
            }
        }
        reasoning
    }
    pub fn processed_bytes(&self) -> usize {
        self.cursor
    }
    fn stream_call(
        &mut self,
        name: &str,
        arguments: &str,
        deltas: &mut Vec<OutputDelta>,
    ) -> Result<()> {
        let index = self.calls.len();
        let previous = if let Some((previous_name, previous)) = &self.streamed_call {
            if previous_name != name || !arguments.starts_with(previous) {
                return Err("Tool argument prefix changed during streaming".into());
            }
            previous.len()
        } else {
            deltas.push(OutputDelta::ToolCallStart {
                index,
                id: format!("call_{}_{}", self.call_prefix, index),
                name: name.to_owned(),
            });
            self.streamed_call = Some((name.into(), String::new()));
            0
        };
        if arguments.len() > previous {
            self.argument_delta(&arguments[previous..], deltas)?;
        }
        Ok(())
    }
    fn argument_delta(&mut self, fragment: &str, deltas: &mut Vec<OutputDelta>) -> Result<()> {
        let (_, arguments) = self
            .streamed_call
            .as_mut()
            .ok_or("Tool argument before name")?;
        arguments.push_str(fragment);
        deltas.push(OutputDelta::ToolCallArgs {
            index: self.calls.len(),
            arguments: fragment.to_owned(),
        });
        Ok(())
    }
    #[cfg(test)]
    pub fn finish(
        &mut self,
        exhausted: bool,
        choice: &Value,
        parallel: bool,
    ) -> Result<Vec<Value>> {
        Ok(self
            .finish_typed(exhausted, choice, parallel)?
            .into_iter()
            .map(OutputDelta::into_value)
            .collect())
    }
    pub fn finish_typed(
        &mut self,
        exhausted: bool,
        choice: &Value,
        parallel: bool,
    ) -> Result<Vec<OutputDelta>> {
        let deltas = self.push_typed("", true)?;
        if self.in_tool {
            if let Some((name, arguments)) = &self.streamed_call {
                // Preserve exactly the prefix already delivered by SSE. A length
                // stop is still reported as length; clients must not execute it
                // blindly, but can replay the call with a tool error to recover.
                if exhausted || !self.constrained_tools {
                    self.calls.push(
                        json!({"id":format!("call_{}_{}",self.call_prefix,self.calls.len()),
                        "type":"function","function":{"name":name,"arguments":arguments}}),
                    );
                    self.in_tool = false;
                    self.qwen_call = None;
                    self.incomplete_call = true;
                    self.streamed_call = None;
                } else {
                    return Err("Model emitted an incomplete tool call".into());
                }
            } else if !exhausted {
                return Err("Model emitted an incomplete tool call".into());
            }
        }
        if self.dsml_calls {
            if self.constrained_tools && !exhausted {
                return Err("Incomplete DSML calls envelope".into());
            }
            self.incomplete_call = true;
        }
        if !parallel && self.calls.len() > 1 {
            return Err("Model emitted multiple calls with parallel_tool_calls=false".into());
        }
        if !exhausted && !self.stopped {
            if (choice == "required" || choice.is_object()) && self.calls.is_empty() {
                return Err("Model did not satisfy required tool_choice".into());
            }
            if choice == "none" && !self.calls.is_empty() {
                return Err("Model emitted a tool call with tool_choice=none".into());
            }
        }
        Ok(deltas)
    }
    pub fn message(&self) -> Value {
        let mut message = json!({"role":"assistant", "content":if self.content.is_empty() { Value::Null } else { json!(self.content) }});
        if !self.reasoning_content.is_empty() {
            message["reasoning_content"] = json!(self.reasoning_content);
        }
        if !self.calls.is_empty() {
            message["tool_calls"] = json!(self.calls);
        }
        message
    }
    pub fn finish_reason(&self, exhausted: bool) -> &'static str {
        if exhausted || self.incomplete_call {
            "length"
        } else if !self.calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        }
    }
}
#[cfg(test)]
fn json_value_end(text: &str) -> Option<usize> {
    let mut parser = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    parser.next()?.ok()?;
    Some(parser.byte_offset())
}
#[cfg(test)]
fn json_fields(body: &str) -> Option<(Option<String>, Option<&str>)> {
    let mut rest = body.trim_start().strip_prefix('{')?.trim_start();
    let mut name = None;
    let mut arguments = None;
    loop {
        let end = json_value_end(rest)?;
        let key: String = serde_json::from_str(&rest[..end]).ok()?;
        rest = rest[end..].trim_start().strip_prefix(':')?.trim_start();
        let end = json_value_end(rest);
        if key == "name" {
            name = end.and_then(|n| serde_json::from_str(&rest[..n]).ok());
        }
        if key == "arguments" {
            arguments = Some(&rest[..end.unwrap_or(rest.len())]);
        }
        let Some(end) = end else { break };
        rest = rest[end..].trim_start();
        let Some(next) = rest.strip_prefix(',') else {
            break;
        };
        rest = next.trim_start();
        if rest.is_empty() {
            break;
        }
    }
    Some((name, arguments))
}
fn parameter_value(
    value: &str,
    schema: &Value,
    validator: Option<&jsonschema::Validator>,
) -> Result<Value> {
    let parsed = if schema["type"] == "string" {
        json!(value)
    } else {
        match serde_json::from_str::<Value>(value) {
            Ok(v) if validator.is_none_or(|validator| validator.is_valid(&v)) => v,
            _ => json!(value),
        }
    };
    Ok(parsed)
}
#[cfg(test)]
struct ParsedCall {
    id: String,
    name: String,
    arguments: String,
}
#[cfg(test)]
impl ParsedCall {
    fn into_value(self) -> Value {
        json!({"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
}
#[cfg(test)]
fn parse_call(
    body: &str,
    tools: &[Value],
    id: &str,
    constrained: bool,
    schemas: &Schemas,
) -> Result<ParsedCall> {
    let body = body.trim();
    if body.starts_with('{') {
        let raw = body;
        let (name, raw_arguments) = json_fields(raw).ok_or("Invalid JSON tool fields")?;
        let name = name.ok_or("Tool name missing")?;
        let raw_arguments = raw_arguments.ok_or("Missing JSON arguments")?;
        if constrained {
            let arguments: Value = serde_json::from_str(raw_arguments)
                .map_err(|e| format!("Invalid JSON tool arguments: {e}"))?;
            tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .ok_or("Undeclared tool")?;
            schemas.validate(tools, &name, &arguments)?;
        }
        return Ok(ParsedCall {
            id: id.into(),
            name,
            arguments: raw_arguments.into(),
        });
    }
    let rest = body
        .strip_prefix("<function=")
        .ok_or("Tool call needs <function=...>")?;
    let (name, rest) = rest
        .split_once('>')
        .ok_or("Missing function name delimiter")?;
    let tool = tools
        .iter()
        .find(|t| t["function"]["name"] == name)
        .unwrap_or(&Value::Null);
    if constrained && tool.is_null() {
        return Err(format!("Undeclared tool {name}"));
    }
    let schema = &tool["function"]["parameters"];
    let mut rest = rest.trim_start();
    let mut arguments = serde_json::Map::new();
    while let Some(parameters) = rest.strip_prefix("<parameter=") {
        let (key, value) = parameters
            .split_once('>')
            .ok_or("Missing parameter delimiter")?;
        let (value, tail) = value
            .split_once("</parameter>")
            .ok_or("Missing closing parameter tag")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        if key.is_empty() || arguments.contains_key(key) {
            return Err("Empty or duplicate tool parameter".into());
        }
        let parameter_schema = &schema["properties"][key];
        let pointer = format!("#/properties/{}", key.replace('~', "~0").replace('/', "~1"));
        let parsed = parameter_value(value, parameter_schema, schemas.get(tools, name, &pointer)?)
            .map_err(|e| format!("Parameter {key}: {e}"))?;
        arguments.insert(key.to_owned(), parsed);
        rest = tail.trim_start();
    }
    if rest != "</function>" {
        return Err("Unexpected text inside tool call".into());
    }
    let arguments = Value::Object(arguments);
    if constrained {
        schemas.validate(tools, name, &arguments)?;
    }
    Ok(ParsedCall {
        id: id.into(),
        name: name.into(),
        arguments: serde_json::to_string(&arguments).map_err(|e| e.to_string())?,
    })
}

#[cfg(test)]
#[path = "output_tests.rs"]
mod tests;
