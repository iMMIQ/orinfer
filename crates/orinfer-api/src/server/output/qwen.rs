//! O(N) incremental Qwen XML and JSON tool-call parsers.
use super::{Result, Schemas, parameter_value};
use serde_json::Value;
use std::collections::BTreeSet;

const TOOL_END: &str = "</tool_call>";
const PARAM_END: &str = "</parameter>";

pub(super) enum Event {
    Begin(String),
    Arguments(String),
    End {
        raw_end: usize,
        validated_json: Option<String>,
    },
}

#[derive(Default)]
pub(super) enum Call {
    #[default]
    Undecided,
    Json(JsonCall),
    Xml(XmlCall),
}

impl Call {
    pub fn advance(
        &mut self,
        pending: &str,
        limit: usize,
        tools: &[Value],
        schemas: &Schemas,
        constrained: bool,
    ) -> Result<Option<Event>> {
        let slice = &pending[..limit];
        if matches!(self, Self::Undecided) {
            let trimmed = slice.trim_start();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let prefix = slice.len() - trimmed.len();
            if trimmed.starts_with('{') {
                *self = Self::Json(JsonCall::new(prefix));
            } else if trimmed.starts_with("<function=") {
                *self = Self::Xml(XmlCall::new(prefix));
            } else if "<function=".starts_with(trimmed) {
                return Ok(None);
            } else if let Some(end) = slice.find(TOOL_END) {
                let _ = end;
                return Err("Tool call needs <function=...>".into());
            } else {
                return Ok(None);
            }
        }
        match self {
            Self::Json(call) => call.advance(pending, limit, tools, schemas, constrained),
            Self::Xml(call) => call.advance(pending, limit, tools, schemas, constrained),
            Self::Undecided => unreachable!(),
        }
    }
}

pub(super) struct JsonCall {
    start: usize,
    pos: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
    // Top-level object field tracking (at depth == 1)
    stage: JsonFieldStage,
    current_key: Option<String>,
    token_start: usize,
    name: Option<String>,
    args_start: Option<usize>,
    args_end: Option<usize>,
    object_end: Option<usize>,
    begun: bool,
    emitted_to: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonFieldStage {
    ExpectKeyOrEnd,
    InKey,
    ExpectColon,
    ExpectValue,
    InPrimitiveValue,
    InCompositeValue,
    ExpectCommaOrEnd,
}

impl JsonCall {
    fn new(start: usize) -> Self {
        Self {
            start,
            pos: start + 1,
            depth: 1,
            in_string: false,
            escaped: false,
            stage: JsonFieldStage::ExpectKeyOrEnd,
            current_key: None,
            token_start: start + 1,
            name: None,
            args_start: None,
            args_end: None,
            object_end: None,
            begun: false,
            emitted_to: 0,
        }
    }

    fn scan(&mut self, bytes: &[u8]) {
        while self.pos < bytes.len() && self.object_end.is_none() {
            let b = bytes[self.pos];
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                    let end = self.pos + 1;
                    if self.depth == 1 {
                        if self.stage == JsonFieldStage::InKey {
                            if let Ok(s) = std::str::from_utf8(&bytes[self.token_start..end]) {
                                self.current_key = serde_json::from_str::<String>(s).ok();
                            }
                            self.stage = JsonFieldStage::ExpectColon;
                        } else if self.stage == JsonFieldStage::InCompositeValue {
                            self.finish_field_value(bytes, end);
                            self.stage = JsonFieldStage::ExpectCommaOrEnd;
                        }
                    }
                }
                self.pos += 1;
                continue;
            }
            if self.depth == 1 {
                match self.stage {
                    JsonFieldStage::ExpectKeyOrEnd => match b {
                        b' ' | b'\t' | b'\r' | b'\n' => {}
                        b'"' => {
                            self.in_string = true;
                            self.token_start = self.pos;
                            self.stage = JsonFieldStage::InKey;
                        }
                        b'}' => {
                            self.depth = 0;
                            self.object_end = Some(self.pos + 1);
                        }
                        _ => {}
                    },
                    JsonFieldStage::InKey => {}
                    JsonFieldStage::ExpectColon => match b {
                        b' ' | b'\t' | b'\r' | b'\n' => {}
                        b':' => {
                            self.stage = JsonFieldStage::ExpectValue;
                        }
                        _ => {}
                    },
                    JsonFieldStage::ExpectValue => match b {
                        b' ' | b'\t' | b'\r' | b'\n' => {}
                        b'"' => {
                            self.token_start = self.pos;
                            if self.current_key.as_deref() == Some("arguments") {
                                self.args_start = Some(self.pos);
                            }
                            self.in_string = true;
                            self.stage = JsonFieldStage::InCompositeValue;
                        }
                        b'{' | b'[' => {
                            self.token_start = self.pos;
                            if self.current_key.as_deref() == Some("arguments") {
                                self.args_start = Some(self.pos);
                            }
                            self.depth += 1;
                            self.stage = JsonFieldStage::InCompositeValue;
                        }
                        _ => {
                            self.token_start = self.pos;
                            if self.current_key.as_deref() == Some("arguments") {
                                self.args_start = Some(self.pos);
                            }
                            self.stage = JsonFieldStage::InPrimitiveValue;
                        }
                    },
                    JsonFieldStage::InPrimitiveValue => match b {
                        b',' => {
                            self.finish_field_value(bytes, self.pos);
                            self.stage = JsonFieldStage::ExpectKeyOrEnd;
                        }
                        b'}' => {
                            self.finish_field_value(bytes, self.pos);
                            self.depth = 0;
                            self.object_end = Some(self.pos + 1);
                        }
                        b' ' | b'\t' | b'\r' | b'\n' => {
                            self.finish_field_value(bytes, self.pos);
                            self.stage = JsonFieldStage::ExpectCommaOrEnd;
                        }
                        _ => {}
                    },
                    JsonFieldStage::InCompositeValue => {}
                    JsonFieldStage::ExpectCommaOrEnd => match b {
                        b' ' | b'\t' | b'\r' | b'\n' => {}
                        b',' => {
                            self.stage = JsonFieldStage::ExpectKeyOrEnd;
                        }
                        b'}' => {
                            self.depth = 0;
                            self.object_end = Some(self.pos + 1);
                        }
                        _ => {}
                    },
                }
            } else {
                match b {
                    b'"' => self.in_string = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 1 && self.stage == JsonFieldStage::InCompositeValue {
                            self.finish_field_value(bytes, self.pos + 1);
                            self.stage = JsonFieldStage::ExpectCommaOrEnd;
                        }
                    }
                    _ => {}
                }
            }
            self.pos += 1;
        }
    }

    fn finish_field_value(&mut self, bytes: &[u8], end: usize) {
        if self.current_key.as_deref() == Some("name")
            && let Ok(s) = std::str::from_utf8(&bytes[self.token_start..end])
        {
            self.name = serde_json::from_str::<String>(s).ok();
        } else if self.current_key.as_deref() == Some("arguments") {
            self.args_end = Some(end);
        }
        self.current_key = None;
    }

    fn advance(
        &mut self,
        pending: &str,
        limit: usize,
        tools: &[Value],
        schemas: &Schemas,
        constrained: bool,
    ) -> Result<Option<Event>> {
        let slice = &pending[..limit];
        self.scan(slice.as_bytes());
        if !self.begun
            && let Some(name) = self.name.clone()
        {
            self.begun = true;
            if let Some(args_start) = self.args_start {
                self.emitted_to = args_start;
            }
            return Ok(Some(Event::Begin(name)));
        }
        if self.begun
            && let Some(args_start) = self.args_start
        {
            if self.emitted_to < args_start {
                self.emitted_to = args_start;
            }
            let avail_end = self.args_end.unwrap_or(self.pos).min(slice.len());
            if avail_end > self.emitted_to {
                let fragment = slice[self.emitted_to..avail_end].to_owned();
                self.emitted_to = avail_end;
                return Ok(Some(Event::Arguments(fragment)));
            }
        }
        if let Some(obj_end) = self.object_end {
            let tail = slice[obj_end..].trim_start();
            if tail.starts_with(TOOL_END) {
                let raw_end = slice.len() - tail.len();
                let raw = slice[self.start..obj_end].trim();
                let name = self.name.as_deref().ok_or("Tool name missing")?;
                let (args_start, args_end) = self
                    .args_start
                    .zip(self.args_end)
                    .ok_or("Missing JSON arguments")?;
                let raw_arguments = &slice[args_start..args_end];
                if constrained {
                    let arguments: Value = serde_json::from_str(raw_arguments)
                        .map_err(|e| format!("Invalid JSON tool arguments: {e}"))?;
                    tools
                        .iter()
                        .find(|t| t["function"]["name"] == name)
                        .ok_or("Undeclared tool")?;
                    schemas.validate(tools, name, &arguments)?;
                } else {
                    // Sanity check the outer JSON object is syntactically valid like json_fields/call_end.
                    let _: Value =
                        serde_json::from_str(raw).map_err(|_| "Invalid JSON tool fields")?;
                }
                return Ok(Some(Event::End {
                    raw_end,
                    validated_json: Some(raw_arguments.to_owned()),
                }));
            }
        }
        Ok(None)
    }
}

#[derive(Default)]
enum XmlStage {
    #[default]
    FunctionHeader,
    OpenBrace,
    Parameter,
    StringValue {
        leading_nl_checked: bool,
    },
    TypedValue {
        key: String,
        scanned: usize,
    },
    AfterFunction,
}

pub(super) struct XmlCall {
    cursor: usize,
    stage: XmlStage,
    name: String,
    param_count: usize,
    seen_keys: BTreeSet<String>,
}

impl XmlCall {
    fn new(start: usize) -> Self {
        Self {
            cursor: start,
            stage: XmlStage::FunctionHeader,
            name: String::new(),
            param_count: 0,
            seen_keys: BTreeSet::new(),
        }
    }

    fn advance(
        &mut self,
        pending: &str,
        limit: usize,
        tools: &[Value],
        schemas: &Schemas,
        constrained: bool,
    ) -> Result<Option<Event>> {
        let slice = &pending[..limit];
        let tool_end = slice.find(TOOL_END);
        let body_end = tool_end.unwrap_or(slice.len());
        let body = &slice[..body_end];
        loop {
            match &mut self.stage {
                XmlStage::FunctionHeader => {
                    let rest = &body[self.cursor..];
                    let Some(after) = rest.strip_prefix("<function=") else {
                        if tool_end.is_some() {
                            return Err("Tool call needs <function=...>".into());
                        }
                        return Ok(None);
                    };
                    let Some((name, _)) = after.split_once('>') else {
                        if tool_end.is_some() {
                            return Err("Missing function name delimiter".into());
                        }
                        return Ok(None);
                    };
                    self.name = name.to_owned();
                    self.cursor += "<function=".len() + name.len() + 1;
                    self.stage = XmlStage::OpenBrace;
                    return Ok(Some(Event::Begin(self.name.clone())));
                }
                XmlStage::OpenBrace => {
                    self.stage = XmlStage::Parameter;
                    return Ok(Some(Event::Arguments("{".into())));
                }
                XmlStage::Parameter => {
                    let rest = body[self.cursor..].trim_start();
                    self.cursor = body.len() - rest.len();
                    if rest.starts_with("</function>") {
                        self.cursor += "</function>".len();
                        self.stage = XmlStage::AfterFunction;
                        return Ok(Some(Event::Arguments("}".into())));
                    }
                    if let Some(after) = rest.strip_prefix("<parameter=") {
                        let Some((key, _)) = after.split_once('>') else {
                            if tool_end.is_some() {
                                return Err("Missing parameter delimiter".into());
                            }
                            return Ok(None);
                        };
                        let key = key.to_owned();
                        if key.is_empty() || !self.seen_keys.insert(key.clone()) {
                            return Err("Empty or duplicate tool parameter".into());
                        }
                        self.cursor += "<parameter=".len() + key.len() + 1;
                        let tool = tools
                            .iter()
                            .find(|t| t["function"]["name"] == self.name)
                            .unwrap_or(&Value::Null);
                        let is_string =
                            tool["function"]["parameters"]["properties"][&key]["type"] == "string";
                        if is_string {
                            let prefix = format!(
                                "{}{}:\"",
                                if self.param_count > 0 { "," } else { "" },
                                serde_json::to_string(&key).map_err(|e| e.to_string())?
                            );
                            self.stage = XmlStage::StringValue {
                                leading_nl_checked: false,
                            };
                            return Ok(Some(Event::Arguments(prefix)));
                        }
                        self.stage = XmlStage::TypedValue {
                            key,
                            scanned: self.cursor,
                        };
                        continue;
                    }
                    if tool_end.is_some() {
                        return Err("Unexpected text inside tool call".into());
                    }
                    return Ok(None);
                }
                XmlStage::StringValue { leading_nl_checked } => {
                    if !*leading_nl_checked {
                        let rest = &body[self.cursor..];
                        if rest.is_empty() {
                            if tool_end.is_some() {
                                return Err("Missing closing parameter tag".into());
                            }
                            return Ok(None);
                        }
                        if rest.starts_with('\n') {
                            self.cursor += 1;
                        }
                        *leading_nl_checked = true;
                    }
                    let rest = &body[self.cursor..];
                    if let Some(rel_end) = rest.find(PARAM_END) {
                        let raw = &rest[..rel_end];
                        let raw = raw.strip_suffix('\n').unwrap_or(raw);
                        let encoded = serde_json::to_string(raw).map_err(|e| e.to_string())?;
                        // Strip leading quote, keep closing quote.
                        let fragment = encoded[1..].to_owned();
                        self.cursor += rel_end + PARAM_END.len();
                        self.param_count += 1;
                        self.stage = XmlStage::Parameter;
                        return Ok(Some(Event::Arguments(fragment)));
                    }
                    if tool_end.is_some() {
                        return Err("Missing closing parameter tag".into());
                    }
                    let hold = (1..PARAM_END.len())
                        .filter(|&n| rest.ends_with(&PARAM_END[..n]))
                        .max()
                        .unwrap_or(0);
                    let mut safe_len = rest.len() - hold;
                    // Hold a single trailing '\n' in case </parameter> immediately follows.
                    if rest[..safe_len].ends_with('\n') {
                        safe_len -= 1;
                    }
                    if safe_len == 0 {
                        return Ok(None);
                    }
                    let chunk = &rest[..safe_len];
                    let encoded = serde_json::to_string(chunk).map_err(|e| e.to_string())?;
                    let fragment = encoded[1..encoded.len() - 1].to_owned();
                    self.cursor += safe_len;
                    return Ok(Some(Event::Arguments(fragment)));
                }
                XmlStage::TypedValue { key, scanned } => {
                    let search_from = (*scanned)
                        .saturating_sub(PARAM_END.len() - 1)
                        .max(self.cursor);
                    let Some(rel_end) = body[search_from..].find(PARAM_END) else {
                        *scanned = body.len();
                        if tool_end.is_some() {
                            return Err("Missing closing parameter tag".into());
                        }
                        return Ok(None);
                    };
                    let end = search_from + rel_end;
                    let key = std::mem::take(key);
                    let raw = &body[self.cursor..end];
                    let raw = raw.strip_prefix('\n').unwrap_or(raw);
                    let raw = raw.strip_suffix('\n').unwrap_or(raw);
                    let tool = tools
                        .iter()
                        .find(|t| t["function"]["name"] == self.name)
                        .unwrap_or(&Value::Null);
                    let schema = &tool["function"]["parameters"]["properties"][&key];
                    let pointer =
                        format!("#/properties/{}", key.replace('~', "~0").replace('/', "~1"));
                    let parsed =
                        parameter_value(raw, schema, schemas.get(tools, &self.name, &pointer)?)
                            .map_err(|e| format!("Parameter {key}: {e}"))?;
                    let fragment = format!(
                        "{}{}:{}",
                        if self.param_count > 0 { "," } else { "" },
                        serde_json::to_string(&key).map_err(|e| e.to_string())?,
                        parsed
                    );
                    self.cursor = end + PARAM_END.len();
                    self.param_count += 1;
                    self.stage = XmlStage::Parameter;
                    return Ok(Some(Event::Arguments(fragment)));
                }
                XmlStage::AfterFunction => {
                    let rest = body[self.cursor..].trim();
                    if let Some(raw_end) = tool_end {
                        if !rest.is_empty() {
                            return Err("Unexpected text inside tool call".into());
                        }
                        if constrained {
                            let tool = tools
                                .iter()
                                .find(|t| t["function"]["name"] == self.name)
                                .unwrap_or(&Value::Null);
                            if tool.is_null() {
                                return Err(format!("Undeclared tool {}", self.name));
                            }
                        }
                        return Ok(Some(Event::End {
                            raw_end,
                            validated_json: None,
                        }));
                    }
                    if !rest.is_empty() && !TOOL_END.starts_with(rest) {
                        return Err("Unexpected text inside tool call".into());
                    }
                    return Ok(None);
                }
            }
        }
    }
}
