//! Model-family frontend dialect hooks (Qwen vs DeepSeekV41).
//! Centralizes protocol-specific normalization, template context, tool catalog
//! handling, and prefix-cache hint rules out of `ChatCodec::prepare`.
use super::{Result, ToolFormat, canonical, deepseek};
use crate::server::token_boundary::Boundary;
use serde_json::{Value, json};

pub(super) struct PrefixHintInput<'a> {
    pub input: &'a [u32],
    pub ends: &'a [usize],
    pub thinking: bool,
    pub preserve_thinking: bool,
    pub preserves_historical_thinking: bool,
    pub think_start_id: Option<u32>,
    pub newline_id: Option<u32>,
}

pub(super) trait Dialect: Send + Sync {
    /// Whether forcing a specific tool keeps the full tool catalog in the template.
    fn forced_tool_keeps_full_catalog(&self) -> bool;

    /// Default `preserve_thinking` flag when the client did not override it.
    fn default_preserve_thinking(&self, has_tools: bool) -> bool;

    /// Format-specific message preprocessing before media extraction.
    fn preprocess_messages(&self, messages: &mut [Value]) -> Result<()>;

    /// Format-specific tool canonicalization prior to template rendering.
    fn canonicalize_tools(&self, tools: &mut [Value]);

    /// Format-specific system prompt instruction for `tool_choice=required` or forced tool.
    fn inject_required_tool_instruction(&self, messages: &mut Vec<Value>, choice: &Value);

    /// Format-specific template inputs (`(messages, tool_schemas)`).
    fn prepare_template_inputs(
        &self,
        messages: Vec<Value>,
        render_tools: &[Value],
        boundary: Option<&Boundary>,
    ) -> Result<(Vec<Value>, Vec<String>)>;

    /// Effective output tool format (e.g., DeepSeek falls back to Qwen JSON tool tags
    /// when a complex constrained schema requires non-native grammar).
    fn output_tool_format(
        &self,
        native_tools: bool,
        constrained: bool,
        has_tools: bool,
    ) -> ToolFormat;

    /// Dialect-specific prefix-cache boundary hints appended to `prefix_hints`.
    fn append_prefix_hints(&self, ctx: &PrefixHintInput<'_>, prefix_hints: &mut Vec<usize>);
}

struct QwenDialect;
struct DeepSeekV41Dialect;

static QWEN: QwenDialect = QwenDialect;
static DEEPSEEK_V41: DeepSeekV41Dialect = DeepSeekV41Dialect;

pub(super) fn for_format(format: ToolFormat) -> &'static dyn Dialect {
    match format {
        ToolFormat::Qwen => &QWEN,
        ToolFormat::DeepSeekV41 => &DEEPSEEK_V41,
    }
}

impl Dialect for QwenDialect {
    fn forced_tool_keeps_full_catalog(&self) -> bool {
        false
    }

    fn default_preserve_thinking(&self, _has_tools: bool) -> bool {
        true
    }

    fn preprocess_messages(&self, _messages: &mut [Value]) -> Result<()> {
        Ok(())
    }

    fn canonicalize_tools(&self, tools: &mut [Value]) {
        for tool in tools {
            canonical(tool);
        }
    }

    fn inject_required_tool_instruction(&self, messages: &mut Vec<Value>, choice: &Value) {
        if choice != "required" && !choice.is_object() {
            return;
        }
        let instruction = if let Some(name) = choice["function"]["name"].as_str() {
            format!("For this response you must call the function {name}.")
        } else {
            "For this response you must call at least one of the provided functions.".into()
        };
        if messages[0]["role"] == "system" {
            let content = messages[0]["content"].as_str().unwrap_or("");
            messages[0]["content"] = json!(format!("{content}\n\n{instruction}"));
        } else {
            messages.insert(0, json!({"role":"system", "content":instruction}));
        }
    }

    fn prepare_template_inputs(
        &self,
        messages: Vec<Value>,
        _render_tools: &[Value],
        _boundary: Option<&Boundary>,
    ) -> Result<(Vec<Value>, Vec<String>)> {
        Ok((messages, Vec::new()))
    }

    fn output_tool_format(
        &self,
        _native_tools: bool,
        _constrained: bool,
        _has_tools: bool,
    ) -> ToolFormat {
        ToolFormat::Qwen
    }

    fn append_prefix_hints(&self, ctx: &PrefixHintInput<'_>, prefix_hints: &mut Vec<usize>) {
        let trailing = ctx
            .ends
            .last()
            .copied()
            .unwrap_or(0)
            .max(ctx.input.len().saturating_sub(12));
        if let Some(open) = ctx.think_start_id
            && let Some(position) = ctx.input[trailing..].iter().rposition(|&id| id == open)
        {
            let think_pos = trailing + position;
            if !ctx.thinking || !ctx.preserve_thinking || !ctx.preserves_historical_thinking {
                // History can omit reasoning or replace the empty generation stub.
                prefix_hints.push(think_pos);
            } else if think_pos + 2 == ctx.input.len()
                && ctx.input.last().copied() == ctx.newline_id
            {
                // BPE can merge the trailing newline with the start of reasoning.
                prefix_hints.push(think_pos + 1);
            }
        }
    }
}

impl Dialect for DeepSeekV41Dialect {
    fn forced_tool_keeps_full_catalog(&self) -> bool {
        true
    }

    fn default_preserve_thinking(&self, has_tools: bool) -> bool {
        has_tools
    }

    fn preprocess_messages(&self, messages: &mut [Value]) -> Result<()> {
        deepseek::text_parts(messages)
    }

    fn canonicalize_tools(&self, _tools: &mut [Value]) {}

    fn inject_required_tool_instruction(&self, _messages: &mut Vec<Value>, _choice: &Value) {}

    fn prepare_template_inputs(
        &self,
        messages: Vec<Value>,
        render_tools: &[Value],
        boundary: Option<&Boundary>,
    ) -> Result<(Vec<Value>, Vec<String>)> {
        deepseek::prepare(messages, render_tools, boundary)
    }

    fn output_tool_format(
        &self,
        native_tools: bool,
        constrained: bool,
        has_tools: bool,
    ) -> ToolFormat {
        if !native_tools && constrained && has_tools {
            ToolFormat::Qwen
        } else {
            ToolFormat::DeepSeekV41
        }
    }

    fn append_prefix_hints(&self, _ctx: &PrefixHintInput<'_>, _prefix_hints: &mut Vec<usize>) {}
}
