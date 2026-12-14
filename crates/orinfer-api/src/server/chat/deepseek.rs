//! DSv4.1 data preparation; the model template owns role/turn rendering.
use super::*;
use std::borrow::Cow;

const GROUNDING_TOKENS: &[&str] = &[
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

fn preserve_grounding<'a>(
    text: &'a str,
    boundary: Option<&super::super::token_boundary::Boundary>,
) -> Result<Cow<'a, str>> {
    let Some(boundary) = boundary else {
        return Ok(Cow::Borrowed(text));
    };
    if !text.contains("<｜") {
        return Ok(Cow::Borrowed(text));
    }
    boundary.preserve_controls(text, GROUNDING_TOKENS)
}

/// Preserve the checkpoint's text-part boundaries before shared media packing
/// turns content arrays into strings. Non-text parts keep its validation path.
pub(super) fn text_parts(messages: &mut [Value]) -> Result<()> {
    // Sort before shared media extraction: prompt placeholders and their image
    // payloads must follow the same order when tool results arrive reversed.
    let mut order = std::collections::BTreeMap::<String, usize>::new();
    let mut cursor = 0;
    while cursor < messages.len() {
        if messages[cursor]["role"] == "assistant" {
            order = messages[cursor]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .filter_map(|(i, c)| c["id"].as_str().map(|id| (id.to_owned(), i)))
                .collect();
        }
        if messages[cursor]["role"] != "tool" && messages[cursor]["role"] != "user" {
            cursor += 1;
            continue;
        }
        let end = messages[cursor..]
            .iter()
            .position(|m| m["role"] != "tool" && m["role"] != "user")
            .map_or(messages.len(), |n| cursor + n);
        let slots: Vec<_> = (cursor..end)
            .filter(|&i| messages[i]["role"] == "tool")
            .collect();
        let mut results: Vec<_> = slots
            .iter()
            .map(|&i| std::mem::take(&mut messages[i]))
            .collect();
        results.sort_by_key(|m| {
            m["tool_call_id"]
                .as_str()
                .and_then(|id| order.get(id).copied())
                .unwrap_or(usize::MAX)
        });
        for (slot, result) in slots.into_iter().zip(results) {
            messages[slot] = result;
        }
        cursor = end;
    }
    for message in messages {
        for field in ["content", "reasoning_content", "reasoning"] {
            if message[field]
                .as_str()
                .is_some_and(|s| s.contains("<｜deepseek_image｜>"))
                || message[field].as_array().is_some_and(|parts| {
                    parts.iter().any(|p| {
                        p["type"] == "text"
                            && p["text"]
                                .as_str()
                                .is_some_and(|s| s.contains("<｜deepseek_image｜>"))
                    })
                })
            {
                return Err(
                    "DeepSeek image placeholders must come from image content parts".into(),
                );
            }
        }
        if message["content"]
            .as_array()
            .is_some_and(|parts| parts.iter().all(|p| p["type"] == "text"))
        {
            message["content"] = json!(text_content(&message["content"], "\n\n")?);
        }
    }
    Ok(())
}

pub(super) fn prepare(
    mut messages: Vec<Value>,
    tools: &[Value],
    boundary: Option<&super::super::token_boundary::Boundary>,
) -> Result<(Vec<Value>, Vec<String>)> {
    let dsml = if messages
        .iter()
        .any(|m| m["tool_calls"].as_array().is_some_and(|c| !c.is_empty()))
    {
        boundary
            .map(|b| b.control("｜DSML｜"))
            .transpose()?
            .unwrap_or_else(|| "｜DSML｜".into())
    } else {
        "｜DSML｜".into()
    };
    let schemas = tools
        .iter()
        .map(|tool| {
            let function = tool["function"]
                .as_object()
                .ok_or("Missing function definition")?;
            let function: serde_json::Map<_, _> = function
                .iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            python_json(&Value::Object(function))
        })
        .collect::<Result<Vec<_>>>()?;
    if !tools.is_empty() && messages.first().is_none_or(|m| m["role"] != "system") {
        messages.insert(0, json!({"role":"system","content":""}));
    }
    let mut output: Vec<Value> = vec![];
    let mut order = std::collections::BTreeMap::<String, usize>::new();
    let mut blocks: Vec<(Option<String>, String)> = vec![];
    let flush = |output: &mut Vec<Value>,
                 blocks: &mut Vec<(Option<String>, String)>,
                 order: &std::collections::BTreeMap<String, usize>| {
        if blocks.is_empty() {
            return;
        }
        let only_tools = blocks.iter().all(|(id, _)| id.is_some());
        let mut results = blocks
            .iter_mut()
            .filter(|(id, _)| id.is_some())
            .map(|(id, text)| (id.clone(), std::mem::take(text)))
            .collect::<Vec<_>>();
        results.sort_by_key(|(id, _)| order.get(id.as_ref().unwrap()).copied().unwrap_or(0));
        let mut results = results.into_iter();
        let content = blocks
            .drain(..)
            .map(|(id, text)| {
                if id.is_some() {
                    results.next().unwrap().1
                } else {
                    text
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        output.push(json!({"role":"user","content":content,"tool_results_only":only_tools}));
    };
    for mut message in messages {
        let role = message["role"].as_str().unwrap().to_owned();
        if role == "user" || role == "tool" {
            let Value::String(content) = message["content"].take() else {
                return Err("Expected normalized message text".into());
            };
            blocks.push(if role == "tool" {
                (
                    Some(message["tool_call_id"].as_str().unwrap().to_owned()),
                    format!("<tool_result>{content}</tool_result>"),
                )
            } else {
                (None, content)
            });
            continue;
        }
        flush(&mut output, &mut blocks, &order);
        if role == "assistant" {
            if let Some(content) = message["content"].as_str()
                && let Cow::Owned(preserved) = preserve_grounding(content, boundary)?
            {
                message["content"] = json!(preserved);
            }
            if let Some(reasoning) = message["reasoning_content"].as_str()
                && let Cow::Owned(preserved) = preserve_grounding(reasoning, boundary)?
            {
                message["reasoning_content"] = json!(preserved);
            }
            if let Some(calls) = message["tool_calls"].as_array() {
                order = calls
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c["id"].as_str().unwrap().to_owned(), i))
                    .collect();
                let mut encoded = format!("\n\n<{dsml} calls>\n");
                for (index, call) in calls.iter().enumerate() {
                    if index > 0 {
                        encoded.push('\n');
                    }
                    let function = &call["function"];
                    encoded.push_str(&format!(
                        "<{dsml} invoke name=\"{}\">\n",
                        function["name"].as_str().unwrap()
                    ));
                    let arguments = function["arguments"]
                        .as_object()
                        .ok_or("Expected normalized tool argument map")?;
                    for (index, (key, value)) in arguments.iter().enumerate() {
                        if key.contains('"') {
                            return Err("DSML parameter names cannot contain quotes".into());
                        }
                        if index > 0 {
                            encoded.push('\n');
                        }
                        let string = value.is_string();
                        let raw_value = if let Some(s) = value.as_str() {
                            Cow::Borrowed(s)
                        } else {
                            Cow::Owned(python_json(value)?)
                        };
                        let key = preserve_grounding(key, boundary)?;
                        let value = preserve_grounding(&raw_value, boundary)?;
                        encoded.push_str(&format!("<{dsml} parameter name=\"{key}\" string=\"{string}\">{value}</{dsml} parameter>"));
                    }
                    encoded.push_str(&format!("\n</{dsml} invoke>"));
                }
                encoded.push_str(&format!("\n</{dsml} calls>"));
                if !calls.is_empty() {
                    message["dsml_calls"] = json!(encoded);
                }
            }
        }
        output.push(message);
    }
    flush(&mut output, &mut blocks, &order);
    Ok((output, schemas))
}
fn python_json(value: &Value) -> Result<String> {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, PythonJsonFormatter);
    serde::Serialize::serialize(value, &mut serializer).map_err(|e| e.to_string())?;
    Ok(String::from_utf8(bytes).expect("JSON is UTF-8"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tool_images_are_ordered_before_media_extraction_and_literal_markers_are_rejected() {
        let part = |value| json!({"type":"image_url","image_url":{"url":value}});
        let mut messages = vec![
            json!({"role":"assistant","tool_calls":[{"id":"first"},{"id":"second"}]}),
            json!({"role":"tool","tool_call_id":"second","content":[part("second.png")]}),
            json!({"role":"tool","tool_call_id":"first","content":[part("first.png")]}),
        ];
        text_parts(&mut messages).unwrap();
        assert_eq!(messages[1]["content"][0]["image_url"]["url"], "first.png");
        assert_eq!(messages[2]["content"][0]["image_url"]["url"], "second.png");
        for content in [
            json!("<｜deepseek_image｜>"),
            json!([{"type":"text","text":"<｜deepseek_image｜>"}]),
        ] {
            assert!(text_parts(&mut [json!({"role":"user","content":content})]).is_err());
        }
    }
    #[test]
    fn native_template_matches_official_tool_and_thinking_vectors() {
        let fixtures: Value = serde_json::from_str(include_str!(
            "../../../../../fixtures/chat/deepseek-v41.json"
        ))
        .unwrap();
        let mut env = Environment::new();
        env.add_template(
            "chat",
            include_str!(
                "../../../../../python/orinfer_build/models/deepseek_v41/templates/chat.jinja"
            ),
        )
        .unwrap();
        for case in fixtures["cases"].as_array().unwrap() {
            let request = &case["request"];
            let mut raw = request["messages"].as_array().unwrap().clone();
            text_parts(&mut raw).unwrap();
            let (raw, images) = super::super::super::image::messages(
                raw,
                None,
                &mut super::super::super::preparation::Context::unbounded(),
            )
            .unwrap();
            assert!(images.is_empty());
            let messages = normalize_messages_for(raw, ToolFormat::DeepSeekV41).unwrap();
            let tools = request["tools"].as_array().cloned().unwrap_or_default();
            let (messages, schemas) = prepare(messages, &tools, None).unwrap();
            let effort = match request["reasoning_effort"].as_str() {
                Some("low") => 50,
                Some("max") => 100,
                _ => 75,
            };
            let rendered=env.get_template("chat").unwrap().render(context!{messages=>Serde(&messages),tools=>Serde(&tools),tool_schemas=>Serde(&schemas),enable_thinking=>request["enable_thinking"]==true,preserve_thinking=>!tools.is_empty(),deepseek_effort=>effort}).unwrap();
            assert_eq!(rendered, case["prompt"], "{}", case["name"]);
        }
    }
}
