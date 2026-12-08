//! DSv4.1 wire syntax. Values are consumed once; only a closing-tag suffix waits.
use super::{Controls, Result, find_marker, marker_at};
use std::collections::BTreeSet;

pub(super) const OPEN: &str = "<｜DSML｜ calls>";
pub(super) const CLOSE: &str = "</｜DSML｜ calls>";
pub(super) const INVOKE: &str = "<｜DSML｜ invoke ";
const END: &str = "</｜DSML｜ invoke>";
const PARAMETER: &str = "<｜DSML｜ parameter ";
const PARAMETER_END: &str = "</｜DSML｜ parameter>";

pub(super) enum Event {
    Begin(String),
    Arguments(String),
    End,
}
#[derive(Default)]
enum Stage {
    #[default]
    Name,
    Object,
    Parameter,
    Value(bool),
    CloseValue(bool),
    End,
}
#[derive(Default)]
pub(super) struct Call {
    stage: Stage,
    parameters: BTreeSet<String>,
    header: Header,
}
impl Call {
    pub fn advance(
        &mut self,
        input: &str,
        controls: Controls<'_>,
        flush: bool,
    ) -> Result<(usize, Option<Event>)> {
        match self.stage {
            Stage::Name => {
                let Some((length, attributes)) = self.header.advance(input)? else {
                    return Ok((0, None));
                };
                let name = attributes
                    .get("name")
                    .ok_or("Missing DSML function name")?
                    .clone();
                if name.is_empty() {
                    return Err("Empty DSML function name".into());
                }
                self.stage = Stage::Object;
                Ok((length, Some(Event::Begin(name))))
            }
            Stage::Object => {
                self.stage = Stage::Parameter;
                Ok((0, Some(Event::Arguments("{".into()))))
            }
            Stage::Parameter => {
                let rest = input.trim_start();
                let space = input.len() - rest.len();
                if rest.starts_with(END) && marker_at(controls, space, END) {
                    self.stage = Stage::End;
                    return Ok((space + END.len(), Some(Event::Arguments("}".into()))));
                }
                if END.starts_with(rest) || PARAMETER.starts_with(rest) {
                    return Ok((space, None));
                }
                let Some(body) = rest.strip_prefix(PARAMETER) else {
                    return Err("Expected DSML parameter or closing invoke".into());
                };
                if !marker_at(controls, space, PARAMETER) {
                    return Err("Expected a DSML control token".into());
                }
                let Some((length, attributes)) = self.header.advance(body)? else {
                    return Ok((space, None));
                };
                let key = attributes
                    .get("name")
                    .ok_or("Missing DSML parameter name")?;
                let string = match attributes.get("string").map(String::as_str) {
                    Some("true") => true,
                    Some("false") => false,
                    _ => return Err("DSML parameter requires string=true or false".into()),
                };
                let first = self.parameters.is_empty();
                if key.is_empty() || !self.parameters.insert(key.clone()) {
                    return Err("Empty or duplicate DSML parameter".into());
                }
                self.stage = Stage::Value(string);
                Ok((
                    space + PARAMETER.len() + length,
                    Some(Event::Arguments(format!(
                        "{}{}:{}",
                        if first { "" } else { "," },
                        serde_json::to_string(key).unwrap(),
                        if string { "\"" } else { "" }
                    ))),
                ))
            }
            Stage::Value(string) => {
                let end = find_marker(input, controls, PARAMETER_END);
                let hold = if flush {
                    0
                } else {
                    suffix(input, PARAMETER_END)
                };
                let count = end.unwrap_or_else(|| input.len() - hold);
                let value = &input[..count];
                let fragment = if string {
                    let encoded = serde_json::to_string(value).unwrap();
                    encoded[1..encoded.len() - 1].to_owned()
                } else {
                    value.to_owned()
                };
                if end.is_some() {
                    self.stage = Stage::CloseValue(string);
                }
                if count == 0 && end.is_none() {
                    return Ok((0, None));
                }
                Ok((count, Some(Event::Arguments(fragment))))
            }
            Stage::CloseValue(string) => {
                if !input.starts_with(PARAMETER_END) || !marker_at(controls, 0, PARAMETER_END) {
                    return Err("Missing DSML parameter terminator".into());
                }
                self.stage = Stage::Parameter;
                Ok((
                    PARAMETER_END.len(),
                    Some(Event::Arguments(if string { "\"" } else { "" }.into())),
                ))
            }
            Stage::End => Ok((0, Some(Event::End))),
        }
    }
}
fn suffix(input: &str, marker: &str) -> usize {
    (1..marker.len())
        .filter(|&n| marker.is_char_boundary(n) && input.ends_with(&marker[..n]))
        .max()
        .unwrap_or(0)
}
#[derive(Default)]
struct Header {
    scanned: usize,
    quoted: bool,
}
impl Header {
    fn advance(
        &mut self,
        input: &str,
    ) -> Result<Option<(usize, std::collections::BTreeMap<String, String>)>> {
        // A user stop can complete across chunks inside a pending header.
        if self.scanned > input.len() {
            return Ok(None);
        }
        for (offset, ch) in input[self.scanned..].char_indices() {
            if ch == '"' {
                self.quoted = !self.quoted;
            }
            if ch == '>' && !self.quoted {
                let end = self.scanned + offset + 1;
                *self = Self::default();
                return header(&input[..end])?
                    .map(Some)
                    .ok_or_else(|| "Invalid DSML attributes".into());
            }
        }
        self.scanned = input.len();
        Ok(None)
    }
}
fn header(input: &str) -> Result<Option<(usize, std::collections::BTreeMap<String, String>)>> {
    let mut attributes = std::collections::BTreeMap::new();
    let mut rest = input.trim_start();
    loop {
        if let Some(tail) = rest.strip_prefix('>') {
            return Ok(Some((input.len() - tail.len(), attributes)));
        }
        let Some((key, value)) = rest.split_once("=\"") else {
            return Ok(None);
        };
        if key.trim().contains(['<', '>', '"']) {
            return Err("Invalid DSML attribute".into());
        }
        let Some((value, tail)) = value.split_once('"') else {
            return Ok(None);
        };
        if attributes
            .insert(key.trim().to_owned(), value.to_owned())
            .is_some()
        {
            return Err("Duplicate DSML attribute".into());
        }
        rest = tail.trim_start();
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    fn tools() -> Vec<Value> {
        vec![
            json!({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"text":{"type":"string"},"flag":{"type":"boolean"},"count":{"type":"integer"}}}}}),
        ]
    }
    #[test]
    fn every_split_preserves_wire_types_escaping_and_raw_content_spans() {
        let raw = "思考</think>说明\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n<｜DSML｜ parameter name=\"text\" string=\"true\">true\n\"a\\b\" <think>中文</think></｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"flag\" string=\"false\">false</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"count\" string=\"false\">42</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for split in (0..=raw.len()).filter(|&n| raw.is_char_boundary(n)) {
            let mut p = Output::new(true, tools(), vec![], "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            let mut deltas = p.push(&raw[..split], false).unwrap();
            deltas.extend(p.push(&raw[split..], false).unwrap());
            deltas.extend(p.finish(false, &json!("auto"), true).unwrap());
            assert_eq!(p.reasoning_content, "思考");
            assert_eq!(p.content, "说明");
            assert_eq!(p.finish_reason(false), "tool_calls");
            assert_eq!(p.calls.len(), 1);
            let args: Value =
                serde_json::from_str(p.calls[0]["function"]["arguments"].as_str().unwrap())
                    .unwrap();
            assert_eq!(
                args,
                json!({"text":"true\n\"a\\b\" <think>中文</think>","flag":false,"count":42})
            );
            let streamed = deltas
                .iter()
                .filter_map(|d| d["tool_calls"][0]["function"]["arguments"].as_str())
                .collect::<String>();
            assert_eq!(streamed, p.calls[0]["function"]["arguments"]);
            assert_eq!(p.processed_bytes(), raw.len());
            let mut content = String::new();
            while let Some(span) = p.take_content_span() {
                content.push_str(&raw[span]);
            }
            assert_eq!(content, "说明");
        }
    }
    #[test]
    fn string_chunks_stream_before_parameter_end_and_truncation_keeps_exact_prefix() {
        let mut p = Output::new(false, tools(), vec![], "t");
        p.tool_format(ToolFormat::DeepSeekV41);
        let header = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n<｜DSML｜ parameter name=\"text\" string=\"true\">";
        let mut deltas = p.push(header, false).unwrap();
        for chunk in ["中文\\\"", "<think>", "代码\n"] {
            let ds = p.push(chunk, false).unwrap();
            assert!(!ds.is_empty());
            deltas.extend(ds);
        }
        deltas.extend(p.finish(true, &json!("auto"), true).unwrap());
        assert_eq!(p.finish_reason(true), "length");
        assert!(p.incomplete_call);
        let streamed = deltas
            .iter()
            .filter_map(|d| d["tool_calls"][0]["function"]["arguments"].as_str())
            .collect::<String>();
        assert_eq!(streamed, p.calls[0]["function"]["arguments"]);
    }
    #[test]
    fn parallel_calls_and_markers_in_thinking_do_not_leak_into_text() {
        let mut p = Output::new(true, tools(), vec![], "t");
        p.tool_format(ToolFormat::DeepSeekV41);
        let invoke = "<｜DSML｜ invoke name=\"edit\">\n</｜DSML｜ invoke>\n";
        p.push(&format!("Literal <｜DSML｜ calls> in thought</think>\n\n<｜DSML｜ calls>\n{invoke}{invoke}</｜DSML｜ calls>"),false).unwrap();
        p.finish(false, &json!("required"), true).unwrap();
        assert_eq!(p.calls.len(), 2);
        assert!(p.content.is_empty());
        assert!(p.reasoning_content.contains("<｜DSML｜ calls>"));
    }
    #[test]
    fn stop_inside_dsml_call_is_independent_of_chunking() {
        let start = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"text\" string=\"true\">before";
        let end = "after</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let raw = format!("{start}STOP{end}");
        let run = |chunks: &[&str], stops: Vec<String>, exhausted: bool| {
            let mut p = Output::new(false, tools(), stops, "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            let mut deltas = vec![];
            for chunk in chunks {
                deltas.extend(p.push(chunk, false).unwrap());
            }
            deltas.extend(p.finish(exhausted, &json!("auto"), true).unwrap());
            let streamed = deltas
                .iter()
                .filter_map(|d| d["tool_calls"][0]["function"]["arguments"].as_str())
                .collect::<String>();
            (p, streamed)
        };
        let (whole, whole_streamed) = run(&[&raw], vec!["STOP".into()], false);
        assert!(whole.stopped);
        assert!(whole.incomplete_call);
        assert_eq!(whole.finish_reason(false), "length");
        assert_eq!(whole.calls.len(), 1);
        assert_eq!(
            whole.calls[0]["function"]["arguments"],
            "{\"text\":\"before"
        );
        assert_eq!(whole_streamed, "{\"text\":\"before");
        for split in (0..=raw.len()).filter(|&n| raw.is_char_boundary(n)) {
            let (part, streamed) = run(&[&raw[..split], &raw[split..]], vec!["STOP".into()], false);
            assert_eq!(part.stopped, whole.stopped, "split={split}");
            assert_eq!(part.incomplete_call, whole.incomplete_call, "split={split}");
            assert_eq!(
                part.finish_reason(false),
                whole.finish_reason(false),
                "split={split}"
            );
            assert_eq!(part.calls, whole.calls, "split={split}");
            assert_eq!(streamed, whole_streamed, "split={split}");
        }
        // False alarm ("ST" + "ART") and trailing incomplete stop prefix ("beforeST") flush cleanly.
        let false_alarm = format!("{start}START{end}");
        let (fa, fa_streamed) = run(
            &[&format!("{start}ST"), &format!("ART{end}")],
            vec!["STOP".into()],
            false,
        );
        assert!(!fa.stopped);
        assert_eq!(fa.finish_reason(false), "tool_calls");
        assert_eq!(
            serde_json::from_str::<Value>(fa.calls[0]["function"]["arguments"].as_str().unwrap())
                .unwrap(),
            json!({"text": "beforeSTARTafter"})
        );
        assert_eq!(fa_streamed, fa.calls[0]["function"]["arguments"]);
        assert_eq!(fa.processed_bytes(), false_alarm.len());

        let (eof, eof_streamed) = run(&[&format!("{start}ST")], vec!["STOP".into()], true);
        assert!(!eof.stopped);
        assert_eq!(eof.finish_reason(true), "length");
        assert_eq!(
            eof.calls[0]["function"]["arguments"],
            "{\"text\":\"beforeST"
        );
        assert_eq!(eof_streamed, "{\"text\":\"beforeST");

        // Whitespace-prefixed stop between tags is also independent of chunking.
        let ws_raw = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\"> \nSTOP<｜DSML｜ parameter name=\"text\" string=\"true\">x</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let (ws_whole, ws_whole_streamed) = run(&[ws_raw], vec!["\nSTOP".into()], false);
        assert!(ws_whole.stopped);
        assert_eq!(ws_whole.finish_reason(false), "length");
        for split in (0..=ws_raw.len()).filter(|&n| ws_raw.is_char_boundary(n)) {
            let (ws_part, ws_streamed) = run(
                &[&ws_raw[..split], &ws_raw[split..]],
                vec!["\nSTOP".into()],
                false,
            );
            assert_eq!(ws_part.stopped, ws_whole.stopped, "ws split={split}");
            assert_eq!(ws_part.calls, ws_whole.calls, "ws split={split}");
            assert_eq!(ws_part.content, ws_whole.content, "ws split={split}");
            assert_eq!(ws_streamed, ws_whole_streamed, "ws split={split}");
        }
    }

    #[test]
    fn dsml_parameter_truncation_and_stop_preserve_closing_tag_prefixes_at_every_split() {
        let header = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"text\" string=\"true\">";
        let run = |chunks: &[&str], stops: Vec<String>, exhausted: bool| {
            let mut p = Output::new(false, tools(), stops, "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            let mut deltas = vec![];
            for chunk in chunks {
                deltas.extend(p.push(chunk, false).unwrap());
            }
            deltas.extend(p.finish(exhausted, &json!("auto"), true).unwrap());
            let streamed = deltas
                .iter()
                .filter_map(|d| d["tool_calls"][0]["function"]["arguments"].as_str())
                .collect::<String>();
            (p, streamed)
        };

        // Length-limit truncation ending in prefixes of `</｜DSML｜ parameter>`.
        for tail in ["before<", "before</", "before</｜DSML｜"] {
            let raw = format!("{header}{tail}");
            let expected = format!("{{\"text\":\"{tail}");
            for split in (0..=raw.len()).filter(|&n| raw.is_char_boundary(n)) {
                let (p, streamed) = run(&[&raw[..split], &raw[split..]], vec![], true);
                assert!(!p.stopped, "tail={tail} split={split}");
                assert!(p.incomplete_call, "tail={tail} split={split}");
                assert_eq!(p.finish_reason(true), "length", "tail={tail} split={split}");
                assert_eq!(p.calls.len(), 1, "tail={tail} split={split}");
                assert_eq!(
                    p.calls[0]["function"]["arguments"], expected,
                    "tail={tail} split={split}"
                );
                assert_eq!(streamed, expected, "tail={tail} split={split}");
            }
        }

        // User stop immediately following prefixes of `</｜DSML｜ parameter>`.
        for tail in ["before<", "before</", "before</｜DSML｜"] {
            let raw = format!(
                "{header}{tail}STOPafter</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            );
            let expected = format!("{{\"text\":\"{tail}");
            for split in (0..=raw.len()).filter(|&n| raw.is_char_boundary(n)) {
                let (p, streamed) =
                    run(&[&raw[..split], &raw[split..]], vec!["STOP".into()], false);
                assert!(p.stopped, "tail={tail} split={split}");
                assert!(p.incomplete_call, "tail={tail} split={split}");
                assert_eq!(
                    p.finish_reason(false),
                    "length",
                    "tail={tail} split={split}"
                );
                assert_eq!(p.calls.len(), 1, "tail={tail} split={split}");
                assert_eq!(
                    p.calls[0]["function"]["arguments"], expected,
                    "tail={tail} split={split}"
                );
                assert_eq!(streamed, expected, "tail={tail} split={split}");
            }
        }

        // A complete parameter terminator before STOP still closes the parameter normally.
        let closed_before_stop = format!("{header}before</｜DSML｜ parameter>STOP");
        for split in
            (0..=closed_before_stop.len()).filter(|&n| closed_before_stop.is_char_boundary(n))
        {
            let (p, streamed) = run(
                &[&closed_before_stop[..split], &closed_before_stop[split..]],
                vec!["STOP".into()],
                false,
            );
            assert!(p.stopped, "closed split={split}");
            assert_eq!(
                p.calls[0]["function"]["arguments"], "{\"text\":\"before\"",
                "closed split={split}"
            );
            assert_eq!(streamed, "{\"text\":\"before\"", "closed split={split}");
        }

        // Non-string parameter truncated on a `<` / `</` prefix also flushes cleanly.
        let non_string_header = "<｜DSML｜ calls><｜DSML｜ invoke name=\"edit\"><｜DSML｜ parameter name=\"count\" string=\"false\">";
        let (ns_eof, ns_eof_streamed) = run(&[&format!("{non_string_header}42</")], vec![], true);
        assert_eq!(ns_eof.calls[0]["function"]["arguments"], "{\"count\":42</");
        assert_eq!(ns_eof_streamed, "{\"count\":42</");
        let (ns_stop, ns_stop_streamed) = run(
            &[&format!("{non_string_header}42<STOP")],
            vec!["STOP".into()],
            false,
        );
        assert!(ns_stop.stopped);
        assert_eq!(ns_stop.calls[0]["function"]["arguments"], "{\"count\":42<");
        assert_eq!(ns_stop_streamed, "{\"count\":42<");

        // Token-boundary control mode also flushes literal `</` on length limit and `<` on STOP.
        for (stops, exhausted, tail, expected) in [
            (vec![], true, "before</", "{\"text\":\"before</"),
            (
                vec!["STOP".into()],
                false,
                "before<STOP",
                "{\"text\":\"before<",
            ),
        ] {
            let mut p = Output::new(false, tools(), stops, "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            p.token_boundaries();
            let mut deltas = vec![];
            for (chunk, special) in [
                ("<", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" calls><", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" invoke name=\"edit\"><", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" parameter name=\"text\" string=\"true\">", None),
                (tail, None),
            ] {
                deltas.extend(p.push_token(chunk, special).unwrap());
            }
            deltas.extend(p.finish(exhausted, &json!("auto"), true).unwrap());
            let streamed = deltas
                .iter()
                .filter_map(|d| d["tool_calls"][0]["function"]["arguments"].as_str())
                .collect::<String>();
            assert_eq!(p.calls[0]["function"]["arguments"], expected);
            assert_eq!(streamed, expected);
        }
    }

    #[test]
    fn dsml_outer_closing_and_next_invoke_truncation_finish_as_length() {
        let completed_call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n<｜DSML｜ parameter name=\"text\" string=\"true\">ok</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n";
        let tails: Vec<&str> = (1..super::CLOSE.len())
            .filter(|&n| super::CLOSE.is_char_boundary(n))
            .map(|n| &super::CLOSE[..n])
            .chain(
                (1..super::INVOKE.len())
                    .filter(|&n| super::INVOKE.is_char_boundary(n))
                    .map(|n| &super::INVOKE[..n]),
            )
            .collect();
        for tail in &tails {
            let raw = format!("{completed_call}{tail}");
            for constrained in [false, true] {
                for split in [0, completed_call.len(), raw.len()] {
                    let mut p = Output::new(false, tools(), vec![], "t");
                    p.tool_format(ToolFormat::DeepSeekV41);
                    p.constrained_tools(constrained);
                    p.push(&raw[..split], false).unwrap();
                    p.push(&raw[split..], false).unwrap();
                    p.finish(true, &json!("auto"), true).unwrap();
                    assert!(p.incomplete_call, "tail={tail} constrained={constrained}");
                    assert_eq!(p.finish_reason(true), "length");
                    assert_eq!(p.calls.len(), 1);
                    assert_eq!(p.calls[0]["function"]["name"], "edit");
                    assert_eq!(p.calls[0]["function"]["arguments"], "{\"text\":\"ok\"}");
                }
            }
            // Without length exhaustion, constrained mode reports the incomplete envelope.
            let mut p = Output::new(false, tools(), vec![], "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            p.constrained_tools(true);
            p.push(&raw, false).unwrap();
            assert_eq!(
                p.finish(false, &json!("auto"), true).unwrap_err(),
                "Incomplete DSML calls envelope"
            );
        }

        // Token-boundary control mode accepts a truncated real `</｜DSML｜` close tag
        // on length exhaustion, while rejecting literal non-control `</｜DSML｜` or text.
        for (special, expect_ok) in [(Some("｜DSML｜"), true), (None, false)] {
            let mut p = Output::new(false, tools(), vec![], "t");
            p.tool_format(ToolFormat::DeepSeekV41);
            p.token_boundaries();
            for (chunk, ctrl) in [
                ("<", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" calls>\n<", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" invoke name=\"edit\">\n<", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" parameter name=\"text\" string=\"true\">ok</", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" parameter>\n</", None),
                ("｜DSML｜", Some("｜DSML｜")),
                (" invoke>\n</", None),
                ("｜DSML｜", special),
            ] {
                p.push_token(chunk, ctrl).unwrap();
            }
            let res = p.finish(true, &json!("auto"), true);
            if expect_ok {
                res.unwrap();
                assert_eq!(p.finish_reason(true), "length");
                assert_eq!(p.calls.len(), 1);
            } else {
                assert_eq!(res.unwrap_err(), "Unexpected text inside DSML calls");
            }
        }

        // Genuine unexpected text inside DSML calls still fails.
        let mut p = Output::new(false, tools(), vec![], "t");
        p.tool_format(ToolFormat::DeepSeekV41);
        assert_eq!(
            p.push(&format!("{completed_call}unexpected"), false)
                .unwrap_err(),
            "Unexpected text inside DSML calls"
        );
    }
}
