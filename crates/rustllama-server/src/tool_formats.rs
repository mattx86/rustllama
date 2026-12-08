//! Tool-call encodings other than a JSON object in `<tool_call>` tags.
//!
//! Each family's chat template teaches its model one encoding, and the model writes
//! it back in its completion (the formats here are read off the templates the GGUFs
//! ship):
//!   - DeepSeek V3.2 "DSML": `<｜DSML｜function_calls>` (V4.x: `<｜DSML｜ calls>`) holding
//!     `<｜DSML｜invoke name="f">` blocks of `<｜DSML｜parameter name="p" string="true">v
//!     </｜DSML｜parameter>` — `string="false"` values are JSON;
//!   - DeepSeek V3 / R1: `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f`
//!     then a ```json fenced object, `<｜tool▁call▁end｜>`; V3.1: `…begin｜>f<｜tool▁sep｜>{…}`;
//!   - Kimi K2: `<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0
//!     <|tool_call_argument_begin|>{…}<|tool_call_end|>`;
//!   - GLM 4.5 .. 5.x: `<tool_call>f<arg_key>p</arg_key><arg_value>v</arg_value></tool_call>`;
//!   - Qwen3-Coder, Qwen 3.5 .. 4: `<tool_call><function=f><parameter=p>v</parameter>
//!     </function></tool_call>`;
//!   - Mistral (Devstral 2, Magistral): `[TOOL_CALLS]f[ARGS]{…}`, repeated;
//!   - Inkling: `<|content_invoke_tool_json|>{"name": f, "args": {…}}`.
//!
//! The XML forms (GLM, Qwen) and DSML write a string argument as raw text and every
//! other type as JSON, so a value's type comes from the tool's declared schema where
//! the request has one ([`ParamTypes`]): `2024` stays a string where the parameter is
//! a string. Without a schema a value that parses as JSON is taken as that value —
//! the rule of Qwen4's published tool-call detector, which this follows.

use std::collections::HashMap;

use serde_json::{Map, Value};

/// The declared JSON type of each tool parameter, from a request's `tools`.
#[derive(Debug, Clone, Default)]
pub(crate) struct ParamTypes(HashMap<String, HashMap<String, Option<String>>>);

impl ParamTypes {
    /// From an OpenAI `tools` array (`[{"type": "function", "function": {"name",
    /// "parameters"}}]`) or the bare `[{"name", "parameters"}]` / Anthropic
    /// `[{"name", "input_schema"}]` forms.
    pub(crate) fn from_tools(tools: &Value) -> Self {
        let mut map = HashMap::new();
        for t in tools.as_array().into_iter().flatten() {
            let f = t.get("function").filter(|f| f.is_object()).unwrap_or(t);
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            let schema = f.get("parameters").or_else(|| f.get("input_schema"));
            let props = schema
                .and_then(|s| s.get("properties"))
                .and_then(Value::as_object);
            let params = props
                .map(|p| p.iter().map(|(k, v)| (k.clone(), schema_kind(v))).collect())
                .unwrap_or_default();
            map.insert(name.to_string(), params);
        }
        Self(map)
    }

    fn kind(&self, tool: &str, param: &str) -> Option<&str> {
        self.0.get(tool)?.get(param)?.as_deref()
    }
}

/// A property schema's JSON type: `type` (a list's first non-null entry), the first
/// typed `anyOf` / `oneOf` branch, `properties` / `items` (object / array), or an
/// `enum`'s common type.
fn schema_kind(v: &Value) -> Option<String> {
    match v.get("type") {
        Some(Value::String(t)) => return Some(t.to_lowercase()),
        Some(Value::Array(ts)) => {
            let t = ts.iter().filter_map(Value::as_str).find(|t| *t != "null");
            return Some(t.unwrap_or("null").to_lowercase());
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = v.get(key).and_then(Value::as_array) {
            return choices.iter().filter_map(schema_kind).find(|k| k != "null");
        }
    }
    if v.get("properties").is_some() {
        return Some("object".into());
    }
    if v.get("items").is_some() {
        return Some("array".into());
    }
    let values: Vec<&Value> = v
        .get("enum")?
        .as_array()?
        .iter()
        .filter(|x| !x.is_null())
        .collect();
    let kind = if values.is_empty() {
        "null"
    } else if values.iter().all(|x| x.is_string()) {
        "string"
    } else if values.iter().all(|x| x.is_boolean()) {
        "boolean"
    } else if values.iter().all(|x| x.is_i64() || x.is_u64()) {
        "integer"
    } else if values.iter().all(|x| x.is_number()) {
        "number"
    } else {
        return None;
    };
    Some(kind.into())
}

/// A parameter value written as text, read by its declared kind: raw for a string;
/// otherwise its JSON value where that is of the declared kind (an integral float
/// for an integer), else the raw text — kept for the caller's validation. With no
/// declared kind, any JSON value, else the raw text.
fn arg_value(raw: &str, kind: Option<&str>) -> Value {
    let text = || Value::String(raw.to_string());
    if kind == Some("string") {
        return text();
    }
    let Ok(v) = serde_json::from_str::<Value>(raw.trim()) else {
        return text();
    };
    let ok = match kind {
        Some("integer") => {
            if let Some(f) = v.as_f64().filter(|f| v.is_f64() && f.fract() == 0.0) {
                return Value::from(f as i64);
            }
            v.is_i64() || v.is_u64()
        }
        Some("number") => v.is_number(),
        Some("boolean") => v.is_boolean(),
        Some("object") => v.is_object(),
        Some("array") => v.is_array(),
        Some("null") => v.is_null(),
        _ => true,
    };
    if ok {
        v
    } else {
        text()
    }
}

fn args_string(args: Map<String, Value>) -> String {
    Value::Object(args).to_string()
}

/// `(name, arguments JSON)` of a `<tool_call>` body in the GLM (`f<arg_key>…`) or
/// Qwen XML (`<function=f><parameter=p>…`) form.
pub(crate) fn parse_xml_call_body(
    body: &str,
    types: Option<&ParamTypes>,
) -> Option<(String, String)> {
    let declared = |tool: &str, p: &str| types.and_then(|t| t.kind(tool, p));
    if let Some(fs) = body.find("<function=") {
        let rest = &body[fs + "<function=".len()..];
        let gt = rest.find('>')?;
        let name = rest[..gt].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let mut inner = &rest[gt + 1..];
        if let Some(end) = inner.find("</function>") {
            inner = &inner[..end];
        }
        let mut args = Map::new();
        let mut cur = inner;
        while let Some(ps) = cur.find("<parameter=") {
            let after = &cur[ps + "<parameter=".len()..];
            let Some(gt) = after.find('>') else { break };
            let key = after[..gt].trim().to_string();
            let val_all = &after[gt + 1..];
            // A value ends at its close tag — or, where the model left it out, at
            // the next parameter / the end of the function.
            let end = [val_all.find("</parameter>"), val_all.find("<parameter=")]
                .into_iter()
                .flatten()
                .min()
                .unwrap_or(val_all.len());
            let mut val = &val_all[..end];
            // The template puts the value on lines of its own.
            val = val.strip_prefix('\n').unwrap_or(val);
            val = val.strip_suffix('\n').unwrap_or(val);
            args.insert(key.clone(), arg_value(val, declared(&name, &key)));
            cur = &val_all[end..];
            cur = cur.strip_prefix("</parameter>").unwrap_or(cur);
        }
        return Some((name, args_string(args)));
    }
    // GLM: the name, then key / value pairs.
    let first = body.find("<arg_key>").unwrap_or(body.len());
    let name = body[..first].trim();
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_alphanumeric() || "_-.:/".contains(c))
    {
        return None;
    }
    let mut args = Map::new();
    let mut cur = &body[first..];
    while let Some(ks) = cur.find("<arg_key>") {
        let after = &cur[ks + "<arg_key>".len()..];
        let ke = after.find("</arg_key>")?;
        let key = after[..ke].trim().to_string();
        let rest = &after[ke + "</arg_key>".len()..];
        let vs = rest.find("<arg_value>")?;
        let vbody = &rest[vs + "<arg_value>".len()..];
        let ve = vbody.find("</arg_value>").unwrap_or(vbody.len());
        args.insert(key.clone(), arg_value(&vbody[..ve], declared(name, &key)));
        cur = &vbody[ve..];
    }
    Some((name.to_string(), args_string(args)))
}

/// Openers that start a tool-call section in the formats [`parse_marked`] reads — the
/// streaming parser buffers the rest of the output from one of them.
pub(crate) const STREAM_MARKERS: &[&str] = &[
    "<｜DSML｜",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|content_invoke_tool_json|>",
];

/// Tool calls in the marker-delimited formats (DSML, DeepSeek V3 / V3.1, Kimi K2,
/// Inkling, Mistral `[ARGS]`): `(content outside the calls, [(name, arguments JSON)])`
/// on the first format that yields a call.
pub(crate) fn parse_marked(
    raw: &str,
    types: Option<&ParamTypes>,
) -> Option<(Option<String>, Vec<(String, String)>)> {
    let (before, calls, after) = [
        parse_dsml(raw, types),
        parse_deepseek(raw),
        parse_kimi(raw),
        parse_inkling(raw),
        parse_mistral_args(raw),
    ]
    .into_iter()
    .flatten()
    .find(|(_, calls, _)| !calls.is_empty())?;
    let text = format!("{}\n{}", before.trim(), after.trim());
    let text = text.trim();
    Some(((!text.is_empty()).then(|| text.to_string()), calls))
}

type Found<'a> = (&'a str, Vec<(String, String)>, &'a str);

const DSML: &str = "｜DSML｜";

/// The next DSML tag at or after `from`: `(start, end past '>', closing, tag name,
/// attribute text)`. A tag is `<｜DSML｜name attrs>` or `</｜DSML｜name>`, with optional
/// space after the marker (V4.x writes `<｜DSML｜ invoke …>`).
fn dsml_tag(s: &str, from: usize) -> Option<(usize, usize, bool, &str, &str)> {
    let mut at = from;
    loop {
        let p = at + s[at..].find(DSML)?;
        let lt = s[..p]
            .strip_suffix('<')
            .map(|_| (p - 1, false))
            .or_else(|| s[..p].strip_suffix("</").map(|_| (p - 2, true)));
        let after = p + DSML.len();
        let Some((start, closing)) = lt else {
            at = after;
            continue;
        };
        let rest = &s[after..];
        let gt = rest.find('>')?;
        let inner = rest[..gt].trim_start();
        let name_len = inner
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(inner.len());
        return Some((
            start,
            after + gt + 1,
            closing,
            &inner[..name_len],
            &inner[name_len..],
        ));
    }
}

fn attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=\"");
    let s = attrs.find(&pat)? + pat.len();
    let e = attrs[s..].find('"')?;
    Some(&attrs[s..s + e])
}

fn parse_dsml<'a>(raw: &'a str, types: Option<&ParamTypes>) -> Option<Found<'a>> {
    let (block_start, mut pos, _, open_name, _) = dsml_tag(raw, 0)?;
    if !matches!(open_name, "function_calls" | "calls" | "invoke") {
        return None;
    }
    if open_name == "invoke" {
        // No section wrapper: start at the invoke itself.
        pos = block_start;
    }
    let mut calls = Vec::new();
    let mut end = raw.len();
    let mut cur_name: Option<String> = None;
    let mut args = Map::new();
    while let Some((_, e, closing, name, attrs)) = dsml_tag(raw, pos) {
        match (closing, name) {
            (false, "invoke") => {
                if let Some(n) = cur_name.take() {
                    calls.push((n, args_string(std::mem::take(&mut args))));
                }
                cur_name = attr(attrs, "name").map(str::to_string);
                pos = e;
            }
            (false, "parameter") => {
                let key = attr(attrs, "name").unwrap_or_default().to_string();
                let is_string = attr(attrs, "string") == Some("true");
                // The value runs to the parameter's close tag.
                let mut q = e;
                let (ve, next) = loop {
                    match dsml_tag(raw, q) {
                        Some((cs, ce, true, "parameter", _)) => break (cs, ce),
                        Some((_, ce, ..)) => q = ce,
                        None => break (raw.len(), raw.len()),
                    }
                };
                // `string="true"` marks a raw string; any other value is JSON,
                // typed by the declared schema where there is one.
                let tool = cur_name.as_deref().unwrap_or_default();
                let declared = if is_string {
                    Some("string")
                } else {
                    types.and_then(|t| t.kind(tool, &key))
                };
                args.insert(key, arg_value(&raw[e..ve], declared));
                pos = next;
            }
            (true, "invoke") => {
                if let Some(n) = cur_name.take() {
                    calls.push((n, args_string(std::mem::take(&mut args))));
                }
                pos = e;
            }
            (true, "function_calls" | "calls") => {
                end = e;
                break;
            }
            _ => pos = e,
        }
    }
    if let Some(n) = cur_name.take() {
        calls.push((n, args_string(args)));
    }
    Some((&raw[..block_start], calls, &raw[end.min(raw.len())..]))
}

fn parse_deepseek(raw: &str) -> Option<Found<'_>> {
    const SECTION: &str = "<｜tool▁calls▁begin｜>";
    const SECTION_END: &str = "<｜tool▁calls▁end｜>";
    const BEGIN: &str = "<｜tool▁call▁begin｜>";
    const END: &str = "<｜tool▁call▁end｜>";
    const SEP: &str = "<｜tool▁sep｜>";
    let start = raw.find(SECTION).or_else(|| raw.find(BEGIN))?;
    let section_end = raw[start..].find(SECTION_END).map(|e| start + e);
    let body_end = section_end.unwrap_or(raw.len());
    let after = section_end.map_or(raw.len(), |e| e + SECTION_END.len());
    let mut calls = Vec::new();
    let mut cur = &raw[start..body_end];
    while let Some(b) = cur.find(BEGIN) {
        let rest = &cur[b + BEGIN.len()..];
        let e = rest.find(END).unwrap_or(rest.len());
        let call = &rest[..e];
        cur = &rest[e..];
        let Some(sp) = call.find(SEP) else { continue };
        let head = call[..sp].trim();
        let tail = &call[sp + SEP.len()..];
        let (name, args) = if head == "function" {
            // V3 / R1: the name on its own line, then a fenced JSON object.
            let nl = tail.find('\n').unwrap_or(tail.len());
            (tail[..nl].trim(), strip_fence(&tail[nl..]))
        } else {
            (head, strip_fence(tail))
        };
        if name.is_empty() {
            continue;
        }
        let args = match serde_json::from_str::<Value>(args) {
            Ok(v) => v.to_string(),
            Err(_) => args.to_string(),
        };
        calls.push((name.to_string(), args));
    }
    Some((&raw[..start], calls, &raw[after..]))
}

fn strip_fence(s: &str) -> &str {
    let t = s.trim();
    let t = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .unwrap_or(t);
    t.strip_suffix("```").unwrap_or(t).trim()
}

fn parse_kimi(raw: &str) -> Option<Found<'_>> {
    const SECTION: &str = "<|tool_calls_section_begin|>";
    const SECTION_END: &str = "<|tool_calls_section_end|>";
    const BEGIN: &str = "<|tool_call_begin|>";
    const ARG: &str = "<|tool_call_argument_begin|>";
    const END: &str = "<|tool_call_end|>";
    let start = raw.find(SECTION).or_else(|| raw.find(BEGIN))?;
    let section_end = raw[start..].find(SECTION_END).map(|e| start + e);
    let body_end = section_end.unwrap_or(raw.len());
    let after = section_end.map_or(raw.len(), |e| e + SECTION_END.len());
    let mut calls = Vec::new();
    let mut cur = &raw[start..body_end];
    while let Some(b) = cur.find(BEGIN) {
        let rest = &cur[b + BEGIN.len()..];
        let e = rest.find(END).unwrap_or(rest.len());
        let call = &rest[..e];
        cur = &rest[e..];
        let Some(ap) = call.find(ARG) else { continue };
        // `functions.get_weather:0` — the name between the namespace and the index.
        let id = call[..ap].trim();
        let id = id.strip_prefix("functions.").unwrap_or(id);
        let name = id.rsplit_once(':').map_or(id, |(n, i)| {
            if i.chars().all(|c| c.is_ascii_digit()) {
                n
            } else {
                id
            }
        });
        let args = call[ap + ARG.len()..].trim();
        let args = match serde_json::from_str::<Value>(args) {
            Ok(v) => v.to_string(),
            Err(_) => args.to_string(),
        };
        if !name.is_empty() {
            calls.push((name.to_string(), args));
        }
    }
    Some((&raw[..start], calls, &raw[after..]))
}

fn parse_inkling(raw: &str) -> Option<Found<'_>> {
    const MARK: &str = "<|content_invoke_tool_json|>";
    let start = raw.find(MARK)?;
    let mut calls = Vec::new();
    let mut end = start;
    let mut cur = start;
    while let Some(p) = raw[cur..].find(MARK) {
        let body_at = cur + p + MARK.len();
        let mut it = serde_json::Deserializer::from_str(&raw[body_at..]).into_iter::<Value>();
        let Some(Ok(v)) = it.next() else { break };
        let used = it.byte_offset();
        if let Some(name) = v.get("name").and_then(Value::as_str) {
            let args = v.get("args").or_else(|| v.get("arguments")).cloned();
            let args = match args {
                Some(Value::String(s)) => s,
                Some(a) => a.to_string(),
                None => "{}".to_string(),
            };
            calls.push((name.to_string(), args));
        }
        end = body_at + used;
        cur = end;
    }
    Some((&raw[..start], calls, &raw[end..]))
}

fn parse_mistral_args(raw: &str) -> Option<Found<'_>> {
    const CALLS: &str = "[TOOL_CALLS]";
    const ARGS: &str = "[ARGS]";
    let start = raw.find(CALLS)?;
    if !raw[start..].contains(ARGS) {
        return None;
    }
    let mut calls = Vec::new();
    let mut cur = start;
    let mut end = start;
    while raw[cur..].starts_with(CALLS) || raw[cur..].trim_start().starts_with(CALLS) {
        let at = cur + raw[cur..].find(CALLS)? + CALLS.len();
        let Some(ap) = raw[at..].find(ARGS) else {
            break;
        };
        let name = raw[at..at + ap].trim();
        let body_at = at + ap + ARGS.len();
        let mut it = serde_json::Deserializer::from_str(&raw[body_at..]).into_iter::<Value>();
        let Some(Ok(v)) = it.next() else { break };
        let used = it.byte_offset();
        if !name.is_empty() {
            calls.push((name.to_string(), v.to_string()));
        }
        end = body_at + used;
        cur = end;
    }
    Some((&raw[..start], calls, &raw[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(s: &str) -> Value {
        serde_json::from_str(s).expect("arguments are JSON")
    }

    #[test]
    fn dsml_v32_and_v41_forms() {
        let v32 = "Let me check.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"now\">\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
        let (content, calls) = parse_marked(v32, None).expect("DSML");
        assert_eq!(content.as_deref(), Some("Let me check."));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(args(&calls[0].1), json!({"city": "Paris", "days": 3}));
        assert_eq!(calls[1].0, "now");
        assert_eq!(args(&calls[1].1), json!({}));

        let v41 = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">2024</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"opts\" string=\"false\">{\"n\": 2}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (content, calls) = parse_marked(v41, None).expect("DSML v4");
        assert_eq!(content, None);
        assert_eq!(calls[0].0, "search");
        assert_eq!(args(&calls[0].1), json!({"q": "2024", "opts": {"n": 2}}));
    }

    #[test]
    fn deepseek_v3_and_v31_forms() {
        let v3 = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Tokyo\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (_, calls) = parse_marked(v3, None).expect("V3");
        assert_eq!(
            calls,
            vec![("get_weather".into(), r#"{"city":"Tokyo"}"#.into())]
        );
        let v31 = "ok<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Tokyo\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>now<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (content, calls) = parse_marked(v31, None).expect("V3.1");
        assert_eq!(content.as_deref(), Some("ok"));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].0, "now");
    }

    #[test]
    fn kimi_inkling_and_mistral_args_forms() {
        let kimi = "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Beijing\"}<|tool_call_end|><|tool_calls_section_end|>";
        let (_, calls) = parse_marked(kimi, None).expect("Kimi");
        assert_eq!(
            calls,
            vec![("get_weather".into(), r#"{"city":"Beijing"}"#.into())]
        );

        let ink = "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}";
        let (_, calls) = parse_marked(ink, None).expect("Inkling");
        assert_eq!(
            calls,
            vec![("get_weather".into(), r#"{"city":"Oslo"}"#.into())]
        );

        let mis = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}[TOOL_CALLS]now[ARGS]{}";
        let (_, calls) = parse_marked(mis, None).expect("Mistral [ARGS]");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0],
            ("get_weather".into(), r#"{"city":"Rome"}"#.into())
        );
    }

    #[test]
    fn glm_and_qwen_xml_bodies_follow_the_declared_types() {
        let tools = json!([{"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}}}]);
        let types = ParamTypes::from_tools(&tools);
        let glm = "search\n<arg_key>q</arg_key>\n<arg_value>2024</arg_value>\n<arg_key>n</arg_key>\n<arg_value>5</arg_value>\n";
        let (name, a) = parse_xml_call_body(glm, Some(&types)).expect("GLM");
        assert_eq!(name, "search");
        assert_eq!(args(&a), json!({"q": "2024", "n": 5}));
        // Without a schema the number reads as one.
        let (_, a) = parse_xml_call_body(glm, None).expect("GLM untyped");
        assert_eq!(args(&a), json!({"q": 2024, "n": 5}));

        let qwen = "\n<function=search>\n<parameter=q>\nrust\nlang\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n";
        let (name, a) = parse_xml_call_body(qwen, Some(&types)).expect("Qwen XML");
        assert_eq!(name, "search");
        assert_eq!(args(&a), json!({"q": "rust\nlang", "n": 3}));
        // A JSON body is not an XML body.
        assert!(parse_xml_call_body("{\"name\": \"f\"}", None).is_none());
    }
}
