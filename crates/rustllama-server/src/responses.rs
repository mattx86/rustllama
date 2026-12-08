//! OpenAI Responses API: `POST /v1/responses`, `GET` / `DELETE /v1/responses/{id}`,
//! `GET /v1/responses/{id}/input_items`.
//!
//! A Responses request is translated into a chat-completions request and run through
//! [`crate::chat::chat_completions`] — always STREAMED, whatever the client asked for,
//! so one fold covers both shapes and every chat feature comes along: function tools +
//! `tool_choice` (the tool-call grammar), images (`input_image`), `text.format`
//! (`json_object` / `json_schema` grammars), `reasoning.effort` (the template switch;
//! the thinking span comes back as a `reasoning` output item), logprobs, LoRA,
//! `keep_alive` and on-demand loading. The chat chunks are folded into the Responses
//! output items (`reasoning`, `message`, `function_call`) and, for `stream: true`,
//! re-emitted as the typed event sequence (`response.created` → `response.in_progress`
//! → `output_item.added` / `content_part.added` / `*.delta` / `*.done` per item →
//! `response.completed` | `response.incomplete` | `response.failed`), each event with
//! its `sequence_number`.
//!
//! `mcp` tools ([`crate::mcp`]): the named server's tools (`tools/list`, an
//! `mcp_list_tools` item the first time a conversation sees the server) are offered to
//! the model beside the client's function tools. A call the model makes runs here
//! (`mcp_call`, with its output) and generation continues with the result — a pass per
//! round, the output items of every pass in one response — or, under
//! `require_approval: "always"` (the default), comes back as an `mcp_approval_request`
//! that the client answers with an `mcp_approval_response` input item.
//!
//! `store` (default true) keeps the response in a bounded in-memory store so a later
//! request can continue it with `previous_response_id`. A record holds only its own
//! turn (its input and output as chat messages) and a link to its predecessor; the
//! conversation is rebuilt by walking the chain, and a broken chain (an evicted
//! ancestor) is a 404 — never a silently shortened context. `instructions` apply to
//! their own request only (they do not carry over, as the API specifies).
//!
//! Not supported: the hosted tools (`web_search`, `file_search`, `code_interpreter`,
//! `computer_use`, `image_generation` — skipped with a warning), files by `file_id`,
//! `input_file` / `input_audio`, `item_reference`, `background: true`, and the
//! Conversations API (`conversation`).

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::mcp::McpServerSpec;
use crate::AppState;

/// Most responses the store keeps (oldest evicted first).
const STORE_MAX_ENTRIES: usize = 2048;
/// Byte budget of the store (each record counted at its JSON size).
const STORE_MAX_BYTES: usize = 64 << 20;
/// MCP calls one response may run when the request sets no `max_tool_calls`.
const DEFAULT_MAX_MCP_CALLS: u64 = 32;
/// The tool result a declined approval leaves for the model.
const DECLINED: &str = "The user declined to run this tool call.";

// ----- store ----------------------------------------------------------------

struct StoredResponse {
    /// The response object as returned.
    response: Value,
    /// The request's input items, normalized (`type` + `id` on every item).
    input_items: Vec<Value>,
    /// This turn as chat messages: its input (instructions excluded) then its output.
    turn: Vec<Value>,
    previous: Option<String>,
    bytes: usize,
}

/// Bounded in-memory store behind `store: true` / `previous_response_id`.
#[derive(Default)]
pub struct ResponseStore {
    map: HashMap<String, StoredResponse>,
    order: VecDeque<String>,
    bytes: usize,
}

/// A stored conversation: its chat messages and every output item of its responses.
struct Chain {
    messages: Vec<Value>,
    outputs: Vec<Value>,
}

impl ResponseStore {
    fn insert(&mut self, id: String, mut rec: StoredResponse) {
        rec.bytes = json_len(&rec.response)
            + rec.input_items.iter().map(json_len).sum::<usize>()
            + rec.turn.iter().map(json_len).sum::<usize>();
        if let Some(old) = self.map.remove(&id) {
            self.bytes -= old.bytes;
            self.order.retain(|k| k != &id);
        }
        self.bytes += rec.bytes;
        self.map.insert(id.clone(), rec);
        self.order.push_back(id);
        while (self.map.len() > STORE_MAX_ENTRIES || self.bytes > STORE_MAX_BYTES)
            && self.order.len() > 1
        {
            if let Some(k) = self.order.pop_front() {
                if let Some(r) = self.map.remove(&k) {
                    self.bytes -= r.bytes;
                }
            }
        }
    }

    fn remove(&mut self, id: &str) -> bool {
        match self.map.remove(id) {
            Some(r) => {
                self.bytes -= r.bytes;
                self.order.retain(|k| k != id);
                true
            }
            None => false,
        }
    }

    /// The conversation up to and including response `id`, oldest turn first. Err
    /// names the first response of the chain that is no longer stored.
    fn chain(&self, id: &str) -> Result<Chain, String> {
        let mut recs: Vec<&StoredResponse> = Vec::new();
        let mut next = Some(id.to_string());
        while let Some(cur) = next {
            // A chain cannot be longer than the store; past that it loops.
            if recs.len() > self.map.len() {
                return Err(cur);
            }
            let rec = self.map.get(&cur).ok_or(cur)?;
            recs.push(rec);
            next = rec.previous.clone();
        }
        recs.reverse();
        Ok(Chain {
            messages: recs.iter().flat_map(|r| r.turn.iter().cloned()).collect(),
            outputs: recs
                .iter()
                .flat_map(|r| r.response["output"].as_array().cloned().unwrap_or_default())
                .collect(),
        })
    }

    #[cfg(test)]
    fn history(&self, id: &str) -> Result<Vec<Value>, String> {
        self.chain(id).map(|c| c.messages)
    }
}

fn json_len(v: &Value) -> usize {
    serde_json::to_vec(v).map(|b| b.len()).unwrap_or(0)
}

// ----- errors ---------------------------------------------------------------

fn error_response(status: StatusCode, message: impl Into<String>, param: Option<&str>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "invalid_request_error",
                "param": param,
                "code": Value::Null,
            }
        })),
    )
        .into_response()
}

fn not_found(id: &str) -> Response {
    error_response(
        StatusCode::NOT_FOUND,
        format!("Response with id '{id}' not found."),
        None,
    )
}

// ----- request translation --------------------------------------------------

/// Echoed request fields + what the fold needs.
struct Meta {
    id: String,
    created_at: u64,
    model: String,
    instructions: Value,
    max_output_tokens: Value,
    previous_response_id: Option<String>,
    reasoning: Value,
    store: bool,
    temperature: Value,
    top_p: Value,
    text: Value,
    tool_choice: Value,
    tools: Value,
    metadata: Value,
    parallel_tool_calls: Value,
    user: Value,
    top_logprobs: Value,
    truncation: String,
}

/// An `mcp_approval_response` input item: answered with a tool message at `msg_index`.
struct Approval {
    msg_index: usize,
    /// The `mcp_approval_request` item it answers.
    request: Value,
    approve: bool,
}

struct Prepared {
    meta: Meta,
    stream: bool,
    /// The chat request minus `messages` / `tools` / `tool_choice`.
    chat_base: Map<String, Value>,
    /// `instructions` as a system message, then the stored conversation.
    prefix_msgs: Vec<Value>,
    /// This request's input as chat messages (instructions excluded); an approval's
    /// tool message is filled in once its call ran.
    input_msgs: Vec<Value>,
    input_items: Vec<Value>,
    approvals: Vec<Approval>,
    /// Output items of the stored conversation (approval requests, listed servers).
    chain_outputs: Vec<Value>,
    client_tools: Vec<Value>,
    tool_choice: Value,
    mcp_specs: Vec<McpServerSpec>,
    max_mcp_calls: u64,
}

fn new_item_id(prefix: &str) -> String {
    crate::new_request_id(prefix).replace('-', "_")
}

/// One content array / string of an input message as chat content: a string where it
/// is text only, else OpenAI content blocks (text + `image_url`).
fn content_to_chat(content: &Value) -> Result<Value, String> {
    let parts = match content {
        Value::String(_) | Value::Null => return Ok(content.clone()),
        Value::Array(parts) => parts,
        _ => return Err("content must be a string or an array of content parts".into()),
    };
    let mut blocks: Vec<Value> = Vec::with_capacity(parts.len());
    let mut any_image = false;
    for p in parts {
        let kind = p.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "input_image" => {
                let url = match p.get("image_url") {
                    Some(Value::String(u)) => Some(u.clone()),
                    Some(Value::Object(o)) => {
                        o.get("url").and_then(Value::as_str).map(String::from)
                    }
                    _ => None,
                };
                let Some(url) = url else {
                    return Err(
                        "input_image needs an image_url (a data: URL or http(s) URL); file_id is not supported"
                            .into(),
                    );
                };
                let detail = p.get("detail").and_then(Value::as_str).unwrap_or("auto");
                blocks.push(
                    json!({"type": "image_url", "image_url": {"url": url, "detail": detail}}),
                );
                any_image = true;
            }
            "input_file" | "input_audio" => {
                return Err(format!("content part type '{kind}' is not supported"));
            }
            "refusal" => {
                let t = p.get("refusal").and_then(Value::as_str).unwrap_or("");
                blocks.push(json!({"type": "text", "text": t}));
            }
            _ => {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    blocks.push(json!({"type": "text", "text": t}));
                }
            }
        }
    }
    if any_image {
        return Ok(Value::Array(blocks));
    }
    let text: String = blocks
        .iter()
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect();
    Ok(Value::String(text))
}

/// A `function_call_output`'s `output` (a string, or content parts) as tool-message text.
fn output_text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// The name of the function call `call_id` answers, from the assistant turns so far.
fn call_name(call_id: &str, msgs: &[&Value]) -> Option<String> {
    msgs.iter().rev().find_map(|m| {
        m.get("tool_calls")?.as_array()?.iter().find_map(|c| {
            (c.get("id")?.as_str()? == call_id)
                .then(|| c.get("function")?.get("name")?.as_str().map(String::from))
                .flatten()
        })
    })
}

/// Add a tool call to the assistant turn it follows (or a new one).
fn push_tool_call(msgs: &mut Vec<Value>, id: &str, name: &str, args: &str) {
    let call = json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    });
    match msgs.last_mut() {
        Some(m) if m["role"] == "assistant" => {
            let calls = m
                .as_object_mut()
                .expect("message object")
                .entry("tool_calls")
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Value::Array(a) = calls {
                a.push(call);
            }
        }
        _ => msgs.push(json!({"role": "assistant", "content": Value::Null, "tool_calls": [call]})),
    }
}

fn tool_message(call_id: &str, name: &str, content: &str) -> Value {
    json!({"role": "tool", "tool_call_id": call_id, "name": name, "content": content})
}

/// What an `mcp_call` item hands the model: its output, or its error.
fn mcp_call_result(item: &Value) -> String {
    match item["error"].as_str() {
        Some(e) => format!("Error: {e}"),
        None => item["output"].as_str().unwrap_or("").to_string(),
    }
}

/// `input` (a string or input items) as chat messages + the normalized input items +
/// the approval responses (each with the index of its placeholder tool message).
/// `prior` is the stored conversation (to name the call a tool output answers);
/// `prior_outputs` its output items (to find the request an approval answers).
fn input_to_messages(
    input: &Value,
    prior: &[Value],
    prior_outputs: &[Value],
) -> Result<(Vec<Value>, Vec<Value>, Vec<Approval>), String> {
    let items: Vec<Value> = match input {
        Value::String(s) => vec![json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}],
        })],
        Value::Array(a) => a.clone(),
        Value::Null => Vec::new(),
        _ => return Err("input must be a string or an array of input items".into()),
    };
    let mut msgs: Vec<Value> = Vec::with_capacity(items.len());
    let mut normalized: Vec<Value> = Vec::with_capacity(items.len());
    let mut approvals: Vec<Approval> = Vec::new();
    for (i, item) in items.into_iter().enumerate() {
        let Value::Object(mut obj) = item else {
            return Err(format!("input[{i}] must be an object"));
        };
        let kind = match obj.get("type").and_then(Value::as_str) {
            Some(k) => k.to_string(),
            None if obj.contains_key("role") => "message".to_string(),
            None => return Err(format!("input[{i}] has no type")),
        };
        obj.insert("type".into(), Value::String(kind.clone()));
        let str_of = |k: &str| obj.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        match kind.as_str() {
            "message" => {
                let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                let role = match role {
                    "developer" | "system" => "system",
                    "user" => "user",
                    "assistant" => "assistant",
                    other => return Err(format!("input[{i}]: unsupported role '{other}'")),
                };
                let content = content_to_chat(obj.get("content").unwrap_or(&Value::Null))
                    .map_err(|e| format!("input[{i}].content: {e}"))?;
                msgs.push(json!({"role": role, "content": content}));
                if !obj.contains_key("id") {
                    obj.insert("id".into(), Value::String(new_item_id("msg")));
                }
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("input[{i}]: function_call needs call_id"))?;
                let args = obj.get("arguments").and_then(Value::as_str).unwrap_or("{}");
                push_tool_call(&mut msgs, call_id, &str_of("name"), args);
                if !obj.contains_key("id") {
                    obj.insert("id".into(), Value::String(new_item_id("fc")));
                }
            }
            "function_call_output" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("input[{i}]: function_call_output needs call_id"))?
                    .to_string();
                let output = output_text_of(obj.get("output").unwrap_or(&Value::Null));
                let seen: Vec<&Value> = prior.iter().chain(msgs.iter()).collect();
                let mut m = json!({"role": "tool", "tool_call_id": call_id, "content": output});
                if let Some(name) = call_name(&call_id, &seen) {
                    m["name"] = Value::String(name);
                }
                msgs.push(m);
                if !obj.contains_key("id") {
                    obj.insert("id".into(), Value::String(new_item_id("fco")));
                }
            }
            // A client that keeps the conversation itself sends earlier MCP items back.
            "mcp_call" => {
                let id = str_of("id");
                let item = Value::Object(obj.clone());
                if item["approval_request_id"].as_str().is_none() {
                    push_tool_call(&mut msgs, &id, &str_of("name"), &str_of("arguments"));
                }
                let call_id = item["approval_request_id"].as_str().unwrap_or(&id);
                msgs.push(tool_message(
                    call_id,
                    &str_of("name"),
                    &mcp_call_result(&item),
                ));
            }
            "mcp_approval_request" => {
                push_tool_call(
                    &mut msgs,
                    &str_of("id"),
                    &str_of("name"),
                    &str_of("arguments"),
                );
            }
            "mcp_approval_response" => {
                let req_id = obj
                    .get("approval_request_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!("input[{i}]: mcp_approval_response needs approval_request_id")
                    })?
                    .to_string();
                let approve = obj.get("approve").and_then(Value::as_bool).unwrap_or(false);
                let request = prior_outputs
                    .iter()
                    .chain(normalized.iter())
                    .find(|o| o["type"] == "mcp_approval_request" && o["id"] == req_id.as_str())
                    .cloned()
                    .ok_or_else(|| {
                        format!("input[{i}]: no mcp_approval_request with id '{req_id}' in this conversation")
                    })?;
                let name = request["name"].as_str().unwrap_or("").to_string();
                approvals.push(Approval {
                    msg_index: msgs.len(),
                    request,
                    approve,
                });
                msgs.push(tool_message(&req_id, &name, DECLINED));
                if !obj.contains_key("id") {
                    obj.insert("id".into(), Value::String(new_item_id("mcpa")));
                }
            }
            // Earlier reasoning is not re-rendered (the chat templates drop it), and a
            // tool listing is not conversation.
            "reasoning" | "mcp_list_tools" => {}
            other => return Err(format!("input[{i}]: item type '{other}' is not supported")),
        }
        normalized.push(Value::Object(obj));
    }
    Ok((msgs, normalized, approvals))
}

/// The client's function tools (`{type, name, description, parameters}`) in the chat
/// shape. `mcp` tools are resolved apart; the hosted tool types are skipped (with a
/// warning): there is nothing here to run them.
fn tools_to_chat(tools: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    for t in tools.as_array().into_iter().flatten() {
        let kind = t.get("type").and_then(Value::as_str).unwrap_or("function");
        if kind == "mcp" {
            continue;
        }
        if kind != "function" {
            tracing::warn!(
                tool_type = kind,
                "/v1/responses: hosted tool type not supported; skipped"
            );
            continue;
        }
        if t.get("function").is_some() {
            out.push(t.clone());
            continue;
        }
        let mut f = Map::new();
        for k in ["name", "description", "parameters", "strict"] {
            if let Some(v) = t.get(k) {
                f.insert(k.into(), v.clone());
            }
        }
        f.entry("parameters")
            .or_insert_with(|| json!({"type": "object", "properties": {}}));
        out.push(json!({"type": "function", "function": f}));
    }
    out
}

fn tool_choice_to_chat(v: &Value) -> Value {
    match v {
        Value::Object(o) => match o.get("type").and_then(Value::as_str) {
            Some("function") => match o.get("name").and_then(Value::as_str) {
                Some(name) => json!({"type": "function", "function": {"name": name}}),
                None => v.clone(),
            },
            Some("mcp") => match o.get("name").and_then(Value::as_str) {
                Some(name) => json!({"type": "function", "function": {"name": name}}),
                None => json!("required"),
            },
            Some("allowed_tools") => o.get("mode").cloned().unwrap_or_else(|| json!("auto")),
            _ => json!("auto"),
        },
        other => other.clone(),
    }
}

/// `text.format` as the chat `response_format` (`text` = none).
fn format_to_chat(text: &Value) -> Option<Value> {
    let f = text.get("format")?;
    match f.get("type").and_then(Value::as_str)? {
        "json_object" => Some(json!({"type": "json_object"})),
        "json_schema" => {
            let mut js = Map::new();
            for k in ["name", "schema", "strict", "description"] {
                if let Some(v) = f.get(k) {
                    js.insert(k.into(), v.clone());
                }
            }
            Some(json!({"type": "json_schema", "json_schema": js}))
        }
        _ => None,
    }
}

/// Request keys that are Responses-only (or that the translation sets itself).
const RESPONSES_KEYS: &[&str] = &[
    "input",
    "instructions",
    "previous_response_id",
    "store",
    "text",
    "reasoning",
    "max_output_tokens",
    "tools",
    "tool_choice",
    "stream_options",
    "include",
    "truncation",
    "background",
    "conversation",
    "parallel_tool_calls",
    "max_tool_calls",
    "metadata",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "user",
    "messages",
    "stream",
    "response_format",
    "functions",
    "max_tokens",
    "n",
    "best_of",
    "logprobs",
];

#[allow(clippy::result_large_err)]
fn prepare(state: &AppState, body: Value) -> Result<Prepared, Response> {
    let Value::Object(req) = body else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object",
            None,
        ));
    };
    let bad = |msg: String, param: &str| error_response(StatusCode::BAD_REQUEST, msg, Some(param));
    if req.get("background").and_then(Value::as_bool) == Some(true) {
        return Err(bad("background mode is not supported".into(), "background"));
    }
    if req.get("conversation").is_some_and(|v| !v.is_null()) {
        return Err(bad(
            "the Conversations API is not supported; use previous_response_id".into(),
            "conversation",
        ));
    }
    let previous = req
        .get("previous_response_id")
        .and_then(Value::as_str)
        .map(String::from);
    let chain = match previous.as_deref() {
        Some(prev) => match state.responses.lock().expect("responses store").chain(prev) {
            Ok(c) => c,
            Err(missing) => {
                return Err(error_response(
                    StatusCode::NOT_FOUND,
                    format!("Previous response with id '{missing}' not found."),
                    Some("previous_response_id"),
                ))
            }
        },
        None => Chain {
            messages: Vec::new(),
            outputs: Vec::new(),
        },
    };
    let (input_msgs, input_items, approvals) = input_to_messages(
        req.get("input").unwrap_or(&Value::Null),
        &chain.messages,
        &chain.outputs,
    )
    .map_err(|e| bad(e, "input"))?;
    let instructions = req.get("instructions").cloned().unwrap_or(Value::Null);

    let mut prefix_msgs: Vec<Value> = Vec::with_capacity(chain.messages.len() + 1);
    if let Some(sys) = instructions.as_str().filter(|s| !s.is_empty()) {
        prefix_msgs.push(json!({"role": "system", "content": sys}));
    }
    prefix_msgs.extend(chain.messages);
    if prefix_msgs.is_empty() && input_msgs.is_empty() {
        return Err(bad("input is required".into(), "input"));
    }

    let tools_in = req.get("tools").cloned().unwrap_or_else(|| json!([]));
    let mut mcp_specs: Vec<McpServerSpec> = Vec::new();
    for t in tools_in.as_array().into_iter().flatten() {
        if t.get("type").and_then(Value::as_str) == Some("mcp") {
            let spec = state.mcp.resolve(t).map_err(|e| bad(e, "tools"))?;
            if mcp_specs.iter().any(|s| s.label == spec.label) {
                return Err(bad(
                    format!("two mcp tools name server_label \"{}\"", spec.label),
                    "tools",
                ));
            }
            mcp_specs.push(spec);
        }
    }
    for a in &approvals {
        let label = a.request["server_label"].as_str().unwrap_or("");
        if !mcp_specs.iter().any(|s| s.label == label) {
            return Err(bad(
                format!(
                    "an mcp_approval_response answers a call to server \"{label}\", which this \
                     request's tools do not include"
                ),
                "tools",
            ));
        }
    }
    let tool_choice_in = req
        .get("tool_choice")
        .cloned()
        .unwrap_or_else(|| json!("auto"));
    let text_in = req
        .get("text")
        .cloned()
        .unwrap_or_else(|| json!({"format": {"type": "text"}}));
    let reasoning_in = req
        .get("reasoning")
        .cloned()
        .unwrap_or_else(|| json!({"effort": Value::Null, "summary": Value::Null}));
    let wants_logprobs = req
        .get("include")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v == "message.output_text.logprobs"))
        || req
            .get("top_logprobs")
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0);

    // Everything else (sampling extensions, keep_alive, lora, chat_template_kwargs,
    // reasoning_format, thinking_budget, stop, seed, …) passes through as the chat field.
    let mut chat = req.clone();
    for k in RESPONSES_KEYS {
        chat.remove(*k);
    }
    chat.insert("stream".into(), Value::Bool(true));
    chat.insert("stream_options".into(), json!({"include_usage": true}));
    if let Some(n) = req.get("max_output_tokens").filter(|v| !v.is_null()) {
        chat.insert("max_tokens".into(), n.clone());
    }
    if let Some(rf) = format_to_chat(&text_in) {
        chat.insert("response_format".into(), rf);
    }
    if let Some(effort) = reasoning_in.get("effort").and_then(Value::as_str) {
        chat.entry("reasoning_effort")
            .or_insert_with(|| Value::String(effort.to_string()));
    }
    if wants_logprobs {
        chat.insert("logprobs".into(), Value::Bool(true));
    }
    // `truncation: "auto"` = drop the oldest turns when the input outgrows the window
    // (the chat path's compaction, `crate::compaction`); "disabled" (the default) = a
    // context-full 400.
    let truncation = req
        .get("truncation")
        .and_then(Value::as_str)
        .unwrap_or("disabled")
        .to_string();
    chat.insert("truncation".into(), Value::String(truncation.clone()));
    // Validate the chat fields once, here, so a bad one is this request's 400.
    let mut probe = chat.clone();
    probe.insert("messages".into(), json!([]));
    if let Err(e) = serde_json::from_value::<crate::chat::ChatRequest>(Value::Object(probe)) {
        return Err(bad(format!("invalid request: {e}"), "input"));
    }

    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let meta = Meta {
        id: new_item_id("resp"),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        model,
        instructions,
        max_output_tokens: req.get("max_output_tokens").cloned().unwrap_or(Value::Null),
        previous_response_id: previous,
        reasoning: reasoning_in,
        store: req.get("store").and_then(Value::as_bool).unwrap_or(true),
        temperature: req.get("temperature").cloned().unwrap_or(Value::Null),
        top_p: req.get("top_p").cloned().unwrap_or(Value::Null),
        text: text_in,
        tool_choice: tool_choice_in.clone(),
        tools: tools_in.clone(),
        metadata: req.get("metadata").cloned().unwrap_or_else(|| json!({})),
        parallel_tool_calls: req
            .get("parallel_tool_calls")
            .cloned()
            .unwrap_or(Value::Bool(true)),
        user: req.get("user").cloned().unwrap_or(Value::Null),
        top_logprobs: req.get("top_logprobs").cloned().unwrap_or(Value::Null),
        truncation,
    };
    Ok(Prepared {
        meta,
        stream: req.get("stream").and_then(Value::as_bool).unwrap_or(false),
        chat_base: chat,
        prefix_msgs,
        input_msgs,
        input_items,
        approvals,
        chain_outputs: chain.outputs,
        client_tools: tools_to_chat(&tools_in),
        tool_choice: tool_choice_to_chat(&tool_choice_in),
        mcp_specs,
        max_mcp_calls: req
            .get("max_tool_calls")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_MAX_MCP_CALLS),
    })
}

// ----- the fold: chat chunks -> Responses items + events ----------------------

/// What a tool call of the model is, by its function name.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CallKind {
    /// The client's function: a `function_call` item, ends the response.
    Function,
    /// An MCP tool that runs without asking: an `mcp_call` item, run after the pass.
    Mcp { label: String },
    /// An MCP tool that needs the client's approval: an `mcp_approval_request` item.
    Approval { label: String },
}

#[derive(Clone, PartialEq, Eq)]
enum Open {
    None,
    Reasoning,
    Message,
    /// A tool call, by its chat `tool_calls[].index`.
    Call(u64, CallKind),
}

struct Fold {
    seq: u64,
    output: Vec<Value>,
    open: Open,
    cur_id: String,
    cur_text: String,
    cur_logprobs: Vec<Value>,
    cur_name: String,
    cur_call_id: String,
    /// Whitespace that arrived before any answer text: held, so whitespace ahead of a
    /// tool call does not open a message item of its own.
    pending_ws: String,
    pending_lp: Vec<Value>,
    pending_think_ws: String,
    /// The current pass's finish reason.
    finish: Option<String>,
    /// Usage summed over the passes.
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    timing: Map<String, Value>,
    any_usage: bool,
    error: Option<String>,
    reasoning_tokens: u64,
    model: String,
    /// MCP tool name -> (server label, runs without approval).
    mcp_tools: HashMap<String, (String, bool)>,
    /// `output` indexes of `mcp_call` items still to run.
    pending_mcp: Vec<usize>,
}

impl Fold {
    fn new(model: String, mcp_tools: HashMap<String, (String, bool)>) -> Self {
        Self {
            seq: 0,
            output: Vec::new(),
            open: Open::None,
            cur_id: String::new(),
            cur_text: String::new(),
            cur_logprobs: Vec::new(),
            cur_name: String::new(),
            cur_call_id: String::new(),
            pending_ws: String::new(),
            pending_lp: Vec::new(),
            pending_think_ws: String::new(),
            finish: None,
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            timing: Map::new(),
            any_usage: false,
            error: None,
            reasoning_tokens: 0,
            model,
            mcp_tools,
            pending_mcp: Vec::new(),
        }
    }

    fn ev(&mut self, out: &mut Vec<Value>, mut v: Value) {
        v["sequence_number"] = json!(self.seq);
        self.seq += 1;
        out.push(v);
    }

    fn index(&self) -> usize {
        self.output.len()
    }

    fn open_item(&mut self, out: &mut Vec<Value>, open: Open, prefix: &str, item: Value) {
        self.close(out, "completed");
        self.open = open;
        self.cur_id = new_item_id(prefix);
        self.cur_text.clear();
        self.cur_logprobs.clear();
        let mut item = item;
        item["id"] = json!(self.cur_id);
        let output_index = self.index();
        self.ev(
            out,
            json!({"type": "response.output_item.added", "output_index": output_index, "item": item}),
        );
    }

    fn open_reasoning(&mut self, out: &mut Vec<Value>) {
        self.open_item(
            out,
            Open::Reasoning,
            "rs",
            json!({"type": "reasoning", "summary": [], "content": [], "status": "in_progress"}),
        );
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        self.ev(
            out,
            json!({
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": {"type": "reasoning_text", "text": ""},
            }),
        );
    }

    fn open_message(&mut self, out: &mut Vec<Value>) {
        self.open_item(
            out,
            Open::Message,
            "msg",
            json!({"type": "message", "status": "in_progress", "role": "assistant", "content": []}),
        );
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        self.ev(
            out,
            json!({
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
            }),
        );
    }

    fn reasoning_delta(&mut self, out: &mut Vec<Value>, s: &str) {
        if s.is_empty() {
            return;
        }
        self.reasoning_tokens += 1;
        let delta = if self.open != Open::Reasoning {
            if s.trim().is_empty() {
                self.pending_think_ws.push_str(s);
                return;
            }
            self.open_reasoning(out);
            std::mem::take(&mut self.pending_think_ws) + s
        } else {
            s.to_string()
        };
        self.cur_text.push_str(&delta);
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        self.ev(
            out,
            json!({
                "type": "response.reasoning_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta,
            }),
        );
    }

    fn text_delta(&mut self, out: &mut Vec<Value>, s: &str, lps: Vec<Value>) {
        if s.is_empty() && lps.is_empty() {
            return;
        }
        let (delta, lps) = if self.open != Open::Message {
            if s.trim().is_empty() {
                self.pending_ws.push_str(s);
                self.pending_lp.extend(lps);
                return;
            }
            self.open_message(out);
            let mut all = std::mem::take(&mut self.pending_lp);
            all.extend(lps);
            (std::mem::take(&mut self.pending_ws) + s, all)
        } else {
            (s.to_string(), lps)
        };
        self.cur_text.push_str(&delta);
        self.cur_logprobs.extend(lps.iter().cloned());
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        self.ev(
            out,
            json!({
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta,
                "logprobs": lps,
            }),
        );
    }

    fn call_kind(&self, name: &str) -> CallKind {
        match self.mcp_tools.get(name) {
            Some((label, true)) => CallKind::Mcp {
                label: label.clone(),
            },
            Some((label, false)) => CallKind::Approval {
                label: label.clone(),
            },
            None => CallKind::Function,
        }
    }

    fn call_start(&mut self, out: &mut Vec<Value>, index: u64, call_id: &str, name: &str) {
        // Whitespace ahead of a call is not an answer.
        self.pending_ws.clear();
        self.pending_lp.clear();
        let kind = self.call_kind(name);
        let (prefix, item) = match &kind {
            CallKind::Function => (
                "fc",
                json!({
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                }),
            ),
            CallKind::Mcp { label } => (
                "mcp",
                json!({
                    "type": "mcp_call",
                    "status": "in_progress",
                    "server_label": label,
                    "name": name,
                    "arguments": "",
                    "output": Value::Null,
                    "error": Value::Null,
                }),
            ),
            CallKind::Approval { label } => (
                "mcpr",
                json!({
                    "type": "mcp_approval_request",
                    "server_label": label,
                    "name": name,
                    "arguments": "",
                }),
            ),
        };
        self.open_item(out, Open::Call(index, kind), prefix, item);
        self.cur_name = name.to_string();
        self.cur_call_id = call_id.to_string();
    }

    fn call_args(&mut self, out: &mut Vec<Value>, index: u64, s: &str) {
        let Open::Call(open_index, kind) = &self.open else {
            return;
        };
        if s.is_empty() || *open_index != index {
            return;
        }
        let kind = kind.clone();
        self.cur_text.push_str(s);
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        let event = match kind {
            CallKind::Function => "response.function_call_arguments.delta",
            CallKind::Mcp { .. } => "response.mcp_call_arguments.delta",
            // An approval request is sent whole.
            CallKind::Approval { .. } => return,
        };
        self.ev(
            out,
            json!({"type": event, "item_id": item_id, "output_index": output_index, "delta": s}),
        );
    }

    /// Close the open item with `status`, moving it to `output`.
    fn close(&mut self, out: &mut Vec<Value>, status: &str) {
        let open = std::mem::replace(&mut self.open, Open::None);
        let (item_id, output_index) = (self.cur_id.clone(), self.index());
        let text = std::mem::take(&mut self.cur_text);
        let item = match open {
            Open::None => return,
            Open::Reasoning => {
                self.ev(
                    out,
                    json!({
                        "type": "response.reasoning_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let part = json!({"type": "reasoning_text", "text": text});
                self.ev(
                    out,
                    json!({
                        "type": "response.content_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                json!({
                    "id": item_id,
                    "type": "reasoning",
                    "summary": [],
                    "content": [part],
                    "status": status,
                })
            }
            Open::Message => {
                let logprobs = std::mem::take(&mut self.cur_logprobs);
                self.ev(
                    out,
                    json!({
                        "type": "response.output_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": logprobs,
                    }),
                );
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                    "logprobs": logprobs,
                });
                self.ev(
                    out,
                    json!({
                        "type": "response.content_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                json!({
                    "id": item_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [part],
                })
            }
            Open::Call(_, kind) => {
                let name = std::mem::take(&mut self.cur_name);
                let call_id = std::mem::take(&mut self.cur_call_id);
                match kind {
                    CallKind::Function => {
                        self.ev(
                            out,
                            json!({
                                "type": "response.function_call_arguments.done",
                                "item_id": item_id,
                                "output_index": output_index,
                                "name": name,
                                "arguments": text,
                            }),
                        );
                        json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": status,
                            "call_id": call_id,
                            "name": name,
                            "arguments": text,
                        })
                    }
                    CallKind::Mcp { label } => {
                        self.ev(
                            out,
                            json!({
                                "type": "response.mcp_call_arguments.done",
                                "item_id": item_id,
                                "output_index": output_index,
                                "arguments": text,
                            }),
                        );
                        // Done once it has run (`complete_mcp`).
                        self.pending_mcp.push(output_index);
                        self.output.push(json!({
                            "id": item_id,
                            "type": "mcp_call",
                            "status": "in_progress",
                            "server_label": label,
                            "name": name,
                            "arguments": text,
                            "output": Value::Null,
                            "error": Value::Null,
                        }));
                        return;
                    }
                    CallKind::Approval { label } => json!({
                        "id": item_id,
                        "type": "mcp_approval_request",
                        "server_label": label,
                        "name": name,
                        "arguments": text,
                    }),
                }
            }
        };
        self.ev(
            out,
            json!({"type": "response.output_item.done", "output_index": output_index, "item": item}),
        );
        self.output.push(item);
    }

    /// An item made whole outside the chat stream (an MCP listing, an approved call
    /// that already ran): its added / progress / done events.
    fn push_item(&mut self, out: &mut Vec<Value>, item: Value) {
        let output_index = self.index();
        let item_id = item["id"].clone();
        let mut added = item.clone();
        match item["type"].as_str() {
            Some("mcp_list_tools") => {
                added["tools"] = json!([]);
                self.ev(
                    out,
                    json!({"type": "response.output_item.added", "output_index": output_index, "item": added}),
                );
                self.ev(
                    out,
                    json!({"type": "response.mcp_list_tools.in_progress", "item_id": item_id, "output_index": output_index}),
                );
                let done = if item["error"].is_null() {
                    "response.mcp_list_tools.completed"
                } else {
                    "response.mcp_list_tools.failed"
                };
                self.ev(
                    out,
                    json!({"type": done, "item_id": item_id, "output_index": output_index}),
                );
            }
            Some("mcp_call") => {
                added["status"] = json!("in_progress");
                added["output"] = Value::Null;
                added["error"] = Value::Null;
                self.ev(
                    out,
                    json!({"type": "response.output_item.added", "output_index": output_index, "item": added}),
                );
                self.ev(
                    out,
                    json!({"type": "response.mcp_call.in_progress", "item_id": item_id, "output_index": output_index}),
                );
                let done = if item["error"].is_null() {
                    "response.mcp_call.completed"
                } else {
                    "response.mcp_call.failed"
                };
                self.ev(
                    out,
                    json!({"type": done, "item_id": item_id, "output_index": output_index}),
                );
            }
            _ => {
                self.ev(
                    out,
                    json!({"type": "response.output_item.added", "output_index": output_index, "item": added}),
                );
            }
        }
        self.ev(
            out,
            json!({"type": "response.output_item.done", "output_index": output_index, "item": item}),
        );
        self.output.push(item);
    }

    /// The `mcp_call` at `idx` started running.
    fn mcp_started(&mut self, out: &mut Vec<Value>, idx: usize) {
        let item_id = self.output[idx]["id"].clone();
        self.ev(
            out,
            json!({"type": "response.mcp_call.in_progress", "item_id": item_id, "output_index": idx}),
        );
    }

    /// The `mcp_call` at `idx` ran: its output or error, and its done events.
    fn complete_mcp(&mut self, out: &mut Vec<Value>, idx: usize, result: Result<String, String>) {
        let item_id = self.output[idx]["id"].clone();
        let failed = result.is_err();
        {
            let item = &mut self.output[idx];
            match result {
                Ok(text) => {
                    item["output"] = Value::String(text);
                    item["status"] = json!("completed");
                }
                Err(e) => {
                    item["error"] = Value::String(e);
                    item["status"] = json!("failed");
                }
            }
        }
        let done = if failed {
            "response.mcp_call.failed"
        } else {
            "response.mcp_call.completed"
        };
        self.ev(
            out,
            json!({"type": done, "item_id": item_id, "output_index": idx}),
        );
        let item = self.output[idx].clone();
        self.ev(
            out,
            json!({"type": "response.output_item.done", "output_index": idx, "item": item}),
        );
    }

    /// Fold one chat-completions chunk.
    fn feed(&mut self, out: &mut Vec<Value>, chunk: &Value) {
        if let Some(e) = chunk.get("error") {
            let msg = e
                .get("message")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| e.to_string());
            self.error = Some(msg);
            return;
        }
        if let Some(m) = chunk.get("model").and_then(Value::as_str) {
            if !m.is_empty() {
                self.model = m.to_string();
            }
        }
        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            let n = |k: &str| u.get(k).and_then(Value::as_u64).unwrap_or(0);
            self.input_tokens += n("prompt_tokens");
            self.output_tokens += n("completion_tokens");
            self.cached_tokens += n("cache_hit_tokens");
            self.any_usage = true;
            // rustllama's timing extensions, summed like the counts.
            for k in ["prefill_ms", "decode_ms", "tokens_prefilled"] {
                if let Some(v) = u.get(k).and_then(Value::as_f64) {
                    let prev = self.timing.get(k).and_then(Value::as_f64).unwrap_or(0.0);
                    self.timing.insert(k.into(), json!(prev + v));
                }
            }
        }
        let Some(choice) = chunk.get("choices").and_then(|c| c.get(0)) else {
            return;
        };
        let delta = choice.get("delta").unwrap_or(&Value::Null);
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            self.reasoning_delta(out, r);
        }
        let lps: Vec<Value> = choice
            .get("logprobs")
            .and_then(|l| l.get("content"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            self.text_delta(out, c, lps);
        }
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let index = c.get("index").and_then(Value::as_u64).unwrap_or(0);
                let f = c.get("function").unwrap_or(&Value::Null);
                let args = f.get("arguments").and_then(Value::as_str).unwrap_or("");
                if let Some(id) = c.get("id").and_then(Value::as_str) {
                    let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                    self.call_start(out, index, id, name);
                }
                self.call_args(out, index, args);
            }
        }
        // CLARIFY (`allow_clarify`): the reserved ask_user call, as a function call.
        if let Some(ask) = delta.get("ask_user").filter(|a| a.is_object()) {
            let id = ask
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("call_ask_user");
            let args = json!({
                "question": ask.get("prompt").cloned().unwrap_or(Value::Null),
                "options": ask.get("options").cloned().unwrap_or_else(|| json!([])),
            })
            .to_string();
            self.call_start(out, u64::MAX, id, crate::chat::ASK_USER_TOOL_NAME);
            self.call_args(out, u64::MAX, &args);
        }
        if let Some(f) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish = Some(f.to_string());
        }
    }

    /// A new generation pass: its own finish reason; held whitespace of the last one
    /// is dropped.
    fn begin_pass(&mut self) {
        self.finish = None;
        self.pending_ws.clear();
        self.pending_lp.clear();
        self.pending_think_ws.clear();
    }

    /// End of a pass's chat stream: close the open item.
    fn end_pass(&mut self, out: &mut Vec<Value>) {
        let status = match self.finish.as_deref() {
            Some("length") | None => "incomplete",
            _ if self.error.is_some() => "incomplete",
            _ => "completed",
        };
        self.close(out, status);
    }

    /// The pass ended in a way that can continue into another (no error, not cut off).
    fn pass_ok(&self) -> bool {
        self.error.is_none()
            && matches!(
                self.finish.as_deref(),
                Some("tool_calls") | Some("stop") | Some("tool_call_iteration_limit")
            )
    }

    /// Close everything; returns the response status and `incomplete_details`.
    fn finish(&mut self, out: &mut Vec<Value>) -> (&'static str, Value) {
        let (status, incomplete) =
            if self.error.is_some() || self.finish.as_deref() == Some("error") {
                ("failed", Value::Null)
            } else {
                match self.finish.as_deref() {
                    Some("length") => ("incomplete", json!({"reason": "max_output_tokens"})),
                    Some("cancelled") => ("cancelled", Value::Null),
                    // A chat stream that ended without a finish chunk was cut off.
                    None => ("incomplete", json!({"reason": "interrupted"})),
                    _ => ("completed", Value::Null),
                }
            };
        let item_status = if status == "completed" {
            "completed"
        } else {
            "incomplete"
        };
        // Whitespace-only answer: still the answer.
        if self.open == Open::None && !self.pending_ws.is_empty() && !self.answered() {
            let ws = std::mem::take(&mut self.pending_ws);
            let lps = std::mem::take(&mut self.pending_lp);
            self.open_message(out);
            self.cur_text = ws;
            self.cur_logprobs = lps;
        }
        self.close(out, item_status);
        // MCP calls that never ran (the response ended first).
        for idx in std::mem::take(&mut self.pending_mcp) {
            self.output[idx]["status"] = json!("incomplete");
            let item = self.output[idx].clone();
            self.ev(
                out,
                json!({"type": "response.output_item.done", "output_index": idx, "item": item}),
            );
        }
        // No answer at all: an empty message, so clients always find one.
        if !self.answered() && status != "failed" {
            self.open_message(out);
            self.close(out, item_status);
        }
        (status, incomplete)
    }

    fn answered(&self) -> bool {
        self.output.iter().any(|i| {
            matches!(
                i["type"].as_str(),
                Some("message") | Some("function_call") | Some("mcp_approval_request")
            )
        })
    }

    fn usage_json(&self) -> Value {
        if !self.any_usage {
            return Value::Null;
        }
        let mut usage = json!({
            "input_tokens": self.input_tokens,
            "input_tokens_details": {"cached_tokens": self.cached_tokens},
            "output_tokens": self.output_tokens,
            "output_tokens_details": {"reasoning_tokens": self.reasoning_tokens.min(self.output_tokens)},
            "total_tokens": self.input_tokens + self.output_tokens,
        });
        for (k, v) in &self.timing {
            usage[k.as_str()] = v.clone();
        }
        usage
    }
}

fn response_json(
    meta: &Meta,
    model: &str,
    status: &str,
    output: &[Value],
    usage: Value,
    incomplete: Value,
    error: Option<&str>,
) -> Value {
    json!({
        "id": meta.id,
        "object": "response",
        "created_at": meta.created_at,
        "status": status,
        "background": false,
        "error": error.map(|m| json!({"code": "server_error", "message": m})),
        "incomplete_details": incomplete,
        "instructions": meta.instructions,
        "max_output_tokens": meta.max_output_tokens,
        "metadata": meta.metadata,
        "model": model,
        "output": output,
        "parallel_tool_calls": meta.parallel_tool_calls,
        "previous_response_id": meta.previous_response_id,
        "reasoning": meta.reasoning,
        "store": meta.store,
        "temperature": meta.temperature,
        "text": meta.text,
        "tool_choice": meta.tool_choice,
        "tools": meta.tools,
        "top_logprobs": meta.top_logprobs,
        "top_p": meta.top_p,
        "truncation": meta.truncation,
        "usage": usage,
        "user": meta.user,
    })
}

/// Output items as the chat messages a later pass / turn re-renders: each round's
/// assistant text + tool calls, then the results of its MCP calls. An `mcp_call` that
/// answers an approval is not here: its result is the approval's tool message, in the
/// turn's input.
fn output_to_chat(output: &[Value]) -> Vec<Value> {
    let mut msgs: Vec<Value> = Vec::new();
    let mut text = String::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    let flush = |msgs: &mut Vec<Value>,
                 text: &mut String,
                 calls: &mut Vec<Value>,
                 results: &mut Vec<Value>| {
        if text.is_empty() && calls.is_empty() {
            return;
        }
        let mut m = json!({
            "role": "assistant",
            "content": if text.is_empty() { Value::Null } else { Value::String(std::mem::take(text)) },
        });
        if !calls.is_empty() {
            m["tool_calls"] = Value::Array(std::mem::take(calls));
        }
        msgs.push(m);
        msgs.append(results);
    };
    let call = |id: &Value, item: &Value| {
        json!({
            "id": id,
            "type": "function",
            "function": {"name": item["name"], "arguments": item["arguments"]},
        })
    };
    for item in output {
        match item["type"].as_str() {
            Some("message") => {
                // Text after tool calls starts the next round.
                if !calls.is_empty() {
                    flush(&mut msgs, &mut text, &mut calls, &mut results);
                }
                for p in item["content"].as_array().into_iter().flatten() {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
            }
            Some("function_call") => calls.push(call(&item["call_id"], item)),
            Some("mcp_approval_request") => calls.push(call(&item["id"], item)),
            Some("mcp_call") if item["approval_request_id"].as_str().is_none() => {
                calls.push(call(&item["id"], item));
                results.push(tool_message(
                    item["id"].as_str().unwrap_or(""),
                    item["name"].as_str().unwrap_or(""),
                    &mcp_call_result(item),
                ));
            }
            _ => {}
        }
    }
    flush(&mut msgs, &mut text, &mut calls, &mut results);
    msgs
}

/// Splits an SSE byte stream into its `data:` payloads.
#[derive(Default)]
struct SseSplitter {
    buf: Vec<u8>,
}

impl SseSplitter {
    fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(end) = self.buf.windows(2).position(|w| w == b"\n\n") {
            let block: Vec<u8> = self.buf.drain(..end + 2).collect();
            let block = String::from_utf8_lossy(&block[..end]);
            let data: Vec<&str> = block
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(|l| l.strip_prefix(' ').unwrap_or(l))
                .collect();
            if !data.is_empty() {
                out.push(data.join("\n"));
            }
        }
        out
    }
}

// ----- the run: passes, MCP calls, the final object --------------------------

/// One response being generated: the pass loop's state.
struct Run {
    state: AppState,
    headers: HeaderMap,
    meta: Meta,
    chat_base: Map<String, Value>,
    /// The chat messages of the next pass.
    messages: Vec<Value>,
    tools: Vec<Value>,
    tool_choice: Value,
    /// Items that open the output (MCP listings, approved calls that ran).
    pre_items: Vec<Value>,
    mcp_specs: Vec<McpServerSpec>,
    /// MCP tool name -> its server's index in `mcp_specs`.
    mcp_tool_server: HashMap<String, usize>,
    mcp_calls_left: u64,
    input_msgs: Vec<Value>,
    input_items: Vec<Value>,
    fold: Fold,
}

/// Where a run's events go: a streaming client, or nowhere.
type Sink = Option<tokio::sync::mpsc::UnboundedSender<Value>>;

impl Run {
    fn chat_request(&self) -> Result<crate::chat::ChatRequest, String> {
        let mut chat = self.chat_base.clone();
        chat.insert("messages".into(), Value::Array(self.messages.clone()));
        if !self.tools.is_empty() {
            chat.insert("tools".into(), Value::Array(self.tools.clone()));
            chat.insert("tool_choice".into(), self.tool_choice.clone());
        }
        serde_json::from_value(Value::Object(chat)).map_err(|e| format!("invalid request: {e}"))
    }

    /// Send what the fold emitted; false once a streaming client is gone.
    fn flush(sink: &Sink, out: &mut Vec<Value>) -> bool {
        let events = std::mem::take(out);
        match sink {
            Some(tx) => events.into_iter().all(|e| tx.send(e).is_ok()),
            None => true,
        }
    }

    /// Generate the whole response from the first pass's chat stream. Returns the
    /// final response object, or None when a streaming client went away.
    async fn drive(mut self, first: axum::body::BodyDataStream, sink: Sink) -> Option<Value> {
        let mut out: Vec<Value> = Vec::new();
        let mut started = false;
        let mut body = Some(first);
        while let Some(mut stream) = body.take() {
            let pass_start = self.fold.output.len();
            self.fold.begin_pass();
            let mut split = SseSplitter::default();
            'chunks: while let Some(bytes) = stream.next().await {
                let Ok(bytes) = bytes else { break };
                for data in split.push(&bytes) {
                    if data.trim() == "[DONE]" {
                        break 'chunks;
                    }
                    let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
                        continue;
                    };
                    if !started {
                        started = true;
                        // The first chunk names the resolved model.
                        if let Some(m) = chunk.get("model").and_then(Value::as_str) {
                            self.fold.model = m.to_string();
                        }
                        self.start(&mut out);
                    }
                    self.fold.feed(&mut out, &chunk);
                    if !Self::flush(&sink, &mut out) {
                        return None;
                    }
                }
            }
            drop(stream);
            if !started {
                started = true;
                self.start(&mut out);
            }
            self.fold.end_pass(&mut out);
            if !Self::flush(&sink, &mut out) {
                return None;
            }

            // Run the MCP calls this pass made.
            let pending = std::mem::take(&mut self.fold.pending_mcp);
            let ran_any = !pending.is_empty();
            for idx in pending {
                self.fold.mcp_started(&mut out, idx);
                if !Self::flush(&sink, &mut out) {
                    return None;
                }
                let result = self.run_mcp(idx).await;
                self.fold.complete_mcp(&mut out, idx, result);
                if !Self::flush(&sink, &mut out) {
                    return None;
                }
            }
            // Another pass when the model only called MCP tools and nothing stopped it.
            let pass = &self.fold.output[pass_start..];
            let client_turn = pass.iter().any(|i| {
                matches!(
                    i["type"].as_str(),
                    Some("function_call") | Some("mcp_approval_request")
                )
            });
            if !ran_any || client_turn || !self.fold.pass_ok() {
                break;
            }
            self.messages.extend(output_to_chat(pass));
            // A forced tool choice applied to the first pass; the model answers now.
            if !self.tools.is_empty() {
                self.tool_choice = json!("auto");
            }
            let req = match self.chat_request() {
                Ok(r) => r,
                Err(e) => {
                    self.fold.error = Some(e);
                    break;
                }
            };
            let resp = crate::chat::chat_completions(
                State(self.state.clone()),
                self.headers.clone(),
                Json(req),
            )
            .await;
            if !resp.status().is_success() {
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 1 << 16)
                    .await
                    .unwrap_or_default();
                self.fold.error = Some(format!(
                    "generation after an MCP call failed: HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes)
                ));
                break;
            }
            body = Some(resp.into_body().into_data_stream());
        }

        let response = self.finish(&mut out);
        if let Some(msg) = self.fold.error.clone() {
            self.fold.ev(
                &mut out,
                json!({"type": "error", "code": "server_error", "message": msg, "param": Value::Null}),
            );
        }
        let kind = match response["status"].as_str() {
            Some("completed") => "response.completed",
            Some("failed") => "response.failed",
            _ => "response.incomplete",
        };
        self.fold
            .ev(&mut out, json!({"type": kind, "response": response}));
        Self::flush(&sink, &mut out);
        Some(response)
    }

    /// `response.created` / `response.in_progress`, then the items the run opens with.
    fn start(&mut self, out: &mut Vec<Value>) {
        let r = response_json(
            &self.meta,
            &self.fold.model,
            "in_progress",
            &[],
            Value::Null,
            Value::Null,
            None,
        );
        for kind in ["response.created", "response.in_progress"] {
            self.fold.ev(out, json!({"type": kind, "response": r}));
        }
        for item in std::mem::take(&mut self.pre_items) {
            self.fold.push_item(out, item);
        }
    }

    async fn run_mcp(&mut self, idx: usize) -> Result<String, String> {
        let item = self.fold.output[idx].clone();
        let name = item["name"].as_str().unwrap_or("").to_string();
        if self.mcp_calls_left == 0 {
            return Err("max_tool_calls reached".into());
        }
        self.mcp_calls_left -= 1;
        let Some(&server) = self.mcp_tool_server.get(&name) else {
            return Err(format!("unknown MCP tool '{name}'"));
        };
        call_mcp(
            &self.state,
            &self.mcp_specs[server],
            &name,
            item["arguments"].as_str().unwrap_or(""),
        )
        .await
    }

    /// The final object, and the store write.
    fn finish(&mut self, out: &mut Vec<Value>) -> Value {
        let (status, incomplete) = self.fold.finish(out);
        let response = response_json(
            &self.meta,
            &self.fold.model,
            status,
            &self.fold.output,
            self.fold.usage_json(),
            incomplete,
            self.fold.error.as_deref(),
        );
        if self.meta.store {
            let mut turn = std::mem::take(&mut self.input_msgs);
            turn.extend(output_to_chat(&self.fold.output));
            self.state
                .responses
                .lock()
                .expect("responses store")
                .insert(
                    self.meta.id.clone(),
                    StoredResponse {
                        response: response.clone(),
                        input_items: std::mem::take(&mut self.input_items),
                        turn,
                        previous: self.meta.previous_response_id.clone(),
                        bytes: 0,
                    },
                );
        }
        response
    }
}

/// Run one MCP tool call; the text the model gets back, or the error.
async fn call_mcp(
    state: &AppState,
    spec: &McpServerSpec,
    name: &str,
    arguments: &str,
) -> Result<String, String> {
    let args: Value = if arguments.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(arguments).map_err(|e| format!("arguments are not JSON: {e}"))?
    };
    let out = state.mcp.call_tool(spec, name, args).await?;
    if out.is_error {
        Err(out.text)
    } else {
        Ok(out.text)
    }
}

fn sse_event(v: &Value) -> Event {
    let kind = v["type"].as_str().unwrap_or("message").to_string();
    Event::default().event(kind).data(v.to_string())
}

// ----- handlers -------------------------------------------------------------

/// `POST /v1/responses`.
pub async fn create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let prep = match prepare(&state, body) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Prepared {
        meta,
        stream,
        chat_base,
        prefix_msgs,
        mut input_msgs,
        input_items,
        approvals,
        chain_outputs,
        client_tools,
        tool_choice,
        mcp_specs,
        max_mcp_calls,
    } = prep;

    // MCP: each server's tools, offered beside the client's functions. The listing is
    // an output item the first time this conversation sees the server.
    let mut pre_items: Vec<Value> = Vec::new();
    let mut tools = client_tools;
    let mut taken: std::collections::HashSet<String> = tools
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(String::from))
        .collect();
    let mut mcp_tool_server: HashMap<String, usize> = HashMap::new();
    let mut fold_tools: HashMap<String, (String, bool)> = HashMap::new();
    for (si, spec) in mcp_specs.iter().enumerate() {
        let listed_before = chain_outputs
            .iter()
            .any(|o| o["type"] == "mcp_list_tools" && o["server_label"] == spec.label.as_str());
        match state.mcp.list_tools(spec).await {
            Ok(list) => {
                let mut listed = Vec::with_capacity(list.len());
                for t in list {
                    listed.push(json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.input_schema,
                        "annotations": t.annotations,
                    }));
                    if !taken.insert(t.name.clone()) {
                        tracing::warn!(
                            server = %spec.label,
                            tool = %t.name,
                            "/v1/responses: MCP tool name already taken; not offered"
                        );
                        continue;
                    }
                    tools.push(json!({"type": "function", "function": {
                        "name": t.name,
                        "description": t.description.clone().unwrap_or_default(),
                        "parameters": t.input_schema,
                    }}));
                    mcp_tool_server.insert(t.name.clone(), si);
                    fold_tools.insert(
                        t.name.clone(),
                        (spec.label.clone(), !spec.needs_approval(&t.name)),
                    );
                }
                if !listed_before {
                    pre_items.push(json!({
                        "id": new_item_id("mcpl"),
                        "type": "mcp_list_tools",
                        "server_label": spec.label,
                        "tools": listed,
                        "error": Value::Null,
                    }));
                }
            }
            Err(e) => {
                tracing::warn!(server = %spec.label, "/v1/responses: MCP tools/list failed: {e}");
                pre_items.push(json!({
                    "id": new_item_id("mcpl"),
                    "type": "mcp_list_tools",
                    "server_label": spec.label,
                    "tools": [],
                    "error": e,
                }));
            }
        }
    }

    // Approvals the client answered: approved calls run now, their results (or the
    // refusal) take the approval's place in the conversation.
    let mut mcp_calls_left = max_mcp_calls;
    for a in &approvals {
        if !a.approve {
            continue;
        }
        let label = a.request["server_label"].as_str().unwrap_or("");
        let name = a.request["name"].as_str().unwrap_or("");
        let arguments = a.request["arguments"].as_str().unwrap_or("");
        let spec = mcp_specs
            .iter()
            .find(|s| s.label == label)
            .expect("checked in prepare");
        mcp_calls_left = mcp_calls_left.saturating_sub(1);
        let result = call_mcp(&state, spec, name, arguments).await;
        let mut item = json!({
            "id": new_item_id("mcp"),
            "type": "mcp_call",
            "approval_request_id": a.request["id"],
            "server_label": label,
            "name": name,
            "arguments": arguments,
            "output": Value::Null,
            "error": Value::Null,
        });
        match &result {
            Ok(t) => {
                item["output"] = json!(t);
                item["status"] = json!("completed");
            }
            Err(e) => {
                item["error"] = json!(e);
                item["status"] = json!("failed");
            }
        }
        input_msgs[a.msg_index]["content"] = json!(mcp_call_result(&item));
        pre_items.push(item);
    }

    let mut messages = prefix_msgs;
    messages.extend(input_msgs.iter().cloned());
    let run = Run {
        state: state.clone(),
        headers: headers.clone(),
        fold: Fold::new(meta.model.clone(), fold_tools),
        meta,
        chat_base,
        messages,
        tools,
        tool_choice,
        pre_items,
        mcp_specs,
        mcp_tool_server,
        mcp_calls_left,
        input_msgs,
        input_items,
    };
    let req = match run.chat_request() {
        Ok(r) => r,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e, Some("input")),
    };
    let inner = crate::chat::chat_completions(State(state), headers, Json(req)).await;
    if !inner.status().is_success() {
        return inner;
    }
    let request_id: Option<HeaderValue> = inner.headers().get("x-rustllama-request-id").cloned();
    let body = inner.into_body().into_data_stream();

    if stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
        // The run continues on its own task (MCP calls between passes); it stops when
        // the client goes away and its events can no longer be sent.
        tokio::spawn(run.drive(body, Some(tx)));
        let events = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv()
                .await
                .map(|v| (Ok::<Event, Infallible>(sse_event(&v)), rx))
        });
        let mut resp = Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response();
        if let Some(v) = request_id {
            resp.headers_mut().insert("x-rustllama-request-id", v);
        }
        return resp;
    }
    let response = run
        .drive(body, None)
        .await
        .expect("a run without a client sink always finishes");
    if response["status"] == "failed" {
        let msg = response["error"]["message"]
            .as_str()
            .unwrap_or("generation failed")
            .to_string();
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {
                "message": msg,
                "type": "server_error",
                "param": Value::Null,
                "code": Value::Null,
            }})),
        )
            .into_response();
    }
    let mut resp = Json(response).into_response();
    if let Some(v) = request_id {
        resp.headers_mut().insert("x-rustllama-request-id", v);
    }
    resp
}

/// `GET /v1/responses/{id}`.
pub async fn get(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let store = state.responses.lock().expect("responses store");
    match store.map.get(&id) {
        Some(r) => Json(r.response.clone()).into_response(),
        None => not_found(&id),
    }
}

/// `DELETE /v1/responses/{id}`.
pub async fn delete(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if state.responses.lock().expect("responses store").remove(&id) {
        Json(json!({"id": id, "object": "response", "deleted": true})).into_response()
    } else {
        not_found(&id)
    }
}

#[derive(Debug, Deserialize)]
pub struct InputItemsQuery {
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    /// `asc` | `desc` (default).
    #[serde(default)]
    order: Option<String>,
}

/// `GET /v1/responses/{id}/input_items`.
pub async fn input_items(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<InputItemsQuery>,
) -> Response {
    let store = state.responses.lock().expect("responses store");
    let Some(rec) = store.map.get(&id) else {
        return not_found(&id);
    };
    let mut items: Vec<&Value> = rec.input_items.iter().collect();
    if q.order.as_deref() != Some("asc") {
        items.reverse();
    }
    if let Some(after) = q.after.as_deref() {
        if let Some(pos) = items.iter().position(|i| i["id"] == after) {
            items.drain(..=pos);
        }
    }
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let has_more = items.len() > limit;
    items.truncate(limit);
    Json(json!({
        "object": "list",
        "data": items,
        "first_id": items.first().map(|i| i["id"].clone()),
        "last_id": items.last().map(|i| i["id"].clone()),
        "has_more": has_more,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_all(fold: &mut Fold, chunks: &[Value]) -> Vec<Value> {
        let mut out = Vec::new();
        for c in chunks {
            fold.feed(&mut out, c);
        }
        out
    }

    fn delta(d: Value) -> Value {
        json!({"model": "m", "choices": [{"index": 0, "delta": d, "finish_reason": Value::Null}]})
    }

    fn finish(reason: &str) -> Value {
        json!({"model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
    }

    fn fold() -> Fold {
        Fold::new(String::new(), HashMap::new())
    }

    #[test]
    fn string_input_is_one_user_message() {
        let (msgs, items, _) = input_to_messages(&json!("hi"), &[], &[]).unwrap();
        assert_eq!(msgs, vec![json!({"role": "user", "content": "hi"})]);
        assert_eq!(items[0]["type"], "message");
        assert!(items[0]["id"].as_str().unwrap().starts_with("msg_"));
    }

    #[test]
    fn items_become_chat_turns() {
        let input = json!([
            {"role": "developer", "content": "be brief"},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look: "},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"},
            {"type": "function_call", "call_id": "c2", "name": "get_time", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "rain"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "noon"}]},
            {"type": "reasoning", "id": "rs_1", "summary": []}
        ]);
        let (msgs, items, _) = input_to_messages(&input, &[], &[]).unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0], json!({"role": "system", "content": "be brief"}));
        assert_eq!(msgs[1]["content"][1]["type"], "image_url");
        assert_eq!(
            msgs[1]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        // Both calls join the assistant turn they follow.
        assert_eq!(msgs[2]["content"], "calling");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[2]["tool_calls"][1]["function"]["name"], "get_time");
        assert_eq!(
            msgs[3],
            json!({"role": "tool", "tool_call_id": "c1", "content": "rain", "name": "get_weather"})
        );
        assert_eq!(msgs[4]["content"], "noon");
        assert_eq!(msgs[4]["name"], "get_time");
        assert_eq!(items.len(), 8);
        assert!(
            input_to_messages(&json!([{"type": "item_reference", "id": "x"}]), &[], &[]).is_err()
        );
        assert!(input_to_messages(
            &json!([{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}]),
            &[],
            &[]
        )
        .is_err());
    }

    #[test]
    fn mcp_items_and_approvals_become_chat_turns() {
        let prior_outputs = vec![json!({
            "type": "mcp_approval_request", "id": "mcpr_1", "server_label": "docs",
            "name": "read", "arguments": "{\"p\":\"a\"}"
        })];
        let input = json!([
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "docs", "tools": []},
            {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "list",
             "arguments": "{}", "output": "a b", "error": null},
            {"type": "mcp_approval_response", "approval_request_id": "mcpr_1", "approve": true}
        ]);
        let (msgs, items, approvals) = input_to_messages(&input, &[], &prior_outputs).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["tool_calls"][0]["id"], "mcp_1");
        assert_eq!(msgs[1], tool_message("mcp_1", "list", "a b"));
        assert_eq!(msgs[2]["tool_call_id"], "mcpr_1");
        assert_eq!(approvals.len(), 1);
        assert_eq!(approvals[0].msg_index, 2);
        assert!(approvals[0].approve);
        assert_eq!(approvals[0].request["name"], "read");
        assert_eq!(items.len(), 3);
        let missing = json!([{"type": "mcp_approval_response", "approval_request_id": "nope", "approve": true}]);
        assert!(input_to_messages(&missing, &[], &prior_outputs).is_err());
    }

    #[test]
    fn tools_and_formats_translate() {
        let tools = json!([
            {"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}},
            {"type": "web_search"},
            {"type": "mcp", "server_label": "x"},
            {"type": "function", "name": "g"}
        ]);
        let t = tools_to_chat(&tools);
        assert_eq!(t.len(), 2);
        assert_eq!(t[0]["function"]["name"], "f");
        assert_eq!(t[1]["function"]["parameters"]["type"], "object");
        assert!(tools_to_chat(&json!([{"type": "web_search"}])).is_empty());
        assert_eq!(
            tool_choice_to_chat(&json!({"type": "function", "name": "f"})),
            json!({"type": "function", "function": {"name": "f"}})
        );
        assert_eq!(
            tool_choice_to_chat(&json!({"type": "mcp", "server_label": "x", "name": "read"})),
            json!({"type": "function", "function": {"name": "read"}})
        );
        assert_eq!(tool_choice_to_chat(&json!("required")), json!("required"));
        let f = format_to_chat(
            &json!({"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}}),
        )
        .unwrap();
        assert_eq!(f["json_schema"]["schema"]["type"], "object");
        assert!(format_to_chat(&json!({"format": {"type": "text"}})).is_none());
    }

    #[test]
    fn fold_reasoning_text_and_usage() {
        let mut fold = fold();
        let mut out = feed_all(
            &mut fold,
            &[
                delta(json!({"role": "assistant"})),
                delta(json!({"reasoning_content": "\n"})),
                delta(json!({"reasoning_content": "think"})),
                delta(json!({"content": "\n\n"})),
                delta(json!({"content": "Hello"})),
                delta(json!({"content": " world"})),
                finish("stop"),
                json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 5, "cache_hit_tokens": 3}}),
            ],
        );
        let (status, incomplete) = fold.finish(&mut out);
        assert_eq!(status, "completed");
        assert!(incomplete.is_null());
        assert_eq!(fold.output.len(), 2);
        assert_eq!(fold.output[0]["type"], "reasoning");
        assert_eq!(fold.output[0]["content"][0]["text"], "\nthink");
        assert_eq!(fold.output[1]["content"][0]["text"], "\n\nHello world");
        let u = fold.usage_json();
        assert_eq!(u["input_tokens"], 7);
        assert_eq!(u["output_tokens"], 5);
        assert_eq!(u["input_tokens_details"]["cached_tokens"], 3);
        assert_eq!(u["output_tokens_details"]["reasoning_tokens"], 2);
        // Sequence numbers count up from 0 without gaps.
        for (i, e) in out.iter().enumerate() {
            assert_eq!(e["sequence_number"], i as u64);
        }
        let kinds: Vec<&str> = out.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ]
        );
    }

    #[test]
    fn fold_tool_calls_drop_leading_whitespace() {
        let mut fold = fold();
        let mut out = feed_all(
            &mut fold,
            &[
                delta(json!({"content": "\n"})),
                delta(
                    json!({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                    "function": {"name": "f", "arguments": ""}}]}),
                ),
                delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"x\":"}}]})),
                delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]})),
                delta(
                    json!({"tool_calls": [{"index": 1, "id": "call_b", "type": "function",
                    "function": {"name": "g", "arguments": "{}"}}]}),
                ),
                finish("tool_calls"),
            ],
        );
        fold.finish(&mut out);
        assert_eq!(fold.output.len(), 2);
        assert_eq!(fold.output[0]["type"], "function_call");
        assert_eq!(fold.output[0]["call_id"], "call_a");
        assert_eq!(fold.output[0]["arguments"], "{\"x\":1}");
        assert_eq!(fold.output[1]["name"], "g");
        assert_eq!(fold.output[1]["arguments"], "{}");
        let chat = output_to_chat(&fold.output);
        assert_eq!(chat.len(), 1);
        assert!(chat[0]["content"].is_null());
        assert_eq!(chat[0]["tool_calls"][1]["id"], "call_b");
    }

    #[test]
    fn fold_mcp_calls_wait_to_run_and_approvals_are_whole() {
        let mut tools = HashMap::new();
        tools.insert("read".to_string(), ("docs".to_string(), true));
        tools.insert("write".to_string(), ("docs".to_string(), false));
        let mut fold = Fold::new(String::new(), tools);
        let mut out = feed_all(
            &mut fold,
            &[
                delta(json!({"content": "Let me look."})),
                delta(
                    json!({"tool_calls": [{"index": 0, "id": "c0", "type": "function",
                    "function": {"name": "read", "arguments": "{\"p\":"}}]}),
                ),
                delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"a\"}"}}]})),
                finish("tool_calls"),
            ],
        );
        fold.end_pass(&mut out);
        assert_eq!(fold.pending_mcp, vec![1]);
        assert_eq!(fold.output[1]["type"], "mcp_call");
        assert_eq!(fold.output[1]["status"], "in_progress");
        assert_eq!(fold.output[1]["arguments"], "{\"p\":\"a\"}");
        let kinds: Vec<&str> = out.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert!(kinds.contains(&"response.mcp_call_arguments.delta"));
        assert!(kinds.contains(&"response.mcp_call_arguments.done"));
        // Not done until it ran.
        assert_eq!(*kinds.last().unwrap(), "response.mcp_call_arguments.done");
        out.clear();
        let idx = fold.pending_mcp.pop().unwrap();
        fold.mcp_started(&mut out, idx);
        fold.complete_mcp(&mut out, idx, Ok("contents".into()));
        let kinds: Vec<&str> = out.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "response.mcp_call.in_progress",
                "response.mcp_call.completed",
                "response.output_item.done"
            ]
        );
        assert_eq!(fold.output[1]["output"], "contents");
        let chat = output_to_chat(&fold.output);
        assert_eq!(chat.len(), 2);
        assert_eq!(chat[0]["content"], "Let me look.");
        assert_eq!(chat[0]["tool_calls"][0]["id"], fold.output[1]["id"]);
        assert_eq!(chat[1]["role"], "tool");
        assert_eq!(chat[1]["content"], "contents");

        // Second pass: a call that needs approval comes out whole, nothing to run.
        fold.begin_pass();
        let mut out = feed_all(
            &mut fold,
            &[
                delta(
                    json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                    "function": {"name": "write", "arguments": "{}"}}]}),
                ),
                finish("tool_calls"),
            ],
        );
        fold.end_pass(&mut out);
        assert!(fold.pending_mcp.is_empty());
        assert_eq!(fold.output[2]["type"], "mcp_approval_request");
        assert_eq!(fold.output[2]["server_label"], "docs");
        let kinds: Vec<&str> = out.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            ["response.output_item.added", "response.output_item.done"]
        );
        let (status, _) = fold.finish(&mut out);
        assert_eq!(status, "completed");
        // The answered check counts the approval request: no empty message is added.
        assert_eq!(fold.output.len(), 3);
    }

    #[test]
    fn fold_length_is_incomplete_and_empty_output_gets_a_message() {
        let mut fold = super::tests::fold();
        let mut out = feed_all(
            &mut fold,
            &[delta(json!({"content": "abc"})), finish("length")],
        );
        let (status, incomplete) = fold.finish(&mut out);
        assert_eq!(status, "incomplete");
        assert_eq!(incomplete["reason"], "max_output_tokens");
        assert_eq!(fold.output[0]["status"], "incomplete");

        let mut fold = super::tests::fold();
        let mut out = feed_all(&mut fold, &[finish("stop")]);
        fold.finish(&mut out);
        assert_eq!(fold.output.len(), 1);
        assert_eq!(fold.output[0]["type"], "message");
        assert_eq!(fold.output[0]["content"][0]["text"], "");
    }

    #[test]
    fn sse_splitter_handles_split_chunks() {
        let mut s = SseSplitter::default();
        assert!(s.push(b"data: {\"a\"").is_empty());
        let got = s.push(b":1}\n\n: keep-alive\n\ndata: [DONE]\n\n");
        assert_eq!(got, vec!["{\"a\":1}".to_string(), "[DONE]".to_string()]);
    }

    #[test]
    fn store_walks_the_chain_and_reports_a_gap() {
        let mut st = ResponseStore::default();
        let rec = |turn: &str, prev: Option<&str>| StoredResponse {
            response: json!({"output": [{"type": "message", "id": turn}]}),
            input_items: Vec::new(),
            turn: vec![json!(turn)],
            previous: prev.map(String::from),
            bytes: 0,
        };
        st.insert("a".into(), rec("1", None));
        st.insert("b".into(), rec("2", Some("a")));
        st.insert("c".into(), rec("3", Some("b")));
        assert_eq!(
            st.history("c").unwrap(),
            vec![json!("1"), json!("2"), json!("3")]
        );
        let outs: Vec<Value> = st.chain("c").unwrap().outputs;
        assert_eq!(outs.len(), 3);
        assert_eq!(outs[0]["id"], "1");
        assert!(st.remove("a"));
        assert_eq!(st.history("c").unwrap_err(), "a");
        assert_eq!(st.history("zzz").unwrap_err(), "zzz");
    }
}
