//! Shortening a conversation that no longer fits the model's context window, on the
//! server — `[server].compaction` (env `RUSTLLAMA_COMPACTION`), OFF by default.
//!
//! Off is the default because an agent client (opencode, Claude Code, Continue) manages
//! its own history: it decides what to drop or summarize and keeps its view of the
//! conversation in step with what the model saw. A server that rewrote the conversation
//! underneath it would break that. With compaction off, a prompt that does not fit is a
//! 400 in the error shape each API's clients recognize as "context full"
//! ([`crate::ContextOverflow`]) — which is what makes such a client compact.
//!
//! A request can ask for itself ([`request_mode`]: a `compaction` field, or the Responses
//! API's `truncation`), whatever the server default — rustllama's own GUI, `chat` REPL and
//! TUI do (`[ui].compaction`, default summarize), since they keep no history of their own
//! to shorten.
//!
//! On, for a client that does not compact (a plain chat UI, a script, a client with its
//! compaction disabled), a chat request whose prompt + generation room exceeds the
//! window keeps:
//!   - its leading system / developer messages,
//!   - the longest run of LATEST turns that fits — the run starts at a user message, so
//!     an assistant tool call is never parted from its result,
//!
//! and in place of the turns before that run, either nothing (`"truncate"`, what the
//! OpenAI Responses API's per-request `truncation: "auto"` does) or a summary of them
//! written by the loaded model (`"summarize"`) appended to the system message. The
//! response says what happened in an `x-rustllama-compaction` header. Turns are dropped
//! whole; a single latest turn too long by itself is still the 400.
//!
//! The summary runs under the model's own gate (it is a generation like any other) and
//! in pieces when the dropped turns are themselves longer than the window: each piece is
//! summarized together with the summary so far.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use axum::http::HeaderValue;
use axum::response::Response;
use futures::StreamExt;
use rustllama_engine::{ChatMessage, SamplingParams};
use serde_json::Value;

/// What the server does with a conversation longer than the context window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Nothing: the request is a 400 the client compacts on (the default).
    Off,
    /// Drop the oldest turns (after the system messages) until it fits.
    Truncate,
    /// Drop them, and append a summary of them to the system message.
    Summarize,
}

impl Mode {
    fn code(self) -> u8 {
        match self {
            Mode::Off => 0,
            Mode::Truncate => 1,
            Mode::Summarize => 2,
        }
    }

    fn from_code(c: u8) -> Mode {
        match c {
            1 => Mode::Truncate,
            2 => Mode::Summarize,
            _ => Mode::Off,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Truncate => "truncate",
            Mode::Summarize => "summarize",
        }
    }
}

/// A `[server].compaction` / `RUSTLLAMA_COMPACTION` value. `None` for an unknown one.
pub fn parse_mode(s: &str) -> Option<Mode> {
    match rustllama_config::canonical_compaction(s)? {
        "truncate" => Some(Mode::Truncate),
        "summarize" => Some(Mode::Summarize),
        _ => Some(Mode::Off),
    }
}

static CONFIG_MODE: AtomicU8 = AtomicU8::new(0);

/// Install `[server].compaction` (the serve path calls it at startup). An unknown value
/// is a warning and leaves compaction off.
pub fn set_compaction(config_value: &str) {
    let mode = parse_mode(config_value).unwrap_or_else(|| {
        tracing::warn!(
            value = config_value,
            "[server].compaction: unknown value (off | truncate | summarize) — compaction stays off"
        );
        Mode::Off
    });
    CONFIG_MODE.store(mode.code(), Ordering::Relaxed);
}

/// The server's mode: `RUSTLLAMA_COMPACTION` (read once) over `[server].compaction`.
pub fn configured() -> Mode {
    static ENV: OnceLock<Option<Mode>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        let v = std::env::var("RUSTLLAMA_COMPACTION").ok()?;
        let m = parse_mode(&v);
        if m.is_none() {
            tracing::warn!(value = %v, "RUSTLLAMA_COMPACTION: unknown value — ignored");
        }
        m
    });
    env.unwrap_or_else(|| Mode::from_code(CONFIG_MODE.load(Ordering::Relaxed)))
}

/// The mode for one request. Its own `compaction` (a rustllama extension: `"off"` |
/// `"truncate"` | `"summarize"`) wins — rustllama's own clients (GUI, `chat`, the TUI)
/// send their `[ui].compaction` there, so they compact while API clients that manage
/// their own history get the server's default (off). Then its `truncation` (the OpenAI
/// Responses field, accepted on chat completions too): `"auto"` asks for the oldest turns
/// to be dropped — a server set to summarize summarizes them instead; `"disabled"` asks
/// for none (the client compacts). Then the server's.
pub fn request_mode(compaction: Option<&str>, truncation: Option<&str>) -> Mode {
    if let Some(m) = compaction.and_then(parse_mode) {
        return m;
    }
    let server = configured();
    match truncation.map(str::trim) {
        Some(t) if t.eq_ignore_ascii_case("auto") => {
            if server == Mode::Summarize {
                Mode::Summarize
            } else {
                Mode::Truncate
            }
        }
        Some(t) if t.eq_ignore_ascii_case("disabled") => Mode::Off,
        _ => server,
    }
}

/// Which messages a compacted request keeps: `[0, head_end)` (the system messages) and
/// `[tail_start, n)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub head_end: usize,
    pub tail_start: usize,
}

/// The outcome of [`plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Planned {
    /// The conversation fits as it is.
    Fits,
    /// It fits once the messages between the plan's head and tail are dropped.
    Compact(Plan),
    /// It does not fit even as the system messages + the latest turn (or the prompt
    /// could not be counted): left to the caller's overflow error.
    Impossible,
}

/// Choose the messages to keep so the prompt is at most `budget` tokens. `roles` are the
/// messages' roles in order; `count(t)` renders the system messages + the messages from
/// `t` on and returns the prompt's tokens (`None` if it cannot render). The kept run
/// starts at a user message; the longest run that fits wins (a binary search over the
/// user messages — a later start never has more tokens).
pub fn plan(
    roles: &[&str],
    budget: usize,
    count: &mut dyn FnMut(usize) -> Option<usize>,
) -> Planned {
    let head_end = roles
        .iter()
        .take_while(|r| matches!(**r, "system" | "developer"))
        .count();
    match count(head_end) {
        Some(n) if n <= budget => return Planned::Fits,
        Some(_) => {}
        None => return Planned::Impossible,
    }
    let starts: Vec<usize> = (head_end + 1..roles.len())
        .filter(|&i| roles[i] == "user")
        .collect();
    // Smallest start whose prompt fits; `fits` is monotone over `starts`.
    let (mut lo, mut hi) = (0usize, starts.len());
    let mut best = None;
    while lo < hi {
        let mid = (lo + hi) / 2;
        match count(starts[mid]) {
            Some(n) if n <= budget => {
                best = Some(starts[mid]);
                hi = mid;
            }
            Some(_) => lo = mid + 1,
            None => return Planned::Impossible,
        }
    }
    match best {
        Some(tail_start) => Planned::Compact(Plan {
            head_end,
            tail_start,
        }),
        None => Planned::Impossible,
    }
}

/// The token budgets of one compaction: the prompt must leave `reserve` tokens to
/// generate in and, when summarizing, `summary` tokens for the summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub prompt: usize,
    pub summary: usize,
}

/// [`Budget`] for a `max_ctx` window, a request asking for `max_tokens` (0 = unset), and
/// `mode`. The generation room is the request's ask, at least 256 and at most a quarter
/// of the window (unset: 1024); the summary gets an eighth of the window, 128..=1024;
/// 256 tokens are left for the summary's wrapper and what the server adds to a prompt
/// (the tool-environment hint).
pub fn budget(max_ctx: usize, max_tokens: usize, mode: Mode) -> Budget {
    let quarter = max_ctx / 4;
    let reserve = if max_tokens == 0 {
        1024
    } else {
        max_tokens.max(256)
    }
    .min(quarter);
    let summary = if mode == Mode::Summarize {
        (max_ctx / 8).clamp(128, 1024)
    } else {
        0
    };
    Budget {
        prompt: max_ctx.saturating_sub(reserve + summary + 256),
        summary,
    }
}

/// What a compaction did, for the response header and the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub mode: Mode,
    pub dropped: usize,
    pub tokens_before: usize,
}

impl Report {
    /// Add `x-rustllama-compaction: <mode>; dropped_messages=<n>; prompt_tokens=<before>`.
    pub fn annotate(&self, resp: &mut Response) {
        let v = format!(
            "{}; dropped_messages={}; prompt_tokens={}",
            self.mode.name(),
            self.dropped,
            self.tokens_before
        );
        if let Ok(h) = HeaderValue::from_str(&v) {
            resp.headers_mut().insert("x-rustllama-compaction", h);
        }
    }
}

/// The text a summary is put into the system message with.
pub fn summary_block(summary: &str) -> String {
    format!(
        "[Summary of the earlier part of this conversation — its turns no longer fit the \
         context window]\n{}",
        summary.trim()
    )
}

/// One message as a line of the transcript the summarizer reads: its role, its text, and
/// for an OpenAI-shaped message its tool calls.
pub fn transcript_line(role: &str, text: &str, tool_calls: Option<&Value>) -> String {
    let mut line = format!("{role}: {}", text.trim());
    if let Some(calls) = tool_calls.and_then(Value::as_array) {
        for c in calls {
            let f = c.get("function").unwrap_or(c);
            let name = f.get("name").and_then(Value::as_str).unwrap_or("?");
            let args = match f.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(v) => v.to_string(),
                None => String::new(),
            };
            line.push_str(&format!("\n[tool call] {name}({args})"));
        }
    }
    line
}

const SUMMARIZER_SYSTEM: &str = "You condense conversations. Summarize the conversation \
excerpt the user gives you so that it can stand in for it: keep every fact, decision, \
requirement, name, file path, code identifier, number, result of a tool call, open \
question and the state of any task in progress. Drop pleasantries and repetition. Write \
in the language of the conversation, in plain prose or terse bullets. Output only the \
summary.";

/// Summarize `lines` (a transcript, one entry a message) with the loaded model, in
/// pieces that fit its window, each folded into the summary so far. At most
/// `summary_tokens` tokens. Holds one admission of the model for all the pieces.
pub async fn summarize(
    serving: &crate::ServingModel,
    priority: rustllama_engine::batch_scheduler::Priority,
    lines: Vec<String>,
    summary_tokens: usize,
) -> Result<String, String> {
    let tokenizer = serving
        .engine
        .tokenizer_arc()
        .ok_or_else(|| "the model has no tokenizer".to_string())?;
    let max_ctx = serving.engine.max_ctx();
    let count = |s: &str| -> usize {
        tokenizer
            .encode(s, false)
            .map(|v| v.len())
            // A text that does not tokenize: assume ~3 bytes a token.
            .unwrap_or(s.len() / 3 + 1)
    };
    // A piece holds the instructions, the summary so far and the excerpt; the
    // generation room follows.
    let piece_tokens = max_ctx.saturating_sub(2 * summary_tokens + 512);
    if piece_tokens < 256 {
        return Err(format!(
            "context window of {max_ctx} tokens is too small to summarize in"
        ));
    }
    let mut pieces: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_tokens = 0usize;
    for line in lines {
        let mut line = line;
        let mut n = count(&line);
        if n > piece_tokens {
            // One message longer than a piece: its head, cut by bytes in proportion.
            let keep = line.len() * piece_tokens / n * 9 / 10;
            let mut cut = keep.min(line.len());
            while !line.is_char_boundary(cut) {
                cut -= 1;
            }
            line.truncate(cut);
            line.push_str(" […]");
            n = count(&line);
        }
        if cur_tokens + n > piece_tokens && !cur.is_empty() {
            pieces.push(std::mem::take(&mut cur));
            cur_tokens = 0;
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(&line);
        cur_tokens += n + 2;
    }
    if !cur.is_empty() {
        pieces.push(cur);
    }

    let handle = serving
        .try_acquire_with_priority(priority)
        .await
        .map_err(|e| format!("model busy: {e:?}"))?;
    let mut sampling = SamplingParams {
        temperature: 0.0,
        max_tokens: summary_tokens as u32,
        // A reasoning model answers at once: no thinking span to strip or wait for.
        reasoning_budget: Some(0),
        ..SamplingParams::default()
    };
    let mut kw = rustllama_tokenizer::TemplateKwargs::new();
    kw.insert("enable_thinking".into(), Value::Bool(false));
    kw.insert("thinking".into(), Value::Bool(false));
    sampling.chat_template_kwargs = Some(kw);

    let mut summary = String::new();
    for piece in pieces {
        let user = if summary.is_empty() {
            format!("Conversation excerpt:\n\n{piece}")
        } else {
            format!(
                "Summary of the conversation before this excerpt (fold it into yours):\n\n\
                 {summary}\n\nConversation excerpt:\n\n{piece}"
            )
        };
        let msgs = vec![
            ChatMessage::text("system", SUMMARIZER_SYSTEM),
            ChatMessage::text("user", user),
        ];
        let mut stream = handle
            .engine
            .chat(&msgs, &sampling)
            .map_err(|e| e.to_string())?;
        let mut text = String::new();
        while let Some(t) = stream.next().await {
            text.push_str(&t.map_err(|e| e.to_string())?.text);
        }
        let sp = crate::reasoning::splitter_for_messages(
            serving,
            true,
            &msgs,
            sampling.chat_template_kwargs.as_ref(),
        );
        let (_, answer) = crate::reasoning::split_whole(sp, &text);
        let answer = answer.trim();
        if !answer.is_empty() {
            summary = answer.to_string();
        }
    }
    if summary.is_empty() {
        return Err("the model wrote an empty summary".into());
    }
    Ok(summary)
}

/// What [`decide`] settled on: the messages to keep, the summary of the dropped ones
/// (summarize mode, when the model wrote one), and the report.
pub struct Outcome {
    pub plan: Plan,
    pub summary: Option<String>,
    pub report: Report,
}

impl Outcome {
    /// The summary as the text to append to the system message.
    pub fn summary_block(&self) -> Option<String> {
        self.summary.as_deref().map(summary_block)
    }
}

/// [`plan`] + [`summarize`] over a conversation as OpenAI-shaped JSON messages (`role`,
/// `content` text, optional `tool_calls`) — every API's handler builds that view of its
/// own messages, then applies the outcome to them (drop `plan.head_end..plan.tail_start`,
/// put the summary into the last leading system message or a new first one). The prompt
/// is counted as the model's template renders it with `tools` (OpenAI-shaped) and
/// `kwargs`; `max_tokens` is the request's generation ask (0 = unset). `None` when
/// nothing is to change: the conversation fits, or not even its latest turn does (the
/// handler's clamp then sends the context-full 400), or there is no tokenizer.
#[allow(clippy::too_many_arguments)]
pub async fn decide(
    serving: &crate::ServingModel,
    priority: rustllama_engine::batch_scheduler::Priority,
    json: &[Value],
    tools: Option<&Value>,
    kwargs: Option<&rustllama_tokenizer::TemplateKwargs>,
    max_tokens: usize,
    mode: Mode,
) -> Option<Outcome> {
    if mode == Mode::Off {
        return None;
    }
    let tokenizer = serving.engine.tokenizer_arc()?;
    let max_ctx = serving.engine.max_ctx();
    let budget = budget(max_ctx, max_tokens, mode);
    let roles: Vec<&str> = json
        .iter()
        .map(|m| m.get("role").and_then(Value::as_str).unwrap_or(""))
        .collect();
    let head_end = roles
        .iter()
        .take_while(|r| matches!(**r, "system" | "developer"))
        .count();
    let mut tokens_before = 0usize;
    let mut count = |t: usize| -> Option<usize> {
        let kept: Vec<Value> = json[..head_end]
            .iter()
            .chain(json[t..].iter())
            .cloned()
            .collect();
        let prompt = tokenizer
            .render_chat_messages_json_with_kwargs(&kept, true, tools, kwargs)
            .ok()?;
        let n = tokenizer
            .encode(&prompt, tokenizer.add_bos_token())
            .ok()?
            .len();
        if t == head_end {
            tokens_before = n;
        }
        Some(n)
    };
    let plan = match plan(&roles, budget.prompt, &mut count) {
        Planned::Compact(p) => p,
        Planned::Fits | Planned::Impossible => return None,
    };
    let mut mode = mode;
    let mut summary = None;
    if mode == Mode::Summarize {
        let lines: Vec<String> = json[plan.head_end..plan.tail_start]
            .iter()
            .map(|m| {
                transcript_line(
                    m.get("role").and_then(Value::as_str).unwrap_or(""),
                    m.get("content").and_then(Value::as_str).unwrap_or(""),
                    m.get("tool_calls"),
                )
            })
            .collect();
        match summarize(serving, priority, lines, budget.summary).await {
            Ok(s) => summary = Some(s),
            Err(e) => {
                tracing::warn!(error = %e, "compaction: summary failed — dropping the turns instead");
                mode = Mode::Truncate;
            }
        }
    }
    let dropped = plan.tail_start - plan.head_end;
    tracing::info!(
        mode = ?mode,
        dropped_messages = dropped,
        prompt_tokens = tokens_before,
        max_ctx,
        "compaction: conversation shortened to fit the context window"
    );
    Some(Outcome {
        plan,
        summary,
        report: Report {
            mode,
            dropped,
            tokens_before,
        },
    })
}

/// Apply an [`Outcome`] to a handler's own message list: drop the planned range, and put
/// the summary block into the last leading system message (`append`) or a new first one
/// (`new_system`).
pub fn apply<T>(
    msgs: &mut Vec<T>,
    outcome: &Outcome,
    append: impl FnOnce(&mut T, &str),
    new_system: impl FnOnce(String) -> T,
) {
    let plan = outcome.plan;
    msgs.drain(plan.head_end..plan.tail_start);
    if let Some(block) = outcome.summary_block() {
        if plan.head_end > 0 {
            append(&mut msgs[plan.head_end - 1], &block);
        } else {
            msgs.insert(0, new_system(block));
        }
    }
}

/// Append `block` to a system message's text, a blank line apart.
pub fn append_text(text: &mut String, block: &str) {
    if !text.is_empty() {
        text.push_str(
            "

",
        );
    }
    text.push_str(block);
}

/// [`decide`] + [`apply`] for a handler holding engine [`ChatMessage`]s (the Anthropic
/// and plain Ollama paths).
pub async fn compact_messages(
    serving: &crate::ServingModel,
    priority: rustllama_engine::batch_scheduler::Priority,
    msgs: &mut Vec<ChatMessage>,
    tools: Option<&Value>,
    kwargs: Option<&rustllama_tokenizer::TemplateKwargs>,
    max_tokens: usize,
    mode: Mode,
) -> Option<Report> {
    if mode == Mode::Off {
        return None;
    }
    let json: Vec<Value> = msgs
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();
    let outcome = decide(serving, priority, &json, tools, kwargs, max_tokens, mode).await?;
    apply(
        msgs,
        &outcome,
        |m, b| append_text(&mut m.content, b),
        |b| ChatMessage::text("system", b),
    );
    Some(outcome.report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes() {
        assert_eq!(parse_mode("off"), Some(Mode::Off));
        assert_eq!(parse_mode(""), Some(Mode::Off));
        assert_eq!(parse_mode("Truncate"), Some(Mode::Truncate));
        assert_eq!(parse_mode("summarize"), Some(Mode::Summarize));
        assert_eq!(parse_mode("on"), Some(Mode::Summarize));
        assert_eq!(parse_mode("sometimes"), None);
    }

    /// Tokens: 10 for the system message, then each message's own count.
    fn counter<'a>(sizes: &'a [usize]) -> impl FnMut(usize) -> Option<usize> + 'a {
        move |t| Some(sizes[0] + sizes[t..].iter().sum::<usize>())
    }

    #[test]
    fn plan_keeps_the_longest_tail_from_a_user_turn() {
        // system, user, assistant, tool, user, assistant, user
        let roles = [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
            "user",
        ];
        let sizes = [10, 50, 40, 30, 20, 20, 10];
        // Everything: 180.
        assert_eq!(plan(&roles, 180, &mut counter(&sizes)), Planned::Fits);
        // 70 fits from message 4 on (10 + 20 + 20 + 10 = 60), not from 1.
        assert_eq!(
            plan(&roles, 70, &mut counter(&sizes)),
            Planned::Compact(Plan {
                head_end: 1,
                tail_start: 4
            })
        );
        // 25: only the last user turn (10 + 10 = 20).
        assert_eq!(
            plan(&roles, 25, &mut counter(&sizes)),
            Planned::Compact(Plan {
                head_end: 1,
                tail_start: 6
            })
        );
        // 15: not even that.
        assert_eq!(plan(&roles, 15, &mut counter(&sizes)), Planned::Impossible);
        // The kept run never starts at the assistant / tool messages (2, 3, 5).
        assert_eq!(
            plan(&roles, 105, &mut counter(&sizes)),
            Planned::Compact(Plan {
                head_end: 1,
                tail_start: 4
            })
        );
    }

    #[test]
    fn plan_without_a_system_message() {
        let roles = ["user", "assistant", "user"];
        let sizes = [0, 30, 30, 30];
        // count(t) = sum of sizes[t+1..] here: shift by one for the absent system.
        let mut count = |t: usize| Some(sizes[t + 1..].iter().sum::<usize>());
        assert_eq!(
            plan(&roles, 40, &mut count),
            Planned::Compact(Plan {
                head_end: 0,
                tail_start: 2
            })
        );
    }

    #[test]
    fn budgets() {
        let b = budget(8192, 0, Mode::Summarize);
        assert_eq!(b.summary, 1024);
        assert_eq!(b.prompt, 8192 - 1024 - 1024 - 256);
        let b = budget(8192, 100, Mode::Truncate);
        assert_eq!(b.summary, 0);
        assert_eq!(b.prompt, 8192 - 256 - 256);
        // A huge ask is capped at a quarter of the window.
        let b = budget(4096, 100_000, Mode::Truncate);
        assert_eq!(b.prompt, 4096 - 1024 - 256);
    }

    #[test]
    fn transcript_lines_carry_tool_calls() {
        let calls = serde_json::json!([{"type": "function", "function": {"name": "ls", "arguments": "{\"path\":\"/\"}"}}]);
        let l = transcript_line("assistant", "", Some(&calls));
        assert_eq!(l, "assistant: \n[tool call] ls({\"path\":\"/\"})");
    }
}
