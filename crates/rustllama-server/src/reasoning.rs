//! Reasoning ("thinking") models on the chat APIs.
//!
//! REQUEST side: every API's way of switching a hybrid model's thinking on / off or
//! sizing it — OpenAI `reasoning_effort`, the `enable_thinking` field of the Qwen /
//! DashScope API, vLLM / llama.cpp `chat_template_kwargs`, Anthropic `thinking`, Ollama
//! `think` — becomes chat-template variables ([`template_kwargs`]), which is how the
//! models' own templates take it (Qwen3's `enable_thinking`, DeepSeek-V3.1's `thinking`,
//! gpt-oss's `reasoning_effort`).
//!
//! RESPONSE side: the thinking span is returned apart from the answer
//! ([`rustllama_tokenizer::reasoning::ReasoningSplitter`]) unless `[server].reasoning_format`
//! or the request's `reasoning_format` is `"none"`.

use std::sync::atomic::{AtomicBool, Ordering};

use rustllama_engine::ChatMessage;
use rustllama_tokenizer::reasoning::{prompt_opened_reasoning, ReasoningSplitter, ReasoningTags};
use rustllama_tokenizer::{TemplateKwargs, Tokenizer};
use serde_json::Value;

/// Server-wide default mirroring `[server].reasoning_format` (`true` = split). Defaults to
/// the config default so embedded servers and tests that never call the setter match it.
static SPLIT: AtomicBool = AtomicBool::new(true);

/// Mirror `[server].reasoning_format` into the process-global default. Called once at
/// server startup.
pub fn set_reasoning_format(format: &str) {
    SPLIT.store(
        !format.trim().eq_ignore_ascii_case("none"),
        Ordering::Relaxed,
    );
}

/// Whether a request's thinking span is returned apart from its answer: the request's
/// own `reasoning_format` (llama.cpp's field: `"none"` keeps it in the answer, any
/// other value splits) else the server default.
pub fn split_enabled(request_format: Option<&str>) -> bool {
    match request_format.map(str::trim) {
        Some(f) if f.eq_ignore_ascii_case("none") => false,
        Some(f) if !f.is_empty() => true,
        _ => SPLIT.load(Ordering::Relaxed),
    }
}

/// What a request asked of the model's thinking, whichever API field carried it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ThinkingRequest {
    /// On / off. `None` = the template's default (on for Qwen3).
    pub enabled: Option<bool>,
    /// A `reasoning_effort` level (`"low"` / `"medium"` / `"high"` …), for templates
    /// that read one.
    pub effort: Option<String>,
    /// A thinking budget in tokens (Anthropic `budget_tokens`): the engine forces the
    /// span closed past it ([`rustllama_engine::reasoning_budget`]).
    pub budget: Option<u32>,
}

impl ThinkingRequest {
    /// From the OpenAI fields: `enable_thinking` wins; `reasoning_effort: "none"`
    /// turns thinking off, any other effort leaves it to the template.
    pub fn from_openai(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> Self {
        let effort = reasoning_effort
            .map(|e| e.trim().to_ascii_lowercase())
            .filter(|e| !e.is_empty());
        let enabled = enable_thinking.or(match effort.as_deref() {
            Some("none") => Some(false),
            _ => None,
        });
        Self {
            enabled,
            effort,
            budget: None,
        }
    }

    /// From Anthropic's `thinking` object: `{"type": "enabled", "budget_tokens": N}` /
    /// `{"type": "disabled"}` (`"adaptive"` leaves it to the model). No object = the
    /// template's default.
    pub fn from_anthropic(thinking: Option<&Value>) -> Self {
        let kind = thinking
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase);
        let enabled = match kind.as_deref() {
            Some("enabled") => Some(true),
            Some("disabled") => Some(false),
            _ => None,
        };
        // `budget_tokens` caps the span only when thinking is enabled.
        let budget = thinking
            .and_then(|t| t.get("budget_tokens"))
            .and_then(Value::as_u64)
            .filter(|_| enabled == Some(true))
            .map(|b| b.min(u32::MAX as u64) as u32);
        Self {
            enabled,
            effort: None,
            budget,
        }
    }

    /// From Ollama's `think`: a bool, or a level (`"low"` / `"medium"` / `"high"`,
    /// which also means on).
    pub fn from_ollama(think: Option<&Value>) -> Self {
        match think {
            Some(Value::Bool(b)) => Self {
                enabled: Some(*b),
                ..Self::default()
            },
            Some(Value::String(s)) if !s.trim().is_empty() => {
                Self::from_openai(None, Some(s)).or_enabled()
            }
            _ => Self::default(),
        }
    }

    /// An effort other than `"none"` turns thinking ON (Ollama's `think: "high"`).
    fn or_enabled(mut self) -> Self {
        if self.enabled.is_none() {
            self.enabled = Some(true);
        }
        self
    }
}

/// The chat-template variables for a request: the caller's own `chat_template_kwargs`
/// win, then `enable_thinking` (Qwen3 / Qwen3.5 / SmolLM3 / GLM …) and `thinking`
/// (DeepSeek-V3.1) from the on / off switch, and `reasoning_effort` (gpt-oss). `None`
/// when there is nothing to set — the prompt renders exactly as without this.
pub fn template_kwargs(
    explicit: Option<TemplateKwargs>,
    thinking: &ThinkingRequest,
) -> Option<TemplateKwargs> {
    let mut kw = explicit.unwrap_or_default();
    if let Some(on) = thinking.enabled {
        kw.entry("enable_thinking").or_insert(Value::Bool(on));
        kw.entry("thinking").or_insert(Value::Bool(on));
    }
    // "none" is OpenAI's off switch, carried by `enable_thinking` above; no template
    // takes it as an effort (Qwen4's raises on it: xhigh / high / low / off only).
    if let Some(e) = thinking.effort.as_ref().filter(|e| e.as_str() != "none") {
        kw.entry("reasoning_effort")
            .or_insert_with(|| Value::String(e.clone()));
    }
    (!kw.is_empty()).then_some(kw)
}

/// The span the rendered prompt of `msgs` leaves open, rendered exactly as the engine's
/// `chat` renders it (the same template variables) — for the paths that hand the engine
/// messages rather than a prompt. `None` when it renders none open or cannot render.
pub fn opened_by_messages(
    tokenizer: &Tokenizer,
    msgs: &[ChatMessage],
    kwargs: Option<&TemplateKwargs>,
) -> Option<ReasoningTags> {
    let tok_msgs: Vec<rustllama_tokenizer::ChatMessage<'_>> = msgs
        .iter()
        .map(|m| rustllama_tokenizer::ChatMessage {
            role: &m.role,
            content: &m.content,
        })
        .collect();
    let prompt = tokenizer
        .render_chat_with_kwargs(&tok_msgs, true, None, kwargs)
        .ok()?;
    prompt_opened_reasoning(&prompt)
}

/// A splitter for one completion, or `None` when this request keeps the span in the
/// answer.
pub fn splitter(split: bool, opened: Option<ReasoningTags>) -> Option<ReasoningSplitter> {
    split.then(|| match opened {
        Some(t) => ReasoningSplitter::opened(t),
        None => ReasoningSplitter::new(),
    })
}

/// [`splitter`] for a request the engine renders from `msgs` (renders them once more
/// to see whether the prompt leaves a span open; skipped when not splitting).
pub(crate) fn splitter_for_messages(
    serving: &crate::ServingModel,
    split: bool,
    msgs: &[ChatMessage],
    kwargs: Option<&TemplateKwargs>,
) -> Option<ReasoningSplitter> {
    if !split {
        return None;
    }
    let opened = serving
        .engine
        .tokenizer_arc()
        .and_then(|t| opened_by_messages(&t, msgs, kwargs));
    splitter(true, opened)
}

/// [`splitter`] for a prompt the server rendered itself.
pub fn splitter_for_prompt(split: bool, prompt: &str) -> Option<ReasoningSplitter> {
    splitter(split, prompt_opened_reasoning(prompt))
}

/// A whole completion through `sp` — `(thinking, answer)`; without a splitter the text
/// as generated.
pub fn split_whole(sp: Option<ReasoningSplitter>, text: &str) -> (Option<String>, String) {
    let Some(mut sp) = sp else {
        return (None, text.to_string());
    };
    let mut d = sp.push(text);
    let f = sp.finish();
    d.reasoning.push_str(&f.reasoning);
    d.content.push_str(&f.content);
    (sp.saw_reasoning().then_some(d.reasoning), d.content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_fields_map_to_template_kwargs() {
        let t = ThinkingRequest::from_openai(None, Some("none"));
        assert_eq!(t.enabled, Some(false));
        let kw = template_kwargs(None, &t).unwrap();
        assert_eq!(kw["enable_thinking"], json!(false));
        assert_eq!(kw["thinking"], json!(false));
        assert!(kw.get("reasoning_effort").is_none());
        // enable_thinking beats the effort; explicit kwargs beat both.
        let t = ThinkingRequest::from_openai(Some(true), Some("none"));
        let mut explicit = TemplateKwargs::new();
        explicit.insert("enable_thinking".into(), json!(false));
        let kw = template_kwargs(Some(explicit), &t).unwrap();
        assert_eq!(kw["enable_thinking"], json!(false));
        assert_eq!(kw["thinking"], json!(true));
        // Nothing asked: nothing set.
        assert_eq!(template_kwargs(None, &ThinkingRequest::default()), None);
        assert_eq!(
            template_kwargs(None, &ThinkingRequest::from_openai(None, Some("high"))).unwrap()
                ["reasoning_effort"],
            json!("high")
        );
    }

    #[test]
    fn anthropic_and_ollama_switches() {
        let on = json!({"type": "enabled", "budget_tokens": 2048});
        let t = ThinkingRequest::from_anthropic(Some(&on));
        assert_eq!((t.enabled, t.budget), (Some(true), Some(2048)));
        let off = json!({"type": "disabled", "budget_tokens": 2048});
        let t = ThinkingRequest::from_anthropic(Some(&off));
        assert_eq!((t.enabled, t.budget), (Some(false), None));
        assert_eq!(ThinkingRequest::from_anthropic(None).enabled, None);
        assert_eq!(
            ThinkingRequest::from_ollama(Some(&json!(false))).enabled,
            Some(false)
        );
        let high = ThinkingRequest::from_ollama(Some(&json!("high")));
        assert_eq!(high.enabled, Some(true));
        assert_eq!(high.effort.as_deref(), Some("high"));
        assert_eq!(
            ThinkingRequest::from_ollama(None),
            ThinkingRequest::default()
        );
    }

    #[test]
    fn split_follows_request_then_server() {
        assert!(!split_enabled(Some("none")));
        assert!(split_enabled(Some("deepseek")));
        assert!(split_enabled(Some("auto")));
        assert!(split_enabled(None));
    }
}
