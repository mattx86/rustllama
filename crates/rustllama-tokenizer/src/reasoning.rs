//! Reasoning ("thinking") spans in a chat model's output.
//!
//! A reasoning model writes a scratchpad before its answer, between a pair of marker
//! tags — `<think>` … `</think>` (Qwen3, QwQ, DeepSeek-R1 / V3.1, GLM-4.5, SmolLM3, …),
//! `[THINK]` … `[/THINK]` (Magistral). The OpenAI-compatible servers hand it back apart
//! from the answer (DeepSeek's `reasoning_content`, Anthropic `thinking` blocks, Ollama's
//! `message.thinking`), and a client re-sends only the answer on its next turn.
//! [`ReasoningSplitter`] makes that split on a token stream.
//!
//! A span counts only at the very START of the output (after whitespace), or when the
//! rendered prompt already opened it ([`prompt_opened_reasoning`]: DeepSeek-R1's and
//! Qwen3-Thinking-2507's templates end the generation prompt with `<think>\n`, so the
//! output carries only the close tag). A tag later in the answer is the answer's text.

/// One reasoning span's markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningTags {
    pub open: &'static str,
    pub close: &'static str,
}

/// The marker pairs recognized. No open tag is a prefix of another's.
pub const REASONING_TAGS: &[ReasoningTags] = &[
    // Qwen3 / QwQ / DeepSeek-R1 + V3.1 / GLM-4.5 / MiniMax-M2 / SmolLM3 / ...
    ReasoningTags {
        open: "<think>",
        close: "</think>",
    },
    // Magistral (Mistral's reasoning models).
    ReasoningTags {
        open: "[THINK]",
        close: "[/THINK]",
    },
    // Seed-OSS.
    ReasoningTags {
        open: "<seed:think>",
        close: "</seed:think>",
    },
    // Command A Reasoning.
    ReasoningTags {
        open: "<|START_THINKING|>",
        close: "<|END_THINKING|>",
    },
];

/// The pair a chat template writes or expects, if any: the first whose open or close
/// tag appears in the template text.
pub fn template_reasoning_tags(template: &str) -> Option<ReasoningTags> {
    REASONING_TAGS
        .iter()
        .copied()
        .find(|t| template.contains(t.open) || template.contains(t.close))
}

/// The pair whose span the rendered prompt leaves OPEN — the prompt ends with its open
/// tag (trailing whitespace aside), so the completion starts inside the span. A prompt
/// that also closed it (Qwen3's `enable_thinking=false` primer ends `<think>\n\n</think>\n\n`)
/// ends with the close tag instead and is not open.
pub fn prompt_opened_reasoning(prompt: &str) -> Option<ReasoningTags> {
    let tail = prompt.trim_end();
    REASONING_TAGS
        .iter()
        .copied()
        .find(|t| tail.ends_with(t.open))
}

/// What one [`ReasoningSplitter::push`] / [`ReasoningSplitter::finish`] released.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReasoningDelta {
    pub reasoning: String,
    pub content: String,
}

impl ReasoningDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Only whitespace, or a prefix of an open tag, so far.
    Start,
    Reasoning(ReasoningTags),
    Content,
}

/// Splits a streamed completion into its reasoning span and its answer.
///
/// Text is released as soon as it is known to belong to one side: at the start only
/// what could still become an open tag is held, inside the span a partial close tag and
/// the whitespace before it. The span's leading / trailing whitespace and the blank
/// lines between the close tag and the answer are dropped (the tags themselves never
/// appear in either side); a completion without a span is passed through byte for byte.
#[derive(Debug, Clone)]
pub struct ReasoningSplitter {
    phase: Phase,
    /// Text not yet assigned to a side.
    held: String,
    /// The span has released no text yet.
    span_fresh: bool,
    /// The answer after a span has released no text yet.
    after_span: bool,
    saw_span: bool,
}

impl Default for ReasoningSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ReasoningSplitter {
    /// A completion that may OPEN a span with any [`REASONING_TAGS`] pair.
    pub fn new() -> Self {
        Self {
            phase: Phase::Start,
            held: String::new(),
            span_fresh: false,
            after_span: false,
            saw_span: false,
        }
    }

    /// A completion that starts INSIDE a span the prompt opened.
    pub fn opened(tags: ReasoningTags) -> Self {
        Self {
            phase: Phase::Reasoning(tags),
            span_fresh: true,
            saw_span: true,
            ..Self::new()
        }
    }

    /// [`Self::opened`] when `prompt` leaves a span open, else [`Self::new`].
    pub fn for_prompt(prompt: &str) -> Self {
        match prompt_opened_reasoning(prompt) {
            Some(t) => Self::opened(t),
            None => Self::new(),
        }
    }

    /// The completion had (or is in) a reasoning span.
    pub fn saw_reasoning(&self) -> bool {
        self.saw_span
    }

    /// The completion is inside its reasoning span now.
    pub fn in_reasoning(&self) -> bool {
        matches!(self.phase, Phase::Reasoning(_))
    }

    /// The span's close tag while inside it.
    pub fn open_span(&self) -> Option<ReasoningTags> {
        match self.phase {
            Phase::Reasoning(t) => Some(t),
            _ => None,
        }
    }

    /// Feed the next piece of the completion.
    pub fn push(&mut self, text: &str) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        self.held.push_str(text);
        self.advance(&mut out, false);
        out
    }

    /// The completion ended: release whatever is held (an unterminated span — a
    /// `max_tokens` cut — is reasoning).
    pub fn finish(&mut self) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        self.advance(&mut out, true);
        out
    }

    fn emit_reasoning(&mut self, out: &mut ReasoningDelta, s: &str) {
        if !s.is_empty() {
            out.reasoning.push_str(s);
            self.span_fresh = false;
        }
    }

    fn advance(&mut self, out: &mut ReasoningDelta, end: bool) {
        loop {
            match self.phase {
                Phase::Start => {
                    let t = self.held.trim_start();
                    if let Some(tags) = REASONING_TAGS
                        .iter()
                        .copied()
                        .find(|g| t.starts_with(g.open))
                    {
                        self.held = t[tags.open.len()..].to_string();
                        self.phase = Phase::Reasoning(tags);
                        self.span_fresh = true;
                        self.saw_span = true;
                        continue;
                    }
                    if !end
                        && (t.is_empty() || REASONING_TAGS.iter().any(|g| g.open.starts_with(t)))
                    {
                        return;
                    }
                    self.phase = Phase::Content;
                    out.content.push_str(&std::mem::take(&mut self.held));
                    return;
                }
                Phase::Reasoning(tags) => {
                    if self.span_fresh {
                        // Leading whitespace is not reasoning text, nor the open tag
                        // written again after a prompt that already opened the span.
                        let t = self.held.trim_start();
                        if let Some(rest) = t.strip_prefix(tags.open) {
                            self.held = rest.to_string();
                            continue;
                        }
                        if !end && !t.is_empty() && tags.open.starts_with(t) {
                            self.held = t.to_string();
                            return;
                        }
                        self.held = t.to_string();
                    }
                    if let Some(i) = self.held.find(tags.close) {
                        let rest = self.held[i + tags.close.len()..].to_string();
                        let body = self.held[..i].trim_end().to_string();
                        self.emit_reasoning(out, &body);
                        self.held = rest;
                        self.phase = Phase::Content;
                        self.after_span = true;
                        continue;
                    }
                    if end {
                        let body = std::mem::take(&mut self.held);
                        self.emit_reasoning(out, body.trim_end());
                        return;
                    }
                    // Hold a partial close tag at the end, and the whitespace before it.
                    let k = partial_suffix(&self.held, tags.close);
                    let cut = self.held[..self.held.len() - k].trim_end().len();
                    let body: String = self.held.drain(..cut).collect();
                    self.emit_reasoning(out, &body);
                    return;
                }
                Phase::Content => {
                    if self.after_span {
                        let t = self.held.trim_start();
                        if t.is_empty() {
                            self.held.clear();
                            return;
                        }
                        self.held = t.to_string();
                        self.after_span = false;
                    }
                    out.content.push_str(&std::mem::take(&mut self.held));
                    return;
                }
            }
        }
    }
}

/// The longest proper prefix of `tag` that `s` ends with, in bytes (`tag` is ASCII).
fn partial_suffix(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&k| s.ends_with(&tag[..k]))
        .unwrap_or(0)
}

/// Split a whole completion: `(reasoning, answer)`, the reasoning `None` when the
/// completion had no span. `opened` is the span the prompt left open, if any
/// ([`prompt_opened_reasoning`]).
pub fn split_reasoning(text: &str, opened: Option<ReasoningTags>) -> (Option<String>, String) {
    let mut s = match opened {
        Some(t) => ReasoningSplitter::opened(t),
        None => ReasoningSplitter::new(),
    };
    let mut d = s.push(text);
    let f = s.finish();
    d.reasoning.push_str(&f.reasoning);
    d.content.push_str(&f.content);
    (s.saw_reasoning().then_some(d.reasoning), d.content)
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINK: ReasoningTags = REASONING_TAGS[0];

    /// Feed `text` in pieces of `n` chars and collect both sides.
    fn stream(mut s: ReasoningSplitter, text: &str, n: usize) -> (String, String, bool) {
        let chars: Vec<char> = text.chars().collect();
        let (mut r, mut c) = (String::new(), String::new());
        for piece in chars.chunks(n) {
            let d = s.push(&piece.iter().collect::<String>());
            r.push_str(&d.reasoning);
            c.push_str(&d.content);
        }
        let d = s.finish();
        r.push_str(&d.reasoning);
        c.push_str(&d.content);
        (r, c, s.saw_reasoning())
    }

    /// Every piece size gives the same split as the whole text at once.
    fn check(opened: Option<ReasoningTags>, text: &str, reasoning: Option<&str>, content: &str) {
        let (r, c) = split_reasoning(text, opened);
        assert_eq!(r.as_deref(), reasoning, "reasoning of {text:?}");
        assert_eq!(c, content, "content of {text:?}");
        for n in 1..=7 {
            let s = match opened {
                Some(t) => ReasoningSplitter::opened(t),
                None => ReasoningSplitter::new(),
            };
            let (r, c, saw) = stream(s, text, n);
            assert_eq!(
                r,
                reasoning.unwrap_or(""),
                "streamed reasoning of {text:?} by {n}"
            );
            assert_eq!(c, content, "streamed content of {text:?} by {n}");
            assert_eq!(saw, reasoning.is_some());
        }
    }

    #[test]
    fn splits_a_leading_span() {
        check(
            None,
            "<think>\nThe user asks X.\nSo Y.\n</think>\n\nThe answer is Y.",
            Some("The user asks X.\nSo Y."),
            "The answer is Y.",
        );
        check(None, "  \n<think>a < b</think>c", Some("a < b"), "c");
        check(None, "[THINK]plan[/THINK]Done.", Some("plan"), "Done.");
        check(None, "<seed:think>x</seed:think>\ny", Some("x"), "y");
        // An empty span (Qwen3 deciding not to think) leaves only the answer.
        check(None, "<think>\n\n</think>\n\nHi!", Some(""), "Hi!");
    }

    #[test]
    fn passes_text_without_a_leading_span_through() {
        check(
            None,
            "Hello <think>not a span</think> there",
            None,
            "Hello <think>not a span</think> there",
        );
        check(None, "  \n Hi", None, "  \n Hi");
        check(
            None,
            "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
            None,
            "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
        );
        check(None, "<", None, "<");
        check(None, "", None, "");
        check(None, "Ünïcødé → ✓", None, "Ünïcødé → ✓");
    }

    #[test]
    fn prompt_opened_span() {
        check(
            Some(THINK),
            "Let me see.\n</think>\n\n42",
            Some("Let me see."),
            "42",
        );
        // The model writes the open tag again.
        check(Some(THINK), "\n<think>\nhmm</think>ok", Some("hmm"), "ok");
        // A '<' that opens the close tag, not the open tag again.
        check(Some(THINK), "</think>answer", Some(""), "answer");
    }

    #[test]
    fn unterminated_span_is_reasoning() {
        check(
            None,
            "<think>\nstill thinking when max_tokens hit \n",
            Some("still thinking when max_tokens hit"),
            "",
        );
        check(Some(THINK), "partial </thi", Some("partial </thi"), "");
    }

    #[test]
    fn a_later_tag_stays_in_the_answer() {
        check(
            None,
            "<think>r</think>a <think>b</think>",
            Some("r"),
            "a <think>b</think>",
        );
    }

    #[test]
    fn prompt_and_template_detection() {
        let open = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
        assert_eq!(prompt_opened_reasoning(open), Some(THINK));
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(prompt_opened_reasoning(closed), None);
        assert_eq!(prompt_opened_reasoning("<|im_start|>assistant\n"), None);
        assert_eq!(
            template_reasoning_tags(
                "{%- if enable_thinking is false %}<think>\n\n</think>{% endif %}"
            ),
            Some(THINK)
        );
        assert_eq!(template_reasoning_tags("[INST]{{ m }}[/INST]"), None);
    }
}
