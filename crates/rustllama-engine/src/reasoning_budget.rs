//! Thinking budget: a cap on a reasoning model's thinking span, in tokens.
//!
//! Anthropic's `thinking.budget_tokens` (and the Qwen / DashScope API's
//! `thinking_budget`) bound how long a model thinks before it answers. Once the span
//! has run `budget` tokens, the next tokens are FORCED to close it — `"\n"`, the close
//! tag, `"\n\n"` — and the model answers from there, as Qwen3's own template primes a
//! turn without thinking (`<think>\n\n</think>\n\n`). A budget of 0 closes the span as
//! soon as it opens: thinking off for a model whose template has no switch.
//!
//! A span counts as it does for the server's splitter
//! ([`rustllama_tokenizer::reasoning::ReasoningSplitter`]): opened by the prompt (decoded
//! from its last tokens) or at the very start of the output. A completion that does not
//! think is never touched.
//!
//! Every decode loop calls [`ReasoningBudget::step`] between its sample and its grammar
//! advance; a forced token REPLACES the sampled one (the sampler still ran, so its
//! repetition history is the emitted text). The speculative paths would verify their
//! drafts against the unforced distribution, so a budgeted request keeps the classic
//! sampler, as a grammar request does.

use std::collections::VecDeque;
use std::sync::Arc;

use rustllama_tokenizer::reasoning::ReasoningSplitter;
use rustllama_tokenizer::Tokenizer;

use crate::SamplingParams;

/// Prompt tokens decoded to see whether the prompt leaves a span open (the open tag is
/// one or a few tokens, then whitespace).
const PROMPT_TAIL_TOKENS: usize = 16;

/// One generation's budget state.
pub struct ReasoningBudget {
    tokenizer: Arc<Tokenizer>,
    /// Tracks the span over the emitted text, token by token.
    splitter: ReasoningSplitter,
    budget: u32,
    /// Tokens emitted inside the span so far.
    used: u32,
    /// The close sequence's tokens still to emit.
    forcing: VecDeque<u32>,
    /// The close was forced (once a generation).
    forced: bool,
}

impl ReasoningBudget {
    /// The budget for a generation of `sampling` from `prompt`, or `None` when it sets
    /// none (or the engine has no tokenizer to find the span with).
    pub fn build<T: Copy + Into<i64>>(
        tokenizer: Option<&Arc<Tokenizer>>,
        sampling: &SamplingParams,
        prompt: &[T],
    ) -> Option<Self> {
        let budget = sampling.reasoning_budget?;
        let tokenizer = Arc::clone(tokenizer?);
        let tail: Vec<u32> = prompt[prompt.len().saturating_sub(PROMPT_TAIL_TOKENS)..]
            .iter()
            .map(|&t| t.into() as u32)
            .collect();
        let text = tokenizer.decode(&tail, false).unwrap_or_default();
        Some(Self {
            splitter: ReasoningSplitter::for_prompt(&text),
            tokenizer,
            budget,
            used: 0,
            forcing: VecDeque::new(),
            forced: false,
        })
    }

    /// The token to emit, given the one the sampler chose: `sampled`, or the next token
    /// of a forced close.
    pub fn step(&mut self, sampled: u32) -> u32 {
        if self.forcing.is_empty()
            && !self.forced
            && self.used >= self.budget
            && self.splitter.in_reasoning()
        {
            self.forced = true;
            if let Some(tags) = self.splitter.open_span() {
                self.forcing = self.close_tokens(tags.close).into();
            }
        }
        let tok = self.forcing.pop_front().unwrap_or(sampled);
        if self.splitter.in_reasoning() {
            self.used = self.used.saturating_add(1);
        }
        if let Ok(piece) = self.tokenizer.decode_single(tok, false) {
            self.splitter.push(&piece);
        }
        tok
    }

    /// `"\n" + close + "\n\n"` as tokens — the close tag as its own vocabulary token
    /// where it is one (Qwen3's `</think>`, Magistral's `[/THINK]`), so the model sees
    /// the token it was trained to emit rather than its spelling.
    fn close_tokens(&self, close: &str) -> Vec<u32> {
        let enc = |s: &str| self.tokenizer.encode(s, false).unwrap_or_default();
        let mut ids = enc("\n");
        match self.tokenizer.token_to_id(close) {
            Some(id) => ids.push(id),
            None => ids.extend(enc(close)),
        }
        ids.extend(enc("\n\n"));
        ids
    }

    /// Whether the close was forced (the model reached its budget).
    pub fn forced(&self) -> bool {
        self.forced
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A byte-level BPE: `a` 0, `\n` 1, `\n\n` 2, `<think>` 3, `</think>` 4 (added,
    /// non-special — Qwen3's), `b` 5.
    fn tokenizer() -> Arc<Tokenizer> {
        let tj = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id": 3, "content": "<think>", "special": false, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 4, "content": "</think>", "special": false, "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false},
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                              "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": {"a": 0, "\u{10a}": 1, "\u{10a}\u{10a}": 2,
                                "<think>": 3, "</think>": 4, "b": 5},
                      "merges": ["\u{10a} \u{10a}"]}
        });
        let path =
            std::env::temp_dir().join(format!("rustllama-budget-tok-{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(&tj).unwrap()).unwrap();
        let tok = Tokenizer::from_file(&path).expect("tiny BPE loads");
        let _ = std::fs::remove_file(&path);
        Arc::new(tok)
    }

    fn run(tok: &Arc<Tokenizer>, budget: u32, prompt: &[u32], sampled: &[u32]) -> Vec<u32> {
        let s = SamplingParams {
            reasoning_budget: Some(budget),
            ..Default::default()
        };
        let mut b = ReasoningBudget::build(Some(tok), &s, prompt).expect("budget set");
        sampled.iter().map(|&t| b.step(t)).collect()
    }

    #[test]
    fn forces_the_close_once_the_span_has_used_its_budget() {
        let tok = tokenizer();
        assert_eq!(tok.encode("\n</think>\n\n", false).unwrap(), vec![1, 4, 2]);
        // Prompt-opened span (DeepSeek-R1 style): two tokens of thinking, then the
        // close is forced over whatever was sampled; the answer is the model's again.
        assert_eq!(run(&tok, 2, &[0, 3], &[0; 6]), vec![0, 0, 1, 4, 2, 0]);
        // A span the output opens: its open tag does not count.
        assert_eq!(
            run(&tok, 1, &[0], &[3, 0, 0, 0, 0, 5]),
            vec![3, 0, 1, 4, 2, 5]
        );
        // Budget 0: closed as soon as it opens.
        assert_eq!(run(&tok, 0, &[3], &[0, 0, 0, 0]), vec![1, 4, 2, 0]);
        // A span the model closes itself within budget is left alone.
        assert_eq!(
            run(&tok, 4, &[3], &[0, 4, 5, 5, 5, 5]),
            vec![0, 4, 5, 5, 5, 5]
        );
        // No span (an answer that starts with text): never touched.
        assert_eq!(run(&tok, 0, &[0], &[0, 3, 0, 0]), vec![0, 3, 0, 0]);
        // No budget requested: no state at all.
        assert!(ReasoningBudget::build(Some(&tok), &SamplingParams::default(), &[3u32]).is_none());
    }
}
