//! Tokenizer + chat-template support backed by HuggingFace `tokenizers`.
//!
//! Two construction paths:
//!   - [`Tokenizer::from_file`] — load a HF `tokenizer.json` from disk.
//!   - [`Tokenizer::from_gguf`] — build directly from GGUF metadata.
//!
//! Supported `tokenizer.ggml.model` values:
//!   - `gpt2` — byte-level BPE (Qwen2 / Qwen2.5 / Llama-3 / DeepSeek)
//!   - `llama` — SentencePiece, encoded as a BPE over merges recovered from the
//!     piece scores (Llama-1/2, Mistral, TinyLlama, Phi-3, Gemma 1/2/3/3n)
//!   - `gemma4` — SentencePiece-style BPE with merges and byte fallback (Gemma 4)
//!   - `bert` — WordPiece with BertNormalizer + BertPreTokenizer +
//!     TemplateProcessing for `[CLS] … [SEP]` wrapping. Used by BGE / E5 /
//!     sentence-transformers BERT embedding models — feeds `/v1/embeddings`
//!     text input. The wrapping is applied automatically when
//!     `add_special_tokens=true` is passed to [`Tokenizer::encode`].

use std::collections::HashMap;
use std::path::Path;

use rustllama_gguf::{Gguf, MetadataValue};
use serde_json::{json, Value};
use tokenizers::Tokenizer as HfTokenizer;

pub mod reasoning;

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer: {0}")]
    Load(String),
    #[error("failed to encode: {0}")]
    Encode(String),
    #[error("failed to decode: {0}")]
    Decode(String),
    #[error("required GGUF metadata key missing: {0}")]
    MissingMeta(&'static str),
    #[error("GGUF metadata key {0} has unexpected type")]
    BadMetaType(&'static str),
    #[error("unsupported GGUF tokenizer model: {0:?} (supported: `gpt2`, `llama`, `bert`)")]
    UnsupportedModel(String),
    #[error("chat template render: {0}")]
    Template(String),
    #[error(
        "no chat template embedded in GGUF; specify one in config or use a model that carries one"
    )]
    NoChatTemplate,
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Chat message used by [`Tokenizer::render_chat`]. Matches the shape that
/// most embedded GGUF chat templates expect.
#[derive(Debug, Clone)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Fill-In-Middle special token IDs for a model that supports FIM completions.
#[derive(Debug, Clone, Copy)]
pub struct FimTokens {
    pub prefix: u32,
    pub suffix: u32,
    pub middle: u32,
}

pub struct Tokenizer {
    inner: HfTokenizer,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    chat_template: Option<String>,
    /// True only for byte-level BPE (`gpt2` family). Gates
    /// [`Self::encode_streaming`]'s split-at-`<|` fast path: splitting a
    /// rendered prompt at special-token boundaries and encoding the
    /// segments independently reproduces a single `encode` ONLY for
    /// byte-level BPE (special tokens are atomic and no per-segment
    /// pre-tokenizer prefix is injected). Metaspace/SPM and
    /// WordPiece/BERT diverge, so they route through a whole-string
    /// encode instead.
    byte_level_streaming: bool,
    /// End-of-turn / end-of-message ids the GGUF names apart from EOS
    /// (`tokenizer.ggml.eot_token_id`, `eom_token_id`): part of [`Self::eog_token_ids`].
    extra_eog: Vec<u32>,
}

impl Tokenizer {
    /// Load a `tokenizer.json` file from disk. Special-token IDs and chat
    /// template are not populated by this path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let inner =
            HfTokenizer::from_file(path).map_err(|e| TokenizerError::Load(e.to_string()))?;
        Ok(Self {
            inner,
            bos_token_id: None,
            eos_token_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            // Loaded from a raw tokenizer.json: the pre-tokenizer family
            // is unknown here, so take the safe route (whole-string
            // streaming encode).
            byte_level_streaming: false,
            extra_eog: Vec::new(),
        })
    }

    /// Build a tokenizer from a GGUF file's metadata. The strategy:
    ///   1. read `tokenizer.ggml.model` to choose the model family
    ///   2. assemble a `tokenizer.json`-shaped JSON document
    ///   3. let `tokenizers::Tokenizer::from_bytes` parse it
    ///
    /// This avoids depending on internals of the `tokenizers` crate and
    /// gives us robust GPT2 byte-level behavior for free.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        // A model that carries its Hugging Face `tokenizer.json` (a safetensors / MLX
        // directory opened as a GGUF; the GGUF spec's `tokenizer.huggingface.json`):
        // that tokenizer as written, not one re-assembled from the vocabulary.
        if let Some(json) = read_string_opt(gguf, "tokenizer.huggingface.json") {
            return Self::from_hf_json(gguf, &json);
        }
        let model = read_string(gguf, "tokenizer.ggml.model")?;
        let tokens = read_string_array(gguf, "tokenizer.ggml.tokens")?;

        let bos = read_u32_opt(gguf, "tokenizer.ggml.bos_token_id");
        let eos = read_u32_opt(gguf, "tokenizer.ggml.eos_token_id");
        let pad = read_u32_opt(gguf, "tokenizer.ggml.padding_token_id");
        let unk = read_u32_opt(gguf, "tokenizer.ggml.unknown_token_id");
        let add_bos = read_bool_opt(gguf, "tokenizer.ggml.add_bos_token").unwrap_or_else(|| {
            default_add_bos(
                &model,
                read_string_opt(gguf, "tokenizer.ggml.pre").as_deref(),
            )
        });
        let add_eos = read_bool_opt(gguf, "tokenizer.ggml.add_eos_token").unwrap_or(false);
        let token_types = read_i32_array_opt(gguf, "tokenizer.ggml.token_type");
        // M3: pre-tokenizer family (byte-level BPE) and SentencePiece
        // dummy-prefix toggle. Both absent on most GGUFs → default paths.
        let pre = read_string_opt(gguf, "tokenizer.ggml.pre");
        let add_space_prefix =
            read_bool_opt(gguf, "tokenizer.ggml.add_space_prefix").unwrap_or(true);
        // GGUF spec was ambiguous about the key for chat templates. Both
        // forms are in the wild — Qwen/DeepSeek use `tokenizer.chat_template`
        // (no ggml infix), older Llama-family conversions use
        // `tokenizer.ggml.chat_template`. Accept either.
        let chat_template = read_string_opt(gguf, "tokenizer.chat_template")
            .or_else(|| read_string_opt(gguf, "tokenizer.ggml.chat_template"));

        let inner = match model.as_str() {
            "gpt2" => build_bpe_byte_level(
                &tokens,
                gguf,
                &token_types,
                bos,
                eos,
                pad,
                unk,
                pre.as_deref(),
            )?,
            "gemma4" => build_bpe_metaspace(&tokens, gguf, &token_types, bos, eos, pad, unk)?,
            "llama" => build_spm(
                &tokens,
                gguf,
                &token_types,
                bos,
                eos,
                pad,
                unk,
                add_space_prefix,
            )?,
            "bert" => {
                // BERT carries CLS/SEP/MASK rather than BOS/EOS. The
                // GGUF spec stores them either under the dedicated keys
                // (`tokenizer.ggml.cls_token_id`, etc.) or — for some
                // older sentence-transformers conversions — reuses the
                // `bos_token_id` slot for CLS and `eos_token_id` for
                // SEP. We accept both. The spec's SEP key is spelled
                // `seperator_token_id` (bge-small-en-v1.5's GGUF has it and no CLS
                // key at all — `[CLS]` is then found by its string): read as
                // `sep_token_id` alone, such a model got no `[CLS] … [SEP]`.
                let cls = read_u32_opt(gguf, "tokenizer.ggml.cls_token_id").or(bos);
                let sep = read_u32_opt(gguf, "tokenizer.ggml.sep_token_id")
                    .or_else(|| read_u32_opt(gguf, "tokenizer.ggml.seperator_token_id"))
                    .or(eos);
                let mask = read_u32_opt(gguf, "tokenizer.ggml.mask_token_id");
                build_wordpiece_bert(&tokens, &token_types, cls, sep, pad, unk, mask)?
            }
            other => return Err(TokenizerError::UnsupportedModel(other.to_string())),
        };

        // Only byte-level BPE (`gpt2`) may use the split-at-`<|`
        // streaming encode; SPM/BERT would diverge from a single encode.
        let byte_level_streaming = model == "gpt2";
        let extra_eog: Vec<u32> = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
            .iter()
            .filter_map(|k| read_u32_opt(gguf, k))
            .filter(|&id| (id as usize) < tokens.len())
            .collect();

        Ok(Self {
            inner,
            bos_token_id: bos,
            eos_token_id: eos,
            add_bos,
            add_eos,
            chat_template,
            byte_level_streaming,
            extra_eog,
        })
    }

    /// A Hugging Face `tokenizer.json`, with the special ids, BOS / EOS flags and chat
    /// template from the GGUF's `tokenizer.*` keys. Its post-processor is dropped (BERT's
    /// WordPiece keeps its `[CLS] … [SEP]`): a Llama 3 `TemplateProcessing` adds BOS to
    /// every encode, a second one where the rendered chat prompt already starts with it —
    /// [`Self::encode`] adds BOS itself from `tokenizer.ggml.add_bos_token`, only where
    /// the text does not.
    fn from_hf_json(gguf: &Gguf, json: &str) -> Result<Self> {
        let mut v: Value =
            serde_json::from_str(json).map_err(|e| TokenizerError::Load(e.to_string()))?;
        let kind = v
            .get("model")
            .and_then(|m| m.get("type"))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        if kind != "WordPiece" {
            if let Some(o) = v.as_object_mut() {
                o.insert("post_processor".into(), Value::Null);
            }
        }
        // The split-at-`<|` streaming encode equals one encode for byte-level BPE that
        // injects no prefix space per segment.
        let pre = v
            .get("pre_tokenizer")
            .map(|p| p.to_string())
            .unwrap_or_default();
        let byte_level_streaming = kind == "BPE"
            && pre.contains("\"ByteLevel\"")
            && !pre.contains("\"add_prefix_space\":true");
        let bytes = serde_json::to_vec(&v).map_err(|e| TokenizerError::Load(e.to_string()))?;
        let inner =
            HfTokenizer::from_bytes(bytes).map_err(|e| TokenizerError::Load(e.to_string()))?;
        let vocab = inner.get_vocab_size(true);
        let extra_eog = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
            .iter()
            .filter_map(|k| read_u32_opt(gguf, k))
            .filter(|&id| (id as usize) < vocab)
            .collect();
        Ok(Self {
            inner,
            bos_token_id: read_u32_opt(gguf, "tokenizer.ggml.bos_token_id"),
            eos_token_id: read_u32_opt(gguf, "tokenizer.ggml.eos_token_id"),
            add_bos: read_bool_opt(gguf, "tokenizer.ggml.add_bos_token").unwrap_or(false),
            add_eos: read_bool_opt(gguf, "tokenizer.ggml.add_eos_token").unwrap_or(false),
            chat_template: read_string_opt(gguf, "tokenizer.chat_template")
                .or_else(|| read_string_opt(gguf, "tokenizer.ggml.chat_template")),
            byte_level_streaming,
            extra_eog,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos
    }

    pub fn add_eos_token(&self) -> bool {
        self.add_eos
    }

    /// EOS last where the GGUF sets `tokenizer.ggml.add_eos_token`. For a sequence that is
    /// complete as encoded — an embedding encoder's input (EmbeddingGemma sets it) — never a
    /// prompt a model goes on from, so [`Self::encode`] does not do it. A tokenizer with a
    /// post-processor (BERT's `[CLS] … [SEP]`) already ends its sequences.
    pub fn append_eos(&self, ids: &mut Vec<u32>) {
        if !self.add_eos || self.inner.get_post_processor().is_some() {
            return;
        }
        if let Some(e) = self.eos_token_id {
            if ids.last() != Some(&e) {
                ids.push(e);
            }
        }
    }

    /// String form of the BOS token (e.g. `"<s>"` for Llama family) for
    /// passing into chat-template renderers. `None` if no BOS is set or
    /// decode fails.
    pub fn bos_token_str(&self) -> Option<String> {
        let id = self.bos_token_id?;
        self.decode_single(id, false).ok()
    }

    pub fn eos_token_str(&self) -> Option<String> {
        let id = self.eos_token_id?;
        self.decode_single(id, false).ok()
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Look up Fill-In-Middle special-token IDs for the model. Tries the
    /// known templates in order; returns `None` if the tokenizer has no FIM
    /// support (e.g. base chat models, vanilla Llama).
    pub fn fim_tokens(&self) -> Option<FimTokens> {
        // Qwen2.5-Coder / Qwen3-Coder
        if let (Some(p), Some(s), Some(m)) = (
            self.token_to_id("<|fim_prefix|>"),
            self.token_to_id("<|fim_suffix|>"),
            self.token_to_id("<|fim_middle|>"),
        ) {
            return Some(FimTokens {
                prefix: p,
                suffix: s,
                middle: m,
            });
        }
        // DeepSeek-Coder
        if let (Some(p), Some(s), Some(m)) = (
            self.token_to_id("<｜fim▁begin｜>"),
            self.token_to_id("<｜fim▁hole｜>"),
            self.token_to_id("<｜fim▁end｜>"),
        ) {
            return Some(FimTokens {
                prefix: p,
                suffix: s,
                middle: m,
            });
        }
        // StarCoder / CodeLlama-Instruct
        if let (Some(p), Some(s), Some(m)) = (
            self.token_to_id("<fim_prefix>"),
            self.token_to_id("<fim_suffix>"),
            self.token_to_id("<fim_middle>"),
        ) {
            return Some(FimTokens {
                prefix: p,
                suffix: s,
                middle: m,
            });
        }
        None
    }

    /// Resolve the model's "end-of-generation" / end-of-turn token ids by
    /// looking up the well-known control-token strings the chat families use
    /// to close a turn. Returned in addition to `eos_token_id` so the decode
    /// loops can stop on ANY of them, not just the single configured EOS.
    ///
    /// Why this exists: many chat models carry more than one terminal token.
    /// Qwen3, for instance, closes an assistant turn with `<|im_end|>`
    /// (151645) but ALSO lists `<|endoftext|>` (151643) as a stop token; a
    /// GGUF's `tokenizer.ggml.eos_token_id` records only one of them, so a
    /// model that emits the other would otherwise run on past its turn. We
    /// resolve the token *strings* (not hardcoded ids) via the vocab, so this
    /// is model-agnostic: a string absent from the vocab simply resolves to
    /// `None` and is skipped. Only unambiguous end-of-turn / end-of-sequence
    /// control tokens are listed — never content-bearing tokens.
    ///
    /// NOTE: these are the tokenizer's *special* control tokens; a visible
    /// detok with `skip_special_tokens = true` already drops them from the
    /// rendered text, so stopping on them never leaks their literal form.
    pub fn eog_token_ids(&self) -> Vec<u32> {
        // Covers ChatML/Qwen (`<|im_end|>`, `<|endoftext|>`), Llama-3
        // (`<|eot_id|>`, `<|eom_id|>`), Gemma (`<end_of_turn>`), Phi-3
        // (`<|end|>`), and the SentencePiece families (`</s>`).
        const EOG_STRINGS: &[&str] = &[
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<end_of_turn>",
            // Gemma 4: the end of a turn, and the hand-off after a tool call (the
            // runtime appends the tool's response and the turn continues).
            "<turn|>",
            "<|tool_response>",
            "<|end|>",
            "</s>",
            // GLM 4.5 .. 5.x: a turn ends where the next role would begin — the
            // user's, or a tool's (`<|observation|>`, after a tool call).
            "<|user|>",
            "<|observation|>",
        ];
        let mut ids: Vec<u32> = self.extra_eog.clone();
        for s in EOG_STRINGS {
            if let Some(id) = self.token_to_id(s) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        let mut ids = enc.get_ids().to_vec();
        if add_special_tokens {
            self.prepend_bos(&mut ids);
        }
        Ok(ids)
    }

    /// The GGUF-built LLM tokenizers carry no post-processor (only BERT's
    /// `[CLS] … [SEP]` template has one), so the inner encode never adds BOS: honor
    /// `tokenizer.ggml.add_bos_token` here — BOS first, unless the ids already start
    /// with it (a chat template that renders `bos_token` into its text). Llama 3 sets
    /// it; without it a raw Llama-3.2 completion of "Write a haiku about GPUs." began
    /// with a newline where llama.cpp's began " Graphics".
    fn prepend_bos(&self, ids: &mut Vec<u32>) {
        if !self.add_bos || self.inner.get_post_processor().is_some() {
            return;
        }
        if let Some(b) = self.bos_token_id {
            if ids.first() != Some(&b) {
                ids.insert(0, b);
            }
        }
    }

    /// Encode a sequence pair (e.g. `query` + `document` for a BGE
    /// cross-encoder reranker). The `pair` post-processor template
    /// installed by [`build_wordpiece_bert`] wraps as
    /// `[CLS] a [SEP] b [SEP]` with proper token-type ids. Returns
    /// the concatenated id list — type ids are not surfaced
    /// because the BERT forward path inside `rustllama-models`
    /// receives them implicitly (positions in the input slice
    /// before/after the first SEP map to type 0/1).
    pub fn encode_pair(&self, a: &str, b: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode((a, b), add_special_tokens)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Streaming-friendly variant of [`encode`]. Splits the input at
    /// chat-template `<|...|>` special-token boundaries and yields each
    /// segment's tokens as a separate chunk through a sync channel.
    ///
    /// Segment 0 is encoded synchronously on the caller's thread so a
    /// downstream prefill loop can start consuming tokens immediately.
    /// Remaining segments are encoded in parallel via `encode_batch`
    /// (rayon under the hood) on a background thread; each batch result
    /// is sent in order as the parallel encode completes.
    ///
    /// Concatenating all received chunks reproduces exactly what a
    /// single [`encode`] call on the full input would have returned —
    /// the split point `<|` is always immediately followed by a special
    /// token, which BPE cannot fuse with surrounding text, so splitting
    /// there is byte-safe.
    pub fn encode_streaming(&self, text: &str, add_special_tokens: bool) -> Result<TokenStream> {
        let (tx, rx) = std::sync::mpsc::channel::<Result<Vec<u32>>>();

        // The split-at-`<|` fast path only reproduces a single `encode`
        // for byte-level BPE (gpt2), where special tokens are atomic and
        // no per-segment pre-tokenizer prefix is injected. For
        // Metaspace/SPM (`llama`) each segment would gain a spurious
        // leading `▁`; for WordPiece/BERT each would be wrapped in
        // `[CLS]…[SEP]` — so the concatenated ids would diverge. Encode
        // the whole string as one chunk in those cases: correctness over
        // the (small) prefill-overlap win.
        if !self.byte_level_streaming {
            let ids = self.encode(text, add_special_tokens)?;
            let _ = tx.send(Ok(ids));
            drop(tx);
            return Ok(TokenStream { rx });
        }

        let segments = split_at_special_tokens(text);
        if segments.is_empty() {
            // Empty prompt — close the channel immediately.
            drop(tx);
            return Ok(TokenStream { rx });
        }

        // First segment: encode synchronously on the caller's thread.
        let first_ids = self.encode(segments[0], add_special_tokens)?;
        let _ = tx.send(Ok(first_ids));

        if segments.len() == 1 {
            drop(tx);
            return Ok(TokenStream { rx });
        }

        // Remaining segments: parallel encode_batch on a worker thread.
        let rest: Vec<String> = segments[1..].iter().map(|s| (*s).to_string()).collect();
        // HfTokenizer is internally Arc-shared, so this clone is cheap
        // and safe to send to another thread.
        let inner = self.inner.clone();
        std::thread::spawn(move || {
            let refs: Vec<&str> = rest.iter().map(String::as_str).collect();
            match inner.encode_batch(refs, add_special_tokens) {
                Ok(encs) => {
                    for enc in encs {
                        let ids: Vec<u32> = enc.get_ids().to_vec();
                        if tx.send(Ok(ids)).is_err() {
                            return;
                        }
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(TokenizerError::Encode(e.to_string())));
                }
            }
        });

        Ok(TokenStream { rx })
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    /// Decode a *single* token to its surface form. Useful for streaming.
    pub fn decode_single(&self, id: u32, skip_special_tokens: bool) -> Result<String> {
        self.decode(&[id], skip_special_tokens)
    }

    /// Render the embedded chat template into a prompt string. Exposes
    /// `messages`, `add_generation_prompt`, and optionally `tools` to the
    /// template. Most modern coding-model templates branch on `tools` to
    /// inject function-calling system prompts (e.g. Qwen2.5-Coder).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage<'_>],
        add_generation_prompt: bool,
    ) -> Result<String> {
        self.render_chat_with_tools(messages, add_generation_prompt, None)
    }

    /// Render the chat template with an optional `tools` JSON array.
    /// Pass `None` for no tools (equivalent to [`render_chat`]).
    ///
    /// The configured BOS/EOS strings are forwarded to the template context
    /// (`bos_token`, `eos_token`) — many HF chat templates reference them.
    pub fn render_chat_with_tools(
        &self,
        messages: &[ChatMessage<'_>],
        add_generation_prompt: bool,
        tools: Option<&Value>,
    ) -> Result<String> {
        self.render_chat_with_kwargs(messages, add_generation_prompt, tools, None)
    }

    /// [`Self::render_chat_with_tools`] with extra template variables
    /// (`chat_template_kwargs`: `enable_thinking`, `reasoning_effort`, …) — see
    /// [`render_chat_template_full`].
    pub fn render_chat_with_kwargs(
        &self,
        messages: &[ChatMessage<'_>],
        add_generation_prompt: bool,
        tools: Option<&Value>,
        kwargs: Option<&TemplateKwargs>,
    ) -> Result<String> {
        let template = self
            .chat_template
            .as_deref()
            .ok_or(TokenizerError::NoChatTemplate)?;
        let bos = self.bos_token_str();
        let eos = self.eos_token_str();
        let msgs: Vec<Value> = messages
            .iter()
            .map(|m| json!({ "role": m.role, "content": m.content }))
            .collect();
        render_chat_template_full(
            template,
            &msgs,
            add_generation_prompt,
            tools,
            bos.as_deref(),
            eos.as_deref(),
            kwargs,
        )
    }

    /// Render the chat template from raw `serde_json::Value` messages.
    ///
    /// Unlike [`render_chat_with_tools`], each message is passed to the
    /// template exactly as supplied rather than being flattened to
    /// `{role, content}`. This preserves the extra fields multi-turn
    /// tool round-trips rely on — an assistant message's `tool_calls`
    /// and a `tool`-role message's `tool_call_id` / `name` — so the
    /// template can re-render prior tool turns. BOS/EOS are forwarded to
    /// the template context the same way as the other render paths.
    pub fn render_chat_messages_json(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
        tools: Option<&Value>,
    ) -> Result<String> {
        self.render_chat_messages_json_with_kwargs(messages, add_generation_prompt, tools, None)
    }

    /// [`Self::render_chat_messages_json`] with extra template variables — see
    /// [`render_chat_template_full`].
    pub fn render_chat_messages_json_with_kwargs(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
        tools: Option<&Value>,
        kwargs: Option<&TemplateKwargs>,
    ) -> Result<String> {
        let template = self
            .chat_template
            .as_deref()
            .ok_or(TokenizerError::NoChatTemplate)?;
        let bos = self.bos_token_str();
        let eos = self.eos_token_str();
        render_chat_template_full(
            template,
            messages,
            add_generation_prompt,
            tools,
            bos.as_deref(),
            eos.as_deref(),
            kwargs,
        )
    }

    /// The reasoning-span markers this model's chat template uses, if it writes or
    /// expects any (see [`reasoning::template_reasoning_tags`]).
    pub fn reasoning_tags(&self) -> Option<reasoning::ReasoningTags> {
        self.chat_template
            .as_deref()
            .and_then(reasoning::template_reasoning_tags)
    }
}

/// Extra chat-template variables for one render — the `chat_template_kwargs` of the
/// vLLM / llama.cpp OpenAI servers (`enable_thinking`, `reasoning_effort`, `thinking`,
/// …). Templates read them as globals beside `messages`.
pub type TemplateKwargs = serde_json::Map<String, Value>;

/// Whether a sequence starts with BOS when the GGUF has no
/// `tokenizer.ggml.add_bos_token` key: the tokenizer family's own convention. A
/// SentencePiece (`llama`) vocabulary — Llama 1/2, Mistral, Gemma — always opens with
/// it; of the byte-level BPE (`gpt2`) ones, the Llama-3 pre-tokenizers do (their HF
/// tokenizers add it in a post-processor the converters do not carry over as a key —
/// Llama-3.2 GGUFs have no `add_bos_token`); the rest (Qwen, GPT-2, ...) do not.
fn default_add_bos(model: &str, pre: Option<&str>) -> bool {
    match model {
        "llama" => true,
        "gpt2" => matches!(pre, Some("llama-bpe" | "llama3" | "llama-v3")),
        _ => false,
    }
}

/// Streaming receiver returned by [`Tokenizer::encode_streaming`].
/// Each `recv` yields the next ordered chunk of token ids. The channel
/// closes once all chunks have been pushed; iterate via [`Self::next`]
/// or fully drain via [`Self::collect_into_vec`].
pub struct TokenStream {
    pub(crate) rx: std::sync::mpsc::Receiver<Result<Vec<u32>>>,
}

impl TokenStream {
    /// Block until the next chunk arrives. `None` means the worker has
    /// finished and no more chunks will arrive.
    pub fn next(&self) -> Option<Result<Vec<u32>>> {
        self.rx.recv().ok()
    }

    /// Try to fetch the next chunk without blocking. Returns `Err(Empty)`
    /// if the worker hasn't produced a chunk yet, `Err(Disconnected)`
    /// once it's done. Useful when the consumer wants to interleave
    /// other work (e.g., prefill forward passes) between waits.
    pub fn try_next(&self) -> std::result::Result<Result<Vec<u32>>, std::sync::mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Drain the channel into a single `Vec<u32>`. The result equals
    /// the concatenation of every chunk.
    pub fn collect_into_vec(self) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        while let Ok(chunk) = self.rx.recv() {
            out.extend_from_slice(&chunk?);
        }
        Ok(out)
    }
}

/// Split a rendered prompt at chat-template special-token boundaries.
/// Each `<|` starts a new segment, except possibly a prefix before the
/// first such marker. Returns the segments in document order; their
/// concatenation equals the original text.
///
/// BPE never fuses across a special token (the tokenizer treats them
/// as atomic), so splitting here is byte-safe — encoding each segment
/// in isolation and concatenating the resulting token id streams gives
/// the same result as a single encode of the full string.
pub fn split_at_special_tokens(text: &str) -> Vec<&str> {
    let mut segments: Vec<&str> = Vec::new();
    let mut last = 0usize;
    for (idx, _) in text.match_indices("<|") {
        if idx == 0 {
            // No prefix before the first special token; let it lead the
            // first segment.
            continue;
        }
        if idx > last {
            segments.push(&text[last..idx]);
            last = idx;
        }
    }
    if last < text.len() {
        segments.push(&text[last..]);
    }
    segments
}

/// Standalone template renderer — exposed so callers with a custom template
/// (not loaded from GGUF) can use the same code path.
pub fn render_chat_template(
    template: &str,
    messages: &[ChatMessage<'_>],
    add_generation_prompt: bool,
) -> Result<String> {
    render_chat_template_with_specials(template, messages, add_generation_prompt, None, None, None)
}

pub fn render_chat_template_with_tools(
    template: &str,
    messages: &[ChatMessage<'_>],
    add_generation_prompt: bool,
    tools: Option<&Value>,
) -> Result<String> {
    render_chat_template_with_specials(template, messages, add_generation_prompt, tools, None, None)
}

/// Full-context renderer. `bos_token` / `eos_token` are exposed to the
/// template by name (HF templates frequently reference them). Pass `None`
/// for either if the tokenizer doesn't define one.
pub fn render_chat_template_with_specials(
    template: &str,
    messages: &[ChatMessage<'_>],
    add_generation_prompt: bool,
    tools: Option<&Value>,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
) -> Result<String> {
    let msgs: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect();
    render_chat_template_full(
        template,
        &msgs,
        add_generation_prompt,
        tools,
        bos_token,
        eos_token,
        None,
    )
}

/// Same as [`render_chat_template_with_specials`] but the message array
/// is passed as raw `serde_json::Value` objects rather than
/// `{role, content}` maps built from [`ChatMessage`]. This lets callers
/// forward richer message shapes straight to the template — an
/// assistant turn carrying `tool_calls`, or a `tool`-role message with
/// `tool_call_id` / `name` — which is what a multi-turn tool round-trip
/// needs so the template can re-render prior tool turns verbatim. The
/// caller is responsible for the object shapes (each element should at
/// minimum carry `role` + `content`).
pub fn render_chat_template_with_specials_json(
    template: &str,
    messages: &[Value],
    add_generation_prompt: bool,
    tools: Option<&Value>,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
) -> Result<String> {
    render_chat_template_full(
        template,
        messages,
        add_generation_prompt,
        tools,
        bos_token,
        eos_token,
        None,
    )
}

/// The one chat-template render every path above goes through. `kwargs` (the request's
/// `chat_template_kwargs`) become template globals beside `messages`; a kwarg named like
/// one of the render's own variables (`messages`, `tools`, `add_generation_prompt`,
/// `bos_token`, `eos_token`) does not replace it — minijinja's merged context looks the
/// explicit keys up first.
pub fn render_chat_template_full(
    template: &str,
    messages: &[Value],
    add_generation_prompt: bool,
    tools: Option<&Value>,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
    kwargs: Option<&TemplateKwargs>,
) -> Result<String> {
    let env = build_chat_env(template)?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| TokenizerError::Template(e.to_string()))?;

    let converted = if template_wants_arg_objects(template) {
        tool_args_as_objects(messages)
    } else {
        None
    };
    let messages = converted.as_deref().unwrap_or(messages);

    let tools_value: Value = tools.cloned().unwrap_or(Value::Null);
    let base = minijinja::context! {
        messages => messages,
        add_generation_prompt => add_generation_prompt,
        tools => tools_value,
        bos_token => bos_token.unwrap_or(""),
        eos_token => eos_token.unwrap_or(""),
    };
    let ctx = match kwargs.filter(|k| !k.is_empty()) {
        // `merge_maps`: the LAST source holding a key wins.
        Some(k) => minijinja::value::merge_maps([minijinja::Value::from_serialize(k), base]),
        None => base,
    };
    tmpl.render(ctx)
        .map_err(|e| TokenizerError::Template(e.to_string()))
}

/// OpenAI clients send a tool call's `arguments` as a JSON-encoded STRING. Templates
/// written for HF's dicts (Qwen 3.5 / 4 / Coder: `arguments is mapping`, `arguments |
/// items`; GLM: `.items()`) refuse a non-empty string ("Unexpected argument types"), so
/// every request after a model's first tool call failed (an agent's second turn). Where
/// the template reads arguments as a mapping, a string that parses as a JSON object is
/// passed as that object — as vLLM's and llama.cpp's servers do; a template that prints or
/// concatenates the string (DeepSeek V3's `+ arguments +`) keeps it.
fn template_wants_arg_objects(template: &str) -> bool {
    ["is mapping", "| items", "|items", ".items()"]
        .iter()
        .any(|p| template.contains(p))
}

/// `messages` with every tool call's string `arguments` (OpenAI `function.arguments`, or
/// a bare `arguments`) that parses as a JSON object replaced by it; `None` where nothing
/// changes.
fn tool_args_as_objects(messages: &[Value]) -> Option<Vec<Value>> {
    let mut out: Option<Vec<Value>> = None;
    for (i, m) in messages.iter().enumerate() {
        let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        for (j, tc) in tcs.iter().enumerate() {
            for path in [&["function", "arguments"][..], &["arguments"][..]] {
                let Some(Value::String(s)) = path.iter().try_fold(tc, |v, k| v.get(*k)) else {
                    continue;
                };
                let Ok(obj @ Value::Object(_)) = serde_json::from_str::<Value>(s) else {
                    continue;
                };
                let msgs = out.get_or_insert_with(|| messages.to_vec());
                let mut slot = &mut msgs[i]["tool_calls"][j];
                for k in path {
                    slot = &mut slot[*k];
                }
                *slot = obj;
            }
        }
    }
    out
}

/// Construct the minijinja [`Environment`](minijinja::Environment)
/// configured the way HF chat templates expect and register `template`
/// under the name `"chat"`. Shared by both the string-message
/// ([`render_chat_template_with_specials`]) and raw-JSON-message
/// ([`render_chat_template_with_specials_json`]) render paths so the
/// lenient-undefined / pycompat / `tojson` setup lives in one place.
fn build_chat_env(template: &str) -> Result<minijinja::Environment<'_>> {
    let mut env = minijinja::Environment::new();

    // minijinja defaults to strict-undefined; HF chat templates were
    // written against real Jinja2 / Python semantics where missing values
    // coerce to empty strings or `None`. Without this, templates that
    // append a possibly-undefined system message (`'...' + system_message`)
    // — as TinyLlama, Llama-1/2-Chat, and many small-model templates do —
    // fail with "tried to use + operator on unsupported types string and
    // undefined" the moment the caller omits a system message.
    env.set_undefined_behavior(minijinja::UndefinedBehavior::Lenient);

    // HF chat templates call Python string/dict/list methods that real
    // Jinja2 inherits from Python itself — `.startswith()`, `.strip()`,
    // `.split()`, dict `.get()`, `.items()`, … (the Qwen3.6 template
    // calls `startswith` at its line 81, which 500'd every chat
    // request as "unknown method"). minijinja-contrib's pycompat
    // callback implements that method surface.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

    // Most modern coding-model chat templates (Qwen / DeepSeek / Llama-3)
    // call `{{ tool | tojson }}` to format function-call schemas.
    // minijinja doesn't ship this filter by default; register it — as the HF
    // chat-template environment defines it (Python `json.dumps`, `ensure_ascii`
    // off), since that is the text every model's template was trained against.
    env.add_filter("tojson", py_tojson);

    // HF's template environment also defines `strftime_now(format)` (Python's
    // `datetime.now().strftime`): Granite 3.x writes today's date into its default
    // system message with it, unguarded (every render failed as "unknown function"), and
    // Llama 3.x uses it where `strftime_now is defined` (else a fixed 26 Jul 2024).
    env.add_function("strftime_now", |fmt: &str| {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        strftime_utc(secs, fmt)
    });

    // HF's environment defines `raise_exception(msg)`; templates call it on input they
    // refuse. Undefined, the call failed as "value of type undefined is not callable",
    // hiding the template's own message.
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );

    env.add_template_owned("chat", generation_as_if(template))
        .map_err(|e| TokenizerError::Template(e.to_string()))?;
    Ok(env)
}

/// `{% generation %}` … `{% endgeneration %}` is HF's marker for the assistant tokens a
/// training run masks (`return_assistant_tokens_mask`); it renders its body unchanged.
/// minijinja has no such statement, and Qwen4's template wraps every assistant turn in
/// it: every chat request failed "unknown statement generation". Each tag becomes
/// `{% if true %}` / `{% endif %}` with the same whitespace-control marks, so the body
/// and the trimming around it render as Jinja2 renders them.
fn generation_as_if(t: &str) -> std::borrow::Cow<'_, str> {
    if !t.contains("generation") {
        return std::borrow::Cow::Borrowed(t);
    }
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find("{%") {
        let Some(j) = rest[i..].find("%}") else { break };
        let tag = &rest[i + 2..i + j];
        let lead = if tag.starts_with(['-', '+']) {
            &tag[..1]
        } else {
            ""
        };
        let trail = if tag.ends_with(['-', '+']) {
            &tag[tag.len() - 1..]
        } else {
            ""
        };
        let stmt = match tag.trim_matches(['-', '+']).trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        out.push_str(&rest[..i]);
        match stmt {
            Some(s) => {
                out.push_str("{%");
                out.push_str(lead);
                out.push(' ');
                out.push_str(s);
                out.push(' ');
                out.push_str(trail);
                out.push_str("%}");
            }
            None => out.push_str(&rest[i..i + j + 2]),
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

#[cfg(test)]
mod generation_tag_tests {
    use super::*;

    #[test]
    fn generation_tags_render_their_body() {
        let t = "{%- for m in messages %}{%- if m.role == 'assistant' %}\n{%- generation -%}\n\
                 {{ m.content }}\n{%- endgeneration %}{%- endif %}{%- endfor %}";
        let env = build_chat_env(t).unwrap();
        let msgs = vec![minijinja::context! { role => "assistant", content => "hi" }];
        let out = env
            .get_template("chat")
            .unwrap()
            .render(minijinja::context! { messages => msgs })
            .unwrap();
        assert_eq!(out, "hi");
        // A template without the tags is passed through untouched.
        assert!(matches!(
            generation_as_if("{{ x }}"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn string_tool_arguments_render_as_mappings() {
        // Qwen 3.5 / 4's shape: a mapping is iterated, a non-empty string refused.
        let t = "{%- for m in messages %}{%- for tc in m.tool_calls %}\
                 {%- set a = tc.function.arguments %}{%- if a is mapping %}\
                 {%- for k, v in a | items %}{{ k }}={{ v }};{% endfor %}\
                 {%- else %}{{ raise_exception('Expected dict.') }}{%- endif %}\
                 {%- endfor %}{%- endfor %}";
        let msgs = vec![serde_json::json!({
            "role": "assistant",
            "tool_calls": [{"type": "function",
                "function": {"name": "terminal", "arguments": "{\"cmd\":\"gcc a.c\"}"}}]
        })];
        let out = render_chat_template_full(t, &msgs, false, None, None, None, None).unwrap();
        assert_eq!(out, "cmd=gcc a.c;");
        // A string that is not a JSON object stays a string, and the template's own
        // raise_exception message comes through.
        let bad = vec![serde_json::json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "f", "arguments": "not json"}}]
        })];
        let err = render_chat_template_full(t, &bad, false, None, None, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Expected dict."), "{err}");
    }
}

/// The `tojson` filter of HF's chat-template environment: Python's `json.dumps(x,
/// ensure_ascii=False, indent=None, separators=None, sort_keys=False)`. Its text is
/// what a model saw in training: `", "` between items and `": "` after keys (`","`
/// between items when indented), Python float reprs (`1.0`, `1e-05`), non-ASCII kept
/// raw. `indent` (a count or a string) positionally or by keyword; `ensure_ascii`,
/// `separators`, `sort_keys` by keyword (GLM's templates pass `ensure_ascii=False`,
/// which the serde filter this replaced refused — every render failed). Map keys in
/// their insertion order.
fn py_tojson(
    value: minijinja::Value,
    indent: Option<minijinja::Value>,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<String, minijinja::Error> {
    let indent = match indent {
        Some(v) => Some(v),
        None => kwargs.get::<Option<minijinja::Value>>("indent")?,
    };
    let indent = match indent {
        Some(v) if !(v.is_none() || v.is_undefined()) => match v.as_str() {
            Some(s) => Some(s.to_string()),
            None => v.as_i64().map(|n| " ".repeat(n.max(0) as usize)),
        },
        _ => None,
    };
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators = kwargs
        .get::<Option<minijinja::Value>>("separators")?
        .and_then(|v| {
            let a = v.get_item_by_index(0).ok()?;
            let b = v.get_item_by_index(1).ok()?;
            Some((a.as_str()?.to_string(), b.as_str()?.to_string()))
        });
    kwargs.assert_all_used()?;
    let (item_sep, key_sep) = separators.unwrap_or_else(|| {
        let item = if indent.is_some() { "," } else { ", " };
        (item.to_string(), ": ".to_string())
    });
    let o = PyJson {
        indent,
        item_sep,
        key_sep,
        ensure_ascii,
        sort_keys,
    };
    let mut out = String::new();
    py_json(&value, &o, 0, &mut out)?;
    Ok(out)
}

/// `strftime(fmt)` of the UTC time `secs` after the Unix epoch, for the chat templates'
/// `strftime_now` (Python's takes local time; UTC needs no time-zone database and differs
/// from it by the date only near midnight). The C / Python directives templates use: `%Y
/// %y %m %d %e %j %B %b %h %A %a %H %I %M %S %p %Z %z %%`, and glibc's `%-d`-style unpadded
/// forms; any other directive is written as it stands.
fn strftime_utc(secs: i64, fmt: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // Civil date of a day count (the proleptic Gregorian calendar, eras of 400 years
    // counted from 0000-03-01 so that the leap day ends each year).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy_mar = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy_mar + 2) / 153;
    let day = doy_mar - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][month as usize - 1];
    let yday = before + day + i64::from(leap && month > 2);
    let wday = (days + 4).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let (hour, min, sec) = (sod / 3600, sod % 3600 / 60, sod % 60);
    let hour12 = if hour % 12 == 0 { 12 } else { hour % 12 };

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let unpadded = chars.next_if_eq(&'-').is_some();
        let num = |v: i64, w: usize| {
            if unpadded {
                v.to_string()
            } else {
                format!("{v:0w$}")
            }
        };
        let s = match chars.next() {
            Some('Y') => year.to_string(),
            Some('y') => num(year.rem_euclid(100), 2),
            Some('m') => num(month, 2),
            Some('d') => num(day, 2),
            Some('e') => format!("{day:>2}"),
            Some('j') => num(yday, 3),
            Some('B') => MONTHS[month as usize - 1].to_string(),
            Some('b' | 'h') => MONTHS[month as usize - 1][..3].to_string(),
            Some('A') => DAYS[wday].to_string(),
            Some('a') => DAYS[wday][..3].to_string(),
            Some('H') => num(hour, 2),
            Some('I') => num(hour12, 2),
            Some('M') => num(min, 2),
            Some('S') => num(sec, 2),
            Some('p') => if hour < 12 { "AM" } else { "PM" }.to_string(),
            Some('Z') => "UTC".to_string(),
            Some('z') => "+0000".to_string(),
            Some('%') => "%".to_string(),
            Some(o) => format!("%{}{o}", if unpadded { "-" } else { "" }),
            None => "%".to_string(),
        };
        out.push_str(&s);
    }
    out
}

struct PyJson {
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    ensure_ascii: bool,
    sort_keys: bool,
}

fn py_json(
    v: &minijinja::Value,
    o: &PyJson,
    level: usize,
    out: &mut String,
) -> std::result::Result<(), minijinja::Error> {
    use minijinja::value::ValueKind as K;
    // `[` items `]` / `{` items `}`: one per line under `indent`, else on one line.
    let open = |out: &mut String, i: usize| {
        if i > 0 {
            out.push_str(&o.item_sep);
        }
        if let Some(ind) = &o.indent {
            out.push('\n');
            out.push_str(&ind.repeat(level + 1));
        }
    };
    let close = |out: &mut String, n: usize, c: char| {
        if let (Some(ind), true) = (&o.indent, n > 0) {
            out.push('\n');
            out.push_str(&ind.repeat(level));
        }
        out.push(c);
    };
    match v.kind() {
        K::Undefined | K::None => out.push_str("null"),
        K::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        K::Number if v.is_integer() => out.push_str(&v.to_string()),
        K::Number => out.push_str(&py_float(f64::try_from(v.clone())?)),
        K::String => py_str(v.as_str().unwrap_or_default(), o.ensure_ascii, out),
        K::Seq | K::Iterable => {
            let items: Vec<minijinja::Value> = v.try_iter()?.collect();
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                open(out, i);
                py_json(it, o, level + 1, out)?;
            }
            close(out, items.len(), ']');
        }
        K::Map => {
            let mut keys: Vec<minijinja::Value> = v.try_iter()?.collect();
            if o.sort_keys {
                keys.sort_by_key(|k| k.to_string());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                open(out, i);
                py_str(&k.to_string(), o.ensure_ascii, out);
                out.push_str(&o.key_sep);
                py_json(&v.get_item(k)?, o, level + 1, out)?;
            }
            close(out, keys.len(), '}');
        }
        _ => out.push_str(&serde_json::to_string(v).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
        })?),
    }
    Ok(())
}

/// Python's `repr(float)`, as `json.dumps` writes it: the shortest round-trip digits,
/// a `.0` on an integral value, an exponent (`1e+16`, `1.5e-05`) outside 1e-4 ..
/// 1e16, `NaN` / `Infinity`.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{f:e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = e.parse().unwrap_or(0);
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    if f == f.trunc() {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

/// A JSON string as Python's `json.dumps` escapes it.
fn py_str(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && !c.is_ascii() => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------- internal helpers ----------

/// Build a WordPiece (BERT-style) tokenizer from GGUF metadata.
/// Covers `tokenizer.ggml.model = "bert"` — BGE / E5 / sentence-transformers
/// embedding models. The resulting tokenizer applies:
///   - BertNormalizer (lowercase + accent-strip on uncased models)
///   - BertPreTokenizer (whitespace + punctuation splitting)
///   - WordPiece model with `##` continuing-subword prefix
///   - TemplateProcessing that wraps inputs in `[CLS] … [SEP]` when
///     `add_special_tokens=true` is passed to `encode`
///
/// Lowercasing is auto-detected from the vocab: a vocab containing any
/// uppercase ASCII letter in a "normal" (non-control) token is treated
/// as cased and disables lowercasing. Most production BGE/E5 embedding
/// models are uncased, so the default path lowercases.
fn build_wordpiece_bert(
    tokens: &[String],
    token_types: &Option<Vec<i32>>,
    cls: Option<u32>,
    sep: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
    mask: Option<u32>,
) -> Result<HfTokenizer> {
    // Resolve special-token strings, falling back to BERT defaults if
    // the GGUF didn't pin an ID and the token happens to live in the
    // vocab. Real BGE/E5 GGUFs always set the IDs; the fallback is
    // defensive against synth fixtures / oddly-converted models.
    let resolve = |id: Option<u32>, default: &str| -> Option<String> {
        if let Some(i) = id {
            return tokens.get(i as usize).cloned();
        }
        if tokens.iter().any(|t| t == default) {
            return Some(default.to_string());
        }
        None
    };
    let cls_str = resolve(cls, "[CLS]");
    let sep_str = resolve(sep, "[SEP]");
    let unk_str = resolve(unk, "[UNK]").unwrap_or_else(|| "[UNK]".to_string());
    let pad_str = resolve(pad, "[PAD]");
    let mask_str = resolve(mask, "[MASK]");

    // The ids: the pinned one where it is in range, else the default string's place.
    let id_of = |id: Option<u32>, s: &Option<String>| -> Option<u32> {
        id.filter(|&i| (i as usize) < tokens.len()).or_else(|| {
            let s = s.as_ref()?;
            tokens.iter().position(|t| t == s).map(|p| p as u32)
        })
    };
    let cls_id = id_of(cls, &cls_str);
    let sep_id = id_of(sep, &sep_str);

    // Detect cased vs uncased by scanning the vocab. Production
    // embedding models that are *cased* always include uppercase
    // ASCII somewhere; uncased ones never do. Skip the special
    // tokens (control types) since those carry brackets like
    // `[CLS]` regardless.
    let lowercase = !tokens.iter().enumerate().any(|(i, t)| {
        let is_control = token_types
            .as_ref()
            .and_then(|tt| tt.get(i).copied())
            .map(|ty| matches!(ty, 3 | 4))
            .unwrap_or(false);
        !is_control && t.chars().any(|c| c.is_ascii_uppercase())
    });

    // WordPiece vocab map (token → id). GGUF BERT vocabs come in two spellings: HF's
    // (`word` starts a word, `##ing` continues one) and a word-START marked one
    // (`▁word` starts a word, a bare `ing` continues one — bge-small-en-v1.5's GGUF:
    // 23695 `▁` pieces, no `##`). The WordPiece model needs the first, so the second
    // is translated back, id for id: `▁x` -> `x`, a bare `x` -> `##x`; control /
    // user-defined tokens and `[...]` ones (`[unused0]`) stay as they are. Read with
    // `##` lookups, the marked vocab matched almost nothing — most words came out
    // `[UNK]` (a 1456-character text: 200 tokens where it has 393).
    let word_start_marked = !tokens.iter().any(|t| t.starts_with("##"))
        && tokens.iter().any(|t| t.starts_with('\u{2581}'));
    let is_control = |i: usize| -> bool {
        token_types
            .as_ref()
            .and_then(|tt| tt.get(i).copied())
            .is_some_and(|ty| matches!(ty, 3 | 4))
    };
    let mut vocab_map = serde_json::Map::with_capacity(tokens.len());
    for (id, tok) in tokens.iter().enumerate() {
        let piece =
            if !word_start_marked || is_control(id) || (tok.starts_with('[') && tok.ends_with(']'))
            {
                tok.clone()
            } else if let Some(rest) = tok.strip_prefix('\u{2581}').filter(|r| !r.is_empty()) {
                rest.to_string()
            } else {
                format!("##{tok}")
            };
        vocab_map.insert(piece, json!(id));
    }

    // Register control / user-defined tokens + the special-token set
    // as added tokens so the WordPiece splitter treats them as atomic.
    let mut added_tokens: Vec<Value> = Vec::new();
    if let Some(types) = token_types {
        for (id, ty) in types.iter().enumerate() {
            if matches!(*ty, 3 | 4) {
                if let Some(tok) = tokens.get(id) {
                    push_added(&mut added_tokens, id as u32, tok, *ty == 3);
                }
            }
        }
    }
    for (opt_id, default_str, is_special) in [
        (cls, "[CLS]", true),
        (sep, "[SEP]", true),
        (pad, "[PAD]", true),
        (unk, "[UNK]", true),
        (mask, "[MASK]", true),
    ] {
        let id = match opt_id {
            Some(i) => Some(i),
            None => tokens
                .iter()
                .position(|t| t == default_str)
                .map(|p| p as u32),
        };
        if let Some(id) = id {
            if let Some(tok) = tokens.get(id as usize) {
                if !added_tokens.iter().any(|v| v["id"] == json!(id)) {
                    push_added(&mut added_tokens, id, tok, is_special);
                }
            }
        }
    }

    let mut model = serde_json::Map::new();
    model.insert("type".into(), json!("WordPiece"));
    model.insert("unk_token".into(), json!(unk_str));
    model.insert("continuing_subword_prefix".into(), json!("##"));
    model.insert("max_input_chars_per_word".into(), json!(100));
    model.insert("vocab".into(), Value::Object(vocab_map));

    // Build a TemplateProcessing post-processor that wraps the input
    // in `[CLS] … [SEP]` when `add_special_tokens=true` (the default
    // for embedding clients). This is what makes the tokenizer produce
    // a sequence the BERT model can consume directly.
    let post_processor = if let (Some(cls_s), Some(sep_s), Some(cls_i), Some(sep_i)) =
        (cls_str.as_ref(), sep_str.as_ref(), cls_id, sep_id)
    {
        let mut special_tokens = serde_json::Map::new();
        special_tokens.insert(
            cls_s.clone(),
            json!({
                "id": cls_s,
                "ids": [cls_i],
                "tokens": [cls_s],
            }),
        );
        special_tokens.insert(
            sep_s.clone(),
            json!({
                "id": sep_s,
                "ids": [sep_i],
                "tokens": [sep_s],
            }),
        );
        json!({
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": cls_s, "type_id": 0 } },
                { "Sequence":     { "id": "A",   "type_id": 0 } },
                { "SpecialToken": { "id": sep_s, "type_id": 0 } },
            ],
            "pair": [
                { "SpecialToken": { "id": cls_s, "type_id": 0 } },
                { "Sequence":     { "id": "A",   "type_id": 0 } },
                { "SpecialToken": { "id": sep_s, "type_id": 0 } },
                { "Sequence":     { "id": "B",   "type_id": 1 } },
                { "SpecialToken": { "id": sep_s, "type_id": 1 } },
            ],
            "special_tokens": special_tokens,
        })
    } else {
        Value::Null
    };

    // Silence unused-variable warnings for the special-token strings
    // that only feed the diagnostic / future-use path.
    let _ = (pad_str, mask_str);

    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": null,
            "lowercase": lowercase,
        },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "post_processor": post_processor,
        "decoder": {
            "type": "WordPiece",
            "prefix": "##",
            "cleanup": true,
        },
        "model": model,
    });

    let bytes = serde_json::to_vec(&tokenizer_json)
        .map_err(|e| TokenizerError::Load(format!("json encode: {e}")))?;
    HfTokenizer::from_bytes(&bytes).map_err(|e| TokenizerError::Load(e.to_string()))
}

/// Build a SentencePiece tokenizer from GGUF metadata — `tokenizer.ggml.model =
/// "llama"`: Llama-1/2, Mistral v0.1/0.2, TinyLlama, Phi-3, Yi, Gemma 1/2/3/3n. The
/// piece scores in `tokenizer.ggml.scores` are the merge priorities (a BPE-trained
/// model stores minus each piece's merge rank: Gemma 3's `▁the` is -12, `▁t` -0,
/// `he` -5); see [`spm_merges`].
#[allow(clippy::too_many_arguments)]
fn build_spm(
    tokens: &[String],
    gguf: &Gguf,
    token_types: &Option<Vec<i32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
    add_space_prefix: bool,
) -> Result<HfTokenizer> {
    let scores = read_f32_array_opt(gguf, "tokenizer.ggml.scores")
        .ok_or(TokenizerError::MissingMeta("tokenizer.ggml.scores"))?;
    if scores.len() != tokens.len() {
        return Err(TokenizerError::Load(format!(
            "scores length {} != tokens length {}",
            scores.len(),
            tokens.len()
        )));
    }
    build_spm_from_parts(
        tokens,
        &scores,
        token_types,
        bos,
        eos,
        pad,
        unk,
        add_space_prefix,
    )
}

/// SentencePiece encoding as merges: starting from the characters (bytes where a
/// character has no piece), repeatedly join the adjacent pair whose joined text is the
/// highest-scoring NORMAL piece, the leftmost on a tie. As a BPE, every split of a
/// normal piece into two pieces is a merge, ranked by the joined piece's score
/// (descending), then its id, then the two halves' ids — the order HF's SentencePiece
/// converter gives them. This replaced a Unigram (Viterbi) model over the same
/// scores, which maximized their SUM: with scores of minus a merge rank, that favoured
/// many early (short) pieces — Gemma 3 tokenized `▁the` as `▁t` + `he` and its replies
/// read `mutex` as `mute`.
fn spm_merges(tokens: &[String], scores: &[f32], token_types: &Option<Vec<i32>>) -> Vec<Value> {
    // Control / user-defined / byte / unused pieces are never built from text.
    let normal = |id: usize| {
        token_types
            .as_ref()
            .is_none_or(|t| matches!(t.get(id), Some(1) | None))
    };
    let index: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .filter(|&(i, _)| normal(i))
        .map(|(i, t)| (t.as_str(), i))
        .collect();
    let mut m: Vec<(f32, usize, usize, usize)> = Vec::new();
    for (id, t) in tokens.iter().enumerate() {
        if !normal(id) {
            continue;
        }
        for (b, _) in t.char_indices().skip(1) {
            let (l, r) = t.split_at(b);
            if let (Some(&li), Some(&ri)) = (index.get(l), index.get(r)) {
                m.push((scores[id], id, li, ri));
            }
        }
    }
    m.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    m.into_iter()
        .map(|(_, _, l, r)| json!([tokens[l], tokens[r]]))
        .collect()
}

/// Assemble the SentencePiece tokenizer JSON from already-extracted vocab parts and
/// hand it to `tokenizers`. Split out of [`build_spm`] so it can be unit-tested with a
/// synthetic vocab without constructing a full GGUF fixture.
#[allow(clippy::too_many_arguments)]
fn build_spm_from_parts(
    tokens: &[String],
    scores: &[f32],
    token_types: &Option<Vec<i32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
    add_space_prefix: bool,
) -> Result<HfTokenizer> {
    // M3: `tokenizer.ggml.add_space_prefix` → Metaspace `prepend_scheme`. true
    // (default, historical Llama behaviour) adds one leading ▁ to the input's first
    // section; false adds none.
    let prepend_scheme = if add_space_prefix { "first" } else { "never" };

    // Build added tokens for special / control / user-defined entries so
    // the model doesn't try to split them.
    let mut added_tokens: Vec<Value> = Vec::new();
    if let Some(types) = token_types {
        for (id, ty) in types.iter().enumerate() {
            // 1=normal, 2=unknown, 3=control, 4=user-defined, 5=unused, 6=byte
            if matches!(*ty, 3 | 4) {
                if let Some(tok) = tokens.get(id) {
                    push_added(&mut added_tokens, id as u32, tok, *ty == 3);
                }
            }
        }
    }
    for (opt_id, is_special) in [(bos, true), (eos, true), (pad, true), (unk, false)] {
        if let Some(id) = opt_id {
            if let Some(tok) = tokens.get(id as usize) {
                if !added_tokens.iter().any(|v| v["id"] == json!(id)) {
                    push_added(&mut added_tokens, id, tok, is_special);
                }
            }
        }
    }

    // Real Llama/Mistral/Gemma SPM tokenizers carry the 256 `<0xNN>` byte tokens
    // (token_type == 6) and enable SentencePiece byte fallback: any character with
    // no vocab piece is emitted as its raw UTF-8 bytes (the `<0xNN>` tokens) and
    // reassembled on decode. Gate on actually having the byte tokens — enabling
    // byte fallback without the `<0xNN>` pieces in the vocab would make unknown
    // chars unencodable.
    let has_byte_tokens = token_types
        .as_ref()
        .map(|tt| tt.contains(&6))
        .unwrap_or(false);

    let mut vocab_map = serde_json::Map::with_capacity(tokens.len());
    for (id, tok) in tokens.iter().enumerate() {
        vocab_map.insert(tok.clone(), json!(id));
    }
    let mut model = serde_json::Map::new();
    model.insert("type".into(), json!("BPE"));
    model.insert("dropout".into(), Value::Null);
    if let Some(tok) = unk.and_then(|u| tokens.get(u as usize)) {
        model.insert("unk_token".into(), json!(tok));
    }
    model.insert("continuing_subword_prefix".into(), Value::Null);
    model.insert("end_of_word_suffix".into(), Value::Null);
    model.insert("fuse_unk".into(), json!(true));
    model.insert("byte_fallback".into(), json!(has_byte_tokens));
    model.insert("ignore_merges".into(), json!(false));
    model.insert("vocab".into(), Value::Object(vocab_map));
    model.insert(
        "merges".into(),
        Value::Array(spm_merges(tokens, scores, token_types)),
    );

    // Decoder: Metaspace (▁ → space) in all cases. When byte fallback is
    // on, run ByteFallback first so consecutive `<0xNN>` tokens are
    // turned back into their UTF-8 text before the metaspace
    // substitution (a Sequence decoder, mirroring real Llama
    // tokenizer.json).
    let metaspace_decoder = json!({
        "type": "Metaspace",
        "replacement": "▁",
        "prepend_scheme": prepend_scheme,
    });
    let decoder = if has_byte_tokens {
        json!({
            "type": "Sequence",
            "decoders": [
                { "type": "ByteFallback" },
                metaspace_decoder,
            ],
        })
    } else {
        metaspace_decoder
    };

    // Spaces become ▁ with NO split at them: SentencePiece merges across the whole
    // text, and its vocabularies hold pieces of several spaces / newlines.
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": prepend_scheme,
            "split": false,
        },
        "post_processor": null,
        "decoder": decoder,
        "model": model,
    });

    let bytes = serde_json::to_vec(&tokenizer_json)
        .map_err(|e| TokenizerError::Load(format!("json encode: {e}")))?;
    HfTokenizer::from_bytes(&bytes).map_err(|e| TokenizerError::Load(e.to_string()))
}

/// Control tokens whose TEXT the server reads back out of a completion: tool-call
/// and reasoning delimiters. A detok with `skip_special_tokens` drops every special
/// token, and some families mark these as control tokens (DeepSeek V3.x's
/// `<｜tool▁calls▁begin｜>` and V3.2's `｜DSML｜`, Kimi K2's section markers) — the
/// call came back as bare `function_calls>` / JSON text the parser could not
/// place. They are added tokens either way (atomic in encode); only decode keeps them.
const OUTPUT_MARKERS: &[&str] = &[
    "｜DSML｜",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁sep｜>",
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
    "<|content_invoke_tool_json|>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|python_tag|>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<seed:think>",
    "</seed:think>",
    "<|START_THINKING|>",
    "<|END_THINKING|>",
];

fn push_added(added: &mut Vec<Value>, id: u32, content: &str, special: bool) {
    let special = special && !OUTPUT_MARKERS.contains(&content);
    added.push(json!({
        "id": id,
        "content": content,
        "special": special,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
    }));
}

// Per-family byte-level BPE split regexes. These are DATA — the exact
// `pre_tokenizer` Split pattern from each family's public `tokenizer.json`
// (not llama.cpp code). They differ from the plain GPT-2 regex mainly in
// how digits and leading whitespace are grouped (e.g. Qwen2 splits every
// digit, Llama-3 groups 1-3, GPT-2 is unbounded), so reading
// `tokenizer.ggml.pre` is what makes a Llama-3 / Qwen2 GGUF tokenize
// bit-for-bit like its HF `tokenizer.json`.

/// GPT-2 / original byte-level BPE. Identical to the regex HF's
/// `ByteLevel{use_regex:true}` applies internally, so `gpt-2` models take
/// the DEFAULT path below (byte-identical to pre-M3 behaviour).
// Retained for reference; gpt-2 models take the DEFAULT regex path, so this is unused.
#[allow(dead_code)]
const RE_GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
/// Llama-3 (`llama-bpe`); `smaug-bpe` shares it. Case-insensitive
/// contractions, letters allow one leading non-alnum, digits grouped 1-3.
const RE_LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen2 — as Llama-3 but digits are split ONE at a time (`\p{N}`).
const RE_QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Falcon — GPT-2 with a leading punctuation/symbol class.
const RE_FALCON: &str =
    r"[\p{P}$+<=>^~|`]+|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
/// GPT-4o / o200k_base. Splits case runs and groups digits 1-3.
const RE_GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Per-family byte-level BPE pre-tokenizer regexes, reproduced VERBATIM from
/// each family's own public HuggingFace `tokenizer.json` `pre_tokenizer`
/// Split patterns — public model DATA, not `llama.cpp` source. They differ
/// from the plain GPT-2 regex mostly in how digits, whitespace and CJK runs
/// are grouped, so reading `tokenizer.ggml.pre` is what makes each GGUF
/// tokenize bit-for-bit like its HF `tokenizer.json`.
///
/// DeepSeek-Coder (`deepseek-ai/deepseek-coder-6.7b-base`): newline, then
/// (ws?)letters / (ws?)punct / CJK runs, then individual digits.
const RE_DEEPSEEK_NEWLINE: &str = "[\r\n]";
const RE_DEEPSEEK_LETTERS: &str = "\\s?\\p{L}+";
const RE_DEEPSEEK_PUNCT: &str = "\\s?\\p{P}+";
/// CJK / Hangul run; shared by deepseek-coder and deepseek-llm (identical in
/// both tokenizer.json files). The `\u{800}-\u{4e00}` sub-range is as
/// published upstream (it is a superset of the CJK block that follows).
const RE_DEEPSEEK_CJK: &str = "[\u{4e00}-\u{9fa5}\u{800}-\u{4e00}\u{ac00}-\u{d7ff}]+";
/// DeepSeek-LLM (`deepseek-ai/deepseek-llm-7b-base`): as Coder, but with
/// explicit cased-letter (Latin/Greek/Cyrillic/… incl. supplementary-plane
/// cased blocks) and fullwidth/CJK-punctuation classes plus a trailing-
/// whitespace split. The long letter class is the upstream enumeration of
/// "cased letters excluding the CJK runs handled by RE_DEEPSEEK_CJK".
const RE_DEEPSEEK_LLM_LETTERS: &str = "\\s?[A-Za-z\u{b5}\u{c0}-\u{d6}\u{d8}-\u{f6}\u{f8}-\u{1ba}\u{1bc}-\u{1bf}\u{1c4}-\u{293}\u{295}-\u{2af}\u{370}-\u{373}\u{376}\u{377}\u{37b}-\u{37d}\u{37f}\u{386}\u{388}-\u{38a}\u{38c}\u{38e}-\u{3a1}\u{3a3}-\u{3f5}\u{3f7}-\u{481}\u{48a}-\u{52f}\u{531}-\u{556}\u{10a0}-\u{10c5}\u{13a0}-\u{13f5}\u{13f8}-\u{13fd}\u{1c90}-\u{1cba}\u{1cbd}-\u{1cbf}\u{1d00}-\u{1d2b}\u{1d6b}-\u{1d77}\u{1d79}-\u{1d9a}\u{1e00}-\u{1f15}\u{1f18}-\u{1f1d}\u{1f20}-\u{1f45}\u{1f48}-\u{1f4d}\u{1f50}-\u{1f57}\u{1f59}\u{1f5b}\u{1f5d}\u{1f5f}-\u{1f7d}\u{1f80}-\u{1fb4}\u{1fb6}-\u{1fbc}\u{1fbe}\u{1fc2}-\u{1fc4}\u{1fc6}-\u{1fcc}\u{1fd0}-\u{1fd3}\u{1fd6}-\u{1fdb}\u{1fe0}-\u{1fec}\u{1ff2}-\u{1ff4}\u{1ff6}-\u{1ffc}\u{2102}\u{2107}\u{210a}-\u{2113}\u{2115}\u{2119}-\u{211d}\u{2124}\u{2126}\u{2128}\u{212a}-\u{212d}\u{212f}-\u{2134}\u{2139}\u{213c}-\u{213f}\u{2145}-\u{2149}\u{214e}\u{2183}\u{2184}\u{2c00}-\u{2c7b}\u{2c7e}-\u{2ce4}\u{2ceb}-\u{2cee}\u{2cf2}\u{2cf3}\u{a640}-\u{a66d}\u{a680}-\u{a69b}\u{a722}-\u{a76f}\u{a771}-\u{a787}\u{a78b}-\u{a78e}\u{ab70}-\u{abbf}\u{fb00}-\u{fb06}\u{fb13}-\u{fb17}\u{ff21}-\u{ff3a}\u{ff41}-\u{ff5a}\u{10400}-\u{1044f}\u{104b0}-\u{104d3}\u{104d8}-\u{104fb}\u{10c80}-\u{10cb2}\u{10cc0}-\u{10cf2}\u{118a0}-\u{118df}\u{1e900}-\u{1e943}]+";
const RE_DEEPSEEK_LLM_PUNCT: &str =
    "\\s?[!-/:-~\u{ff01}-\u{ff0f}\u{ff1a}-\u{ff5e}\u{2018}-\u{201f}\u{3000}-\u{3002}]+";
const RE_DEEPSEEK_TRAILING_WS: &str = "\\s+$";
/// DeepSeek-V3 (`deepseek-ai/DeepSeek-V3`, also used by R1): 1-3 digit groups,
/// then a Hiragana/Katakana/CJK run, then a GPT-4-style main regex. V3's
/// tokenizer.json has NO separate Digits stage (digits are the first Split).
const RE_DEEPSEEK_V3_DIGITS: &str = "\\p{N}{1,3}";
const RE_DEEPSEEK_V3_CJK: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
const RE_DEEPSEEK_V3_MAIN: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
/// Tekken (Mistral Nemo / `mistralai/Mistral-Nemo-Base-2407`): the o200k-style
/// cased-run regex, but splitting digits ONE at a time (`\p{N}`) and without
/// the apostrophe-contraction groups.
const RE_TEKKEN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Qwen3.5 / 3.6 / 3.8 / Qwen4 (`qwen35`): Qwen2's regex with combining marks
/// (`\p{M}`) joining letter runs and kept out of the symbol class. Its
/// `tokenizer.json` also NFC-normalizes the input ([`bpe_normalizer_json`]).
const RE_QWEN35: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
/// Flint (`flint`, RecursiveSI): after its digit and CJK splits (the DeepSeek-V3
/// pair), the o200k-style cased-run regex with punctuation / symbol runs
/// (`[\p{P}\p{S}]`) and no digit alternative.
const RE_FLINT_MAIN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// A byte-level BPE `Split{regex, Isolated}` pre-tokenizer stage.
fn split_stage(regex: &str) -> Value {
    json!({
        "type": "Split",
        "pattern": { "Regex": regex },
        "behavior": "Isolated",
        "invert": false
    })
}

/// The `Digits{individual_digits:true}` stage — splits every digit into its
/// own pre-token (deepseek, command-r, starcoder pre-split digits this way).
fn digits_stage() -> Value {
    json!({ "type": "Digits", "individual_digits": true })
}

/// The terminal `ByteLevel` stage. `use_regex=false` when earlier Split
/// stages already did all the chunking (the byte map must NOT re-split);
/// `use_regex=true` when ByteLevel itself applies the GPT-2 split (families
/// whose only pre-stage is digit splitting, e.g. command-r / starcoder) and
/// for the historical default below.
fn byte_level_stage(use_regex: bool) -> Value {
    json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": true,
        "use_regex": use_regex
    })
}

/// Build the byte-level BPE `pre_tokenizer` JSON for a `tokenizer.ggml.pre`
/// family. Each known family is the EXACT stage sequence from its public HF
/// `tokenizer.json` (`Sequence[<Split/Digits stages…>, ByteLevel]`). An
/// absent key, `gpt-2` (whose regex IS the ByteLevel default) and any family
/// we do not carry all return the historical single `ByteLevel{use_regex:true}`
/// — byte-identical to pre-M3, so existing / unrecognized models are never
/// mis-split.
fn bpe_pretokenizer_json(pre: Option<&str>) -> Value {
    let stages: Vec<Value> = match pre {
        // --- M3: single-Split families (one family regex, then byte map) ---
        // GLM 4.x / 5.x (`glm4`) ship the Llama-3 regex verbatim.
        Some("llama3" | "llama-bpe" | "smaug-bpe" | "glm4") => {
            vec![split_stage(RE_LLAMA3), byte_level_stage(false)]
        }
        Some("qwen2") => vec![split_stage(RE_QWEN2), byte_level_stage(false)],
        // Qwen4 keeps the Qwen3.5 vocabulary and regex (its tiktoken `pat_str`).
        Some("qwen35" | "qwen4") => vec![split_stage(RE_QWEN35), byte_level_stage(false)],
        Some("falcon" | "falcon3") => vec![split_stage(RE_FALCON), byte_level_stage(false)],
        // Llama 4, Inkling and GigaChat 3 ship the o200k regex verbatim.
        Some("gpt-4o" | "gpt4o" | "llama4" | "inkling" | "inkling2" | "gigachat") => {
            vec![split_stage(RE_GPT4O), byte_level_stage(false)]
        }
        // --- M3-tail: Mistral tekken — one Split, then byte map. `pixtral` is
        // the same Tekken vocabulary's regex (Mistral Medium 3.5's GGUFs). ---
        Some("tekken" | "pixtral") => vec![split_stage(RE_TEKKEN), byte_level_stage(false)],
        // --- M3-tail: digit-split then GPT-2 ByteLevel (ByteLevel re-applies
        // its own regex, so use_regex:true). command-r + starcoder/2 share
        // this exact 2-stage pre-tokenizer in their tokenizer.json. ---
        // SmolLM's vocabulary (Ouro) carries the same two stages, and so does the
        // StarCoder-derived one `refact` names (Granite 3.x).
        Some("command-r" | "starcoder" | "starcoder2" | "smollm" | "refact") => {
            vec![digits_stage(), byte_level_stage(true)]
        }
        // --- M3-tail: DeepSeek-Coder multi-Split sequence ---
        Some("deepseek-coder") => vec![
            split_stage(RE_DEEPSEEK_NEWLINE),
            split_stage(RE_DEEPSEEK_LETTERS),
            split_stage(RE_DEEPSEEK_PUNCT),
            split_stage(RE_DEEPSEEK_CJK),
            digits_stage(),
            byte_level_stage(false),
        ],
        // --- M3-tail: DeepSeek-LLM multi-Split sequence ---
        Some("deepseek-llm") => vec![
            split_stage(RE_DEEPSEEK_NEWLINE),
            split_stage(RE_DEEPSEEK_LLM_LETTERS),
            split_stage(RE_DEEPSEEK_LLM_PUNCT),
            split_stage(RE_DEEPSEEK_TRAILING_WS),
            split_stage(RE_DEEPSEEK_CJK),
            digits_stage(),
            byte_level_stage(false),
        ],
        // --- M3-tail: DeepSeek-V3 (digits in the first Split, NO Digits stage).
        // DeepSeek-V4 / V4.1 GGUFs name the identical sequence `joyai-llm`. ---
        Some("deepseek-v3" | "joyai-llm") => vec![
            split_stage(RE_DEEPSEEK_V3_DIGITS),
            split_stage(RE_DEEPSEEK_V3_CJK),
            split_stage(RE_DEEPSEEK_V3_MAIN),
            byte_level_stage(false),
        ],
        // Flint: the DeepSeek-V3 digit + CJK splits, then its own main regex.
        Some("flint") => vec![
            split_stage(RE_DEEPSEEK_V3_DIGITS),
            split_stage(RE_DEEPSEEK_V3_CJK),
            split_stage(RE_FLINT_MAIN),
            byte_level_stage(false),
        ],
        // gpt-2 (== ByteLevel default) + any family we do not carry → the
        // historical single ByteLevel path (byte-identical to pre-M3).
        _ => return byte_level_stage(true),
    };
    json!({ "type": "Sequence", "pretokenizers": stages })
}

/// The `normalizer` of a byte-level BPE family's `tokenizer.json`: NFC for the
/// Qwen3.5+ vocabulary, none for every other family — Qwen4's tiktoken tokenizer
/// (same vocabulary, `qwen4`) does not normalize.
fn bpe_normalizer_json(pre: Option<&str>) -> Value {
    match pre {
        Some("qwen35") => json!({ "type": "NFC" }),
        _ => Value::Null,
    }
}

/// Whether a family's BPE model sets `ignore_merges` (a pre-token that is itself
/// a vocabulary entry is emitted whole, before any merge): the o200k-derived
/// vocabularies — Tekken (Mistral), Llama 4, Inkling.
fn bpe_ignore_merges(pre: Option<&str>) -> bool {
    // GLM 4.x / 5.x set it too; Qwen4's tokenizer is tiktoken, which emits a
    // pre-token that is a vocabulary entry whole.
    matches!(
        pre,
        Some("tekken" | "pixtral" | "llama4" | "inkling" | "inkling2" | "glm4" | "qwen4")
    )
}

#[allow(clippy::too_many_arguments)]
fn build_bpe_byte_level(
    tokens: &[String],
    gguf: &Gguf,
    token_types: &Option<Vec<i32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
    pre: Option<&str>,
) -> Result<HfTokenizer> {
    let (model, added_tokens) =
        bpe_model_parts(tokens, gguf, token_types, bos, eos, pad, unk, false);
    let mut model = model;
    model.insert("ignore_merges".into(), json!(bpe_ignore_merges(pre)));

    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": bpe_normalizer_json(pre),
        // M3: per-family pre-tokenizer from `tokenizer.ggml.pre`. Default
        // (absent / gpt-2 / unknown) is the historical single ByteLevel.
        "pre_tokenizer": bpe_pretokenizer_json(pre),
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": model
    });

    let bytes = serde_json::to_vec(&tokenizer_json)
        .map_err(|e| TokenizerError::Load(format!("json encode: {e}")))?;
    HfTokenizer::from_bytes(&bytes).map_err(|e| TokenizerError::Load(e.to_string()))
}

/// `tokenizer.ggml.model = "gemma4"` (Gemma 4): a SentencePiece-style BPE with merges —
/// every space normalized to `▁`, split after each space (a no-op once they are gone, so
/// the text is one word), `<0xNN>` byte fallback, no dummy prefix. The decoder maps `▁`
/// back to a space, then the byte pieces, then fuses. The structure of Google's
/// `tokenizer.json` for these models; the GGUF's own merge list is used as-is (it can
/// hold a few hundred merges the current HF file pruned).
#[allow(clippy::too_many_arguments)]
fn build_bpe_metaspace(
    tokens: &[String],
    gguf: &Gguf,
    token_types: &Option<Vec<i32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
) -> Result<HfTokenizer> {
    let (mut model, added_tokens) =
        bpe_model_parts(tokens, gguf, token_types, bos, eos, pad, unk, true);
    model.insert("ignore_merges".into(), json!(false));
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": false
        },
        "post_processor": null,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]
        },
        "model": model
    });
    let bytes = serde_json::to_vec(&tokenizer_json)
        .map_err(|e| TokenizerError::Load(format!("json encode: {e}")))?;
    HfTokenizer::from_bytes(&bytes).map_err(|e| TokenizerError::Load(e.to_string()))
}

/// The BPE `model` object (vocab, merges, unk) and the added-token list shared by the
/// byte-level and the SentencePiece-style BPE builders. `byte_fallback` also fuses
/// unknown pieces (SentencePiece behaviour).
#[allow(clippy::too_many_arguments)]
fn bpe_model_parts(
    tokens: &[String],
    gguf: &Gguf,
    token_types: &Option<Vec<i32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    unk: Option<u32>,
    byte_fallback: bool,
) -> (serde_json::Map<String, Value>, Vec<Value>) {
    let merges_raw = read_string_array_opt(gguf, "tokenizer.ggml.merges").unwrap_or_default();
    let merges: Vec<Value> = merges_raw
        .iter()
        .filter_map(|m| {
            let (a, b) = m.split_once(' ')?;
            Some(json!([a, b]))
        })
        .collect();

    let mut vocab_map = serde_json::Map::with_capacity(tokens.len());
    for (id, tok) in tokens.iter().enumerate() {
        vocab_map.insert(tok.clone(), json!(id));
    }

    // Token-type IDs of 3 (control) / 4 (user-defined) / 6 (byte) get
    // registered as added tokens so the BPE doesn't try to split them.
    // Type 1 (normal) and 2 (unknown) stay in the vocab.
    let mut added_tokens: Vec<Value> = Vec::new();
    if let Some(types) = token_types {
        for (id, ty) in types.iter().enumerate() {
            // 1=normal, 2=unknown, 3=control, 4=user-defined, 5=unused, 6=byte
            if matches!(*ty, 3 | 4) {
                if let Some(tok) = tokens.get(id) {
                    push_added(&mut added_tokens, id as u32, tok, *ty == 3);
                }
            }
        }
    }
    for (opt_id, is_special) in [(bos, true), (eos, true), (pad, true), (unk, false)] {
        if let Some(id) = opt_id {
            if let Some(tok) = tokens.get(id as usize) {
                if !added_tokens.iter().any(|v| v["id"] == json!(id)) {
                    push_added(&mut added_tokens, id, tok, is_special);
                }
            }
        }
    }

    let mut model = serde_json::Map::new();
    model.insert("type".into(), json!("BPE"));
    model.insert("dropout".into(), Value::Null);
    if let Some(unk_id) = unk {
        if let Some(tok) = tokens.get(unk_id as usize) {
            model.insert("unk_token".into(), json!(tok));
        }
    }
    model.insert("continuing_subword_prefix".into(), Value::Null);
    model.insert("end_of_word_suffix".into(), Value::Null);
    model.insert("fuse_unk".into(), json!(byte_fallback));
    model.insert("byte_fallback".into(), json!(byte_fallback));
    model.insert("vocab".into(), Value::Object(vocab_map));
    model.insert("merges".into(), Value::Array(merges));
    (model, added_tokens)
}

fn read_string(gguf: &Gguf, key: &'static str) -> Result<String> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::String(s)) => Ok(s.clone()),
        Some(_) => Err(TokenizerError::BadMetaType(key)),
        None => Err(TokenizerError::MissingMeta(key)),
    }
}

fn read_string_opt(gguf: &Gguf, key: &str) -> Option<String> {
    match gguf.metadata_get(key)? {
        MetadataValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

fn read_string_array(gguf: &Gguf, key: &'static str) -> Result<Vec<String>> {
    match gguf.metadata_get(key) {
        Some(MetadataValue::Array(arr)) => arr
            .iter()
            .map(|v| match v {
                MetadataValue::String(s) => Ok(s.clone()),
                _ => Err(TokenizerError::BadMetaType(key)),
            })
            .collect(),
        Some(_) => Err(TokenizerError::BadMetaType(key)),
        None => Err(TokenizerError::MissingMeta(key)),
    }
}

fn read_string_array_opt(gguf: &Gguf, key: &str) -> Option<Vec<String>> {
    match gguf.metadata_get(key)? {
        MetadataValue::Array(arr) => arr
            .iter()
            .map(|v| match v {
                MetadataValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
}

fn read_i32_array_opt(gguf: &Gguf, key: &str) -> Option<Vec<i32>> {
    match gguf.metadata_get(key)? {
        MetadataValue::Array(arr) => arr
            .iter()
            .map(|v| match v {
                MetadataValue::I32(x) => Some(*x),
                MetadataValue::U32(x) => Some(*x as i32),
                _ => None,
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
}

fn read_f32_array_opt(gguf: &Gguf, key: &str) -> Option<Vec<f32>> {
    match gguf.metadata_get(key)? {
        MetadataValue::Array(arr) => arr
            .iter()
            .map(|v| match v {
                MetadataValue::F32(x) => Some(*x),
                MetadataValue::F64(x) => Some(*x as f32),
                _ => None,
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
}

fn read_u32_opt(gguf: &Gguf, key: &str) -> Option<u32> {
    match gguf.metadata_get(key)? {
        MetadataValue::U32(v) => Some(*v),
        MetadataValue::I32(v) if *v >= 0 => Some(*v as u32),
        MetadataValue::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
        _ => None,
    }
}

fn read_bool_opt(gguf: &Gguf, key: &str) -> Option<bool> {
    match gguf.metadata_get(key)? {
        MetadataValue::Bool(b) => Some(*b),
        _ => None,
    }
}

#[allow(dead_code)]
fn _unused_for_future_sp(_: &HashMap<String, f64>) {}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- M3: pre-tokenizer families + SPM add_space_prefix ---------------

    /// The pre-M3 default pre-tokenizer JSON (single ByteLevel, regex on).
    fn default_bytelevel_json() -> Value {
        json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        })
    }

    /// A word-start marked BERT vocab (`▁word` / bare continuation — bge-small-en-v1.5's
    /// GGUF) encodes as the HF `word` / `##cont` one, and `[CLS]` is found by its string
    /// where no id is pinned.
    #[test]
    fn wordpiece_word_start_marked_vocab_is_translated() {
        let tokens: Vec<String> = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "\u{2581}hello",
            "\u{2581}play",
            "ing",
            "\u{2581}.",
            ".",
            "[unused0]",
        ]
        .map(String::from)
        .to_vec();
        let types = Some(vec![3, 3, 3, 3, 1, 1, 1, 1, 1, 1]);
        let hf = build_wordpiece_bert(&tokens, &types, None, Some(3), Some(0), Some(1), None)
            .expect("build");
        let enc = hf.encode("Hello playing.", true).expect("encode");
        assert_eq!(enc.get_ids(), &[2, 4, 5, 6, 7, 3]);
    }

    #[test]
    fn bpe_default_pretokenizer_is_byte_identical_to_pre_m3() {
        // Absent `pre` key, gpt-2, and any unrecognized family all produce
        // the exact historical single-ByteLevel pre-tokenizer — so existing
        // GGUF models tokenize byte-for-byte as before.
        assert_eq!(bpe_pretokenizer_json(None), default_bytelevel_json());
        assert_eq!(
            bpe_pretokenizer_json(Some("gpt-2")),
            default_bytelevel_json()
        );
        assert_eq!(
            bpe_pretokenizer_json(Some("gpt2")),
            default_bytelevel_json()
        );
        assert_eq!(
            bpe_pretokenizer_json(Some("some-future-family")),
            default_bytelevel_json()
        );
    }

    #[test]
    fn bpe_known_family_emits_split_then_bytelevel_sequence() {
        let pt = bpe_pretokenizer_json(Some("llama3"));
        assert_eq!(pt["type"], json!("Sequence"));
        let seq = pt["pretokenizers"].as_array().unwrap();
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[0]["type"], json!("Split"));
        assert_eq!(seq[0]["behavior"], json!("Isolated"));
        assert_eq!(seq[0]["pattern"]["Regex"], json!(RE_LLAMA3));
        assert_eq!(seq[1]["type"], json!("ByteLevel"));
        assert_eq!(seq[1]["use_regex"], json!(false));
        // llama-bpe / smaug-bpe share the Llama-3 regex; qwen2 differs.
        assert_eq!(
            bpe_pretokenizer_json(Some("llama-bpe")),
            bpe_pretokenizer_json(Some("llama3"))
        );
        assert_eq!(
            bpe_pretokenizer_json(Some("smaug-bpe")),
            bpe_pretokenizer_json(Some("llama3"))
        );
        assert_ne!(
            bpe_pretokenizer_json(Some("qwen2")),
            bpe_pretokenizer_json(Some("llama3"))
        );
    }

    /// Tiny byte-level BPE over the digit "9" with merges 9→99→999→9999,
    /// so the only thing that changes the output token ids is how the
    /// family's pre-tokenizer regex GROUPS digits.
    fn tiny_digit_bpe(pre: Option<&str>) -> HfTokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, t) in ["9", "99", "999", "9999"].iter().enumerate() {
            vocab.insert((*t).to_string(), json!(i));
        }
        let tj = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": bpe_pretokenizer_json(pre),
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": [["9", "9"], ["99", "9"], ["999", "9"]],
            }
        });
        HfTokenizer::from_bytes(serde_json::to_vec(&tj).unwrap()).expect("tiny digit BPE loads")
    }

    #[test]
    fn pretokenizer_digit_grouping_matches_family() {
        // Vocab ids: "9"=0, "99"=1, "999"=2, "9999"=3. Merges (by rank):
        // 9+9→99, 99+9→999, 999+9→9999. Rank-based greedy BPE collapses a
        // run of nines within ONE pre-token left-to-right by rank, so the
        // family's digit GROUPING is what changes the ids.
        //
        // DEFAULT / gpt-2: GPT-2 `\p{N}+` → one pre-token "9999". Greedy BPE
        // merges the two rank-0 9+9 pairs first → ["99","99"] = [1, 1].
        assert_eq!(
            tiny_digit_bpe(None)
                .encode("9999", false)
                .unwrap()
                .get_ids(),
            &[1, 1]
        );
        assert_eq!(
            tiny_digit_bpe(Some("gpt-2"))
                .encode("9999", false)
                .unwrap()
                .get_ids(),
            &[1, 1]
        );
        // Llama-3 `\p{N}{1,3}` → "999" + "9" (greedy groups of ≤3) → [2, 0].
        assert_eq!(
            tiny_digit_bpe(Some("llama3"))
                .encode("9999", false)
                .unwrap()
                .get_ids(),
            &[2, 0]
        );
        // Qwen2 `\p{N}` → every digit split → four separate "9" tokens.
        assert_eq!(
            tiny_digit_bpe(Some("qwen2"))
                .encode("9999", false)
                .unwrap()
                .get_ids(),
            &[0, 0, 0, 0]
        );
    }

    /// M3-tail: each newly-wired `tokenizer.ggml.pre` family emits the EXACT
    /// multi-stage pre-tokenizer its public HF `tokenizer.json` defines
    /// (verbatim Split/Digits stages + a terminal ByteLevel). Anchors the
    /// clean-room reproduction — a drift in any stage, regex, or the
    /// ByteLevel `use_regex` flag trips here.
    #[test]
    fn m3_tail_families_emit_expected_pretokenizer_stages() {
        let stages = |pre: &str| -> Vec<Value> {
            let pt = bpe_pretokenizer_json(Some(pre));
            assert_eq!(pt["type"], json!("Sequence"), "{pre} must be a Sequence");
            pt["pretokenizers"].as_array().unwrap().clone()
        };

        // deepseek-coder: [\r\n] | ws?\p{L}+ | ws?\p{P}+ | CJK, then individual
        // Digits, then a ByteLevel that must NOT re-split (use_regex:false).
        let c = stages("deepseek-coder");
        assert_eq!(c.len(), 6);
        assert_eq!(c[0]["type"], json!("Split"));
        assert_eq!(c[0]["behavior"], json!("Isolated"));
        assert_eq!(c[0]["pattern"]["Regex"], json!(RE_DEEPSEEK_NEWLINE));
        assert_eq!(c[1]["pattern"]["Regex"], json!(RE_DEEPSEEK_LETTERS));
        assert_eq!(c[2]["pattern"]["Regex"], json!(RE_DEEPSEEK_PUNCT));
        assert_eq!(c[3]["pattern"]["Regex"], json!(RE_DEEPSEEK_CJK));
        assert_eq!(c[4]["type"], json!("Digits"));
        assert_eq!(c[4]["individual_digits"], json!(true));
        assert_eq!(c[5]["type"], json!("ByteLevel"));
        assert_eq!(c[5]["use_regex"], json!(false));

        // deepseek-llm: 7 stages — adds the explicit cased-letter + fullwidth-
        // punct classes and a trailing-whitespace split; shares the CJK class.
        let l = stages("deepseek-llm");
        assert_eq!(l.len(), 7);
        assert_eq!(l[0]["pattern"]["Regex"], json!(RE_DEEPSEEK_NEWLINE));
        assert_eq!(l[1]["pattern"]["Regex"], json!(RE_DEEPSEEK_LLM_LETTERS));
        assert_eq!(l[2]["pattern"]["Regex"], json!(RE_DEEPSEEK_LLM_PUNCT));
        assert_eq!(l[3]["pattern"]["Regex"], json!(RE_DEEPSEEK_TRAILING_WS));
        assert_eq!(l[4]["pattern"]["Regex"], json!(RE_DEEPSEEK_CJK));
        assert_eq!(l[5]["type"], json!("Digits"));
        assert_eq!(l[6]["use_regex"], json!(false));

        // deepseek-v3: digits(1-3) | CJK | GPT-4-style main, then ByteLevel —
        // and crucially NO separate Digits stage (digits are the first Split).
        let v = stages("deepseek-v3");
        assert_eq!(v.len(), 4);
        assert_eq!(v[0]["pattern"]["Regex"], json!(RE_DEEPSEEK_V3_DIGITS));
        assert_eq!(v[1]["pattern"]["Regex"], json!(RE_DEEPSEEK_V3_CJK));
        assert_eq!(v[2]["pattern"]["Regex"], json!(RE_DEEPSEEK_V3_MAIN));
        assert_eq!(v[3]["type"], json!("ByteLevel"));
        assert_eq!(v[3]["use_regex"], json!(false));
        assert!(v.iter().all(|s| s["type"] != json!("Digits")));

        // tekken: a single Split, then a ByteLevel that must not re-split.
        let t = stages("tekken");
        assert_eq!(t.len(), 2);
        assert_eq!(t[0]["pattern"]["Regex"], json!(RE_TEKKEN));
        assert_eq!(t[1]["use_regex"], json!(false));

        // command-r / starcoder / starcoder2: individual Digits, then a GPT-2
        // ByteLevel that DOES re-split (use_regex:true) — their whole
        // tokenizer.json pre-tokenizer.
        for fam in ["command-r", "starcoder", "starcoder2"] {
            let s = stages(fam);
            assert_eq!(s.len(), 2, "{fam}");
            assert_eq!(s[0]["type"], json!("Digits"), "{fam}");
            assert_eq!(s[0]["individual_digits"], json!(true), "{fam}");
            assert_eq!(s[1]["type"], json!("ByteLevel"), "{fam}");
            assert_eq!(s[1]["use_regex"], json!(true), "{fam}");
        }
        assert_eq!(
            bpe_pretokenizer_json(Some("starcoder")),
            bpe_pretokenizer_json(Some("starcoder2"))
        );
    }

    /// M3-tail: the newly-wired families group digits exactly as their
    /// tokenizer.json dictates — which also proves every new family's full
    /// pre-tokenizer (incl. deepseek-llm's 223-char supplementary-plane letter
    /// class) actually COMPILES under the `tokenizers` onig engine: a
    /// malformed regex would fail the load inside `tiny_digit_bpe`.
    #[test]
    fn m3_tail_pretokenizer_digit_grouping() {
        // deepseek-coder/llm + command-r + starcoder (Digits stage) and tekken
        // (`\p{N}`, one digit at a time) all split every digit → four "9"s.
        for fam in [
            "deepseek-coder",
            "deepseek-llm",
            "command-r",
            "starcoder",
            "tekken",
        ] {
            let enc = tiny_digit_bpe(Some(fam)).encode("9999", false).unwrap();
            assert_eq!(enc.get_ids(), &[0, 0, 0, 0], "{fam}");
        }
        // DeepSeek-V3 groups digits 1-3 (`\p{N}{1,3}`, like Llama-3) → "999" + "9".
        let enc = tiny_digit_bpe(Some("deepseek-v3"))
            .encode("9999", false)
            .unwrap();
        assert_eq!(enc.get_ids(), &[2, 0]);
    }

    #[test]
    fn spm_add_space_prefix_controls_leading_metaspace() {
        // Vocab: <unk>(0), ▁(1), ▁hi(2), hi(3). Scores make the whole-word
        // piece win in each case.
        let tokens: Vec<String> = vec![
            "<unk>".into(),
            "\u{2581}".into(),
            "\u{2581}hi".into(),
            "hi".into(),
            "h".into(),
            "i".into(),
        ];
        let types: Vec<i32> = vec![2, 1, 1, 1, 1, 1];
        let scores: Vec<f32> = vec![0.0, -5.0, 0.0, 0.0, -6.0, -7.0];

        // add_space_prefix = true (default): a leading ▁ is prepended, so
        // "hi" encodes as the "▁hi" piece (id 2).
        let tok_true = build_spm_from_parts(
            &tokens,
            &scores,
            &Some(types.clone()),
            None,
            None,
            None,
            Some(0),
            true,
        )
        .unwrap();
        assert_eq!(tok_true.encode("hi", false).unwrap().get_ids(), &[2]);

        // add_space_prefix = false: no leading ▁, so "hi" encodes as the
        // bare "hi" piece (id 3).
        let tok_false = build_spm_from_parts(
            &tokens,
            &scores,
            &Some(types),
            None,
            None,
            None,
            Some(0),
            false,
        )
        .unwrap();
        assert_eq!(tok_false.encode("hi", false).unwrap().get_ids(), &[3]);
    }

    /// `tojson` writes what HF's chat-template environment (Python `json.dumps`,
    /// `ensure_ascii=False`) writes, and takes its keyword arguments.
    #[test]
    fn tojson_matches_python_json_dumps() {
        let render = |tpl: &str, v: serde_json::Value| -> String {
            let env = build_chat_env(tpl).unwrap();
            env.get_template("chat")
                .unwrap()
                .render(minijinja::context! { v => minijinja::Value::from_serialize(&v) })
                .unwrap()
        };
        let v = serde_json::json!({"p": {"a": 1, "b": [1, 2.5, "x\n\"\u{e9}"], "c": null, "d": true}, "e": 1.0, "s": 0.00001});
        let out = render("{{ v | tojson }}", v);
        assert!(
            out.contains(
                "\"p\": {\"a\": 1, \"b\": [1, 2.5, \"x\\n\\\"\u{e9}\"], \"c\": null, \"d\": true}"
            ),
            "{out}"
        );
        assert!(
            out.contains("\"e\": 1.0") && out.contains("\"s\": 1e-05"),
            "{out}"
        );
        // GLM's templates: `tojson(ensure_ascii=False)`.
        assert_eq!(
            render(
                "{{ v | tojson(ensure_ascii=False) }}",
                serde_json::json!("\u{e9}")
            ),
            "\"\u{e9}\""
        );
        assert_eq!(
            render(
                "{{ v | tojson(ensure_ascii=True) }}",
                serde_json::json!("\u{e9}\u{1F600}")
            ),
            "\"\\u00e9\\ud83d\\ude00\""
        );
        assert_eq!(
            render(
                "{{ v | tojson(indent=2) }}",
                serde_json::json!({"a": [1, 2], "b": {}})
            ),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}"
        );
        assert_eq!(render("{{ v | tojson(2) }}", serde_json::json!([])), "[]");
        assert_eq!(
            render(
                "{{ v | tojson(separators=(',', ':')) }}",
                serde_json::json!({"a": [1, 2]})
            ),
            "{\"a\":[1,2]}"
        );
        assert_eq!(
            render(
                "{{ v | tojson(sort_keys=true) }}",
                serde_json::json!({"b": 1, "a": 2})
            ),
            "{\"a\": 2, \"b\": 1}"
        );
    }

    /// `strftime_now` formats as Python's `strftime` does (values from Python's datetime in
    /// UTC), and a template calling it renders — Granite 3.x's does, unguarded.
    #[test]
    fn strftime_now_formats_as_python() {
        let full = "%Y-%m-%d %j %A %a %B %b %H:%M:%S %I %p %y";
        for (secs, want) in [
            (
                0,
                "1970-01-01 001 Thursday Thu January Jan 00:00:00 12 AM 70",
            ),
            (
                -1,
                "1969-12-31 365 Wednesday Wed December Dec 23:59:59 11 PM 69",
            ),
            (
                951_782_400,
                "2000-02-29 060 Tuesday Tue February Feb 00:00:00 12 AM 00",
            ),
            (
                1_796_953_039,
                "2026-12-11 345 Friday Fri December Dec 01:37:19 01 AM 26",
            ),
            (
                4_102_531_199,
                "2100-01-01 001 Friday Fri January Jan 23:59:59 11 PM 00",
            ),
        ] {
            assert_eq!(strftime_utc(secs, full), want, "{secs}");
        }
        assert_eq!(strftime_utc(951_782_400, "%B %d, %Y"), "February 29, 2000");
        assert_eq!(strftime_utc(0, "%d %b %Y"), "01 Jan 1970");
        assert_eq!(strftime_utc(0, "%-d/%-m %e %% %Q"), "1/1  1 % %Q");
        let tpl = "{%- if strftime_now is defined %}{{ strftime_now('%Y') }}{% endif %}";
        let out = render_chat_template(tpl, &[], false).unwrap();
        assert!(
            out.len() == 4 && out.bytes().all(|b| b.is_ascii_digit()),
            "{out:?}"
        );
    }

    #[test]
    fn chat_template_renders_chatml() {
        let template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}";
        let out = render_chat_template(
            template,
            &[
                ChatMessage {
                    role: "system",
                    content: "you are helpful",
                },
                ChatMessage {
                    role: "user",
                    content: "hi",
                },
            ],
            true,
        )
        .unwrap();
        assert!(out.contains("<|im_start|>system\nyou are helpful<|im_end|>"));
        assert!(out.contains("<|im_start|>user\nhi<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }

    /// `chat_template_kwargs` reach the template as globals (Qwen3's `enable_thinking`
    /// primer), an absent kwarg is undefined as before, and a kwarg named like one of
    /// the render's own variables does not replace it.
    #[test]
    fn chat_template_kwargs_are_template_globals() {
        let template = "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}\
            {% if add_generation_prompt %}<a>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}";
        let msgs = [json!({"role": "user", "content": "hi"})];
        let render = |kw: Option<&TemplateKwargs>| {
            render_chat_template_full(template, &msgs, true, None, None, None, kw).unwrap()
        };
        assert_eq!(render(None), "[user:hi]<a>");
        let mut kw = TemplateKwargs::new();
        kw.insert("enable_thinking".into(), json!(false));
        assert_eq!(render(Some(&kw)), "[user:hi]<a><think>\n\n</think>\n\n");
        kw.insert("enable_thinking".into(), json!(true));
        kw.insert("messages".into(), json!([{"role": "x", "content": "y"}]));
        kw.insert("add_generation_prompt".into(), json!(false));
        assert_eq!(render(Some(&kw)), "[user:hi]<a>");
        assert_eq!(
            reasoning::prompt_opened_reasoning(&render(None)),
            None,
            "an empty primer does not open a span"
        );
    }

    /// Regression for the Qwen3.6 family (and most modern HF templates):
    /// real Jinja2 inherits Python's string/dict methods, so templates
    /// freely call `.startswith()`, `.strip()`, `.split()`, `.get()`.
    /// Without the pycompat unknown-method callback, minijinja fails
    /// with `unknown method: string has no method named startswith`
    /// — which 500'd every chat request against the Qwen3.6 GGUF's
    /// embedded template (its line 81 calls `startswith`).
    #[test]
    fn chat_template_supports_python_string_methods() {
        let template = "{% for message in messages %}\
{% if message['content'].startswith('sys:') %}\
[SYS]{{ message['content'].split(':')[1].strip() }}[/SYS]\
{% elif message['content'].endswith('!') %}\
[BANG]{{ message['content'].rstrip('!').upper() }}\
{% else %}{{ message['content'] }}{% endif %}\
{% endfor %}";
        let out = render_chat_template(
            template,
            &[
                ChatMessage {
                    role: "system",
                    content: "sys:  be helpful  ",
                },
                ChatMessage {
                    role: "user",
                    content: "hello!",
                },
                ChatMessage {
                    role: "user",
                    content: "plain",
                },
            ],
            false,
        )
        .expect("python string methods must render via pycompat");
        assert!(out.contains("[SYS]be helpful[/SYS]"), "got: {out}");
        assert!(out.contains("[BANG]HELLO"), "got: {out}");
        assert!(out.contains("plain"), "got: {out}");
    }

    /// Regression for the TinyLlama / Llama-2-Chat family: templates that
    /// reference `bos_token` and `eos_token` and that branch on a
    /// possibly-undefined `system_message`. Without the BOS/EOS context
    /// plumbing AND the lenient-undefined env setting, this template fails
    /// with "tried to use + operator on unsupported types string and
    /// undefined" the moment the caller omits a system message.
    #[test]
    fn chat_template_handles_bos_eos_and_missing_system() {
        let template = "{% if messages[0]['role'] == 'system' %}\
{% set system_message = messages[0]['content'] %}{% set loop_messages = messages[1:] %}\
{% else %}{% set system_message = false %}{% set loop_messages = messages %}{% endif %}\
{% for message in loop_messages %}\
{% if loop.index0 == 0 and system_message != false %}\
{% set content = '<<SYS>>\n' + system_message + '\n<</SYS>>\n\n' + message['content'] %}\
{% else %}{% set content = message['content'] %}{% endif %}\
{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content + ' [/INST]' }}\
{% elif message['role'] == 'assistant' %}{{ ' ' + content + ' ' + eos_token }}\
{% endif %}{% endfor %}";

        // No system message + BOS/EOS supplied → must succeed and include BOS.
        let out = render_chat_template_with_specials(
            template,
            &[ChatMessage {
                role: "user",
                content: "hi",
            }],
            false,
            None,
            Some("<s>"),
            Some("</s>"),
        )
        .expect("must render without panicking on missing system");
        assert!(out.contains("<s>[INST] hi [/INST]"), "got: {out}");

        // No system message + BOS/EOS *unset* → must still render (empty
        // placeholders). Lenient-undefined makes `'' + ''` succeed.
        let out2 = render_chat_template(
            template,
            &[ChatMessage {
                role: "user",
                content: "hi",
            }],
            false,
        )
        .expect("must render without BOS/EOS too");
        assert!(out2.contains("[INST] hi [/INST]"));

        // With a system message: the system_message branch fires.
        let out3 = render_chat_template_with_specials(
            template,
            &[
                ChatMessage {
                    role: "system",
                    content: "be terse",
                },
                ChatMessage {
                    role: "user",
                    content: "hi",
                },
            ],
            false,
            None,
            Some("<s>"),
            Some("</s>"),
        )
        .unwrap();
        assert!(out3.contains("<<SYS>>"));
        assert!(out3.contains("be terse"));
        assert!(out3.contains("<s>[INST] <<SYS>>"));
    }

    #[test]
    fn split_at_special_tokens_chatml_layout() {
        let text =
            "<|im_start|>system\nyou are helpful<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n";
        let segs = split_at_special_tokens(text);
        // Four `<|` markers → four segments. Each segment carries one special token + its content.
        assert_eq!(segs.len(), 4);
        assert!(segs[0].starts_with("<|im_start|>system"));
        assert!(segs[1].starts_with("<|im_end|>"));
        assert!(segs[2].starts_with("<|im_start|>user"));
        assert!(segs[3].starts_with("<|im_end|>"));
        // Concat must reproduce the input exactly.
        assert_eq!(segs.concat(), text);
    }

    #[test]
    fn split_at_special_tokens_no_specials_returns_single_segment() {
        let text = "plain text with no special markers";
        let segs = split_at_special_tokens(text);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0], text);
    }

    #[test]
    fn split_at_special_tokens_empty_returns_empty() {
        assert!(split_at_special_tokens("").is_empty());
    }

    #[test]
    fn split_at_special_tokens_prefix_before_first_marker_is_kept() {
        let text = "BOS<|im_start|>user\nhi<|im_end|>";
        let segs = split_at_special_tokens(text);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0], "BOS");
        assert!(segs[1].starts_with("<|im_start|>"));
        assert!(segs[2].starts_with("<|im_end|>"));
        assert_eq!(segs.concat(), text);
    }

    /// SentencePiece-BPE scores are minus each piece's merge rank: Gemma 3 stores
    /// `▁t` -0, `he` -5, `▁the` -12. Encoding must MERGE by rank (`▁t`, then `he`,
    /// then `▁the`) — a Viterbi over the same scores maximizes their sum and stops at
    /// `▁t` + `he`.
    #[test]
    fn spm_merges_by_rank_not_score_sum() {
        let tokens: Vec<String> = [
            "<unk>",
            "\u{2581}",
            "t",
            "h",
            "e",
            "\u{2581}t",
            "he",
            "\u{2581}the",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let types: Vec<i32> = vec![2, 1, 1, 1, 1, 1, 1, 1];
        let scores: Vec<f32> = vec![0.0, -20.0, -21.0, -22.0, -23.0, -0.0, -5.0, -12.0];
        let tok = build_spm_from_parts(
            &tokens,
            &scores,
            &Some(types),
            None,
            None,
            None,
            Some(0),
            true,
        )
        .expect("build spm");
        assert_eq!(tok.encode("the", false).unwrap().get_ids(), &[7]);
        assert_eq!(tok.encode("the the", false).unwrap().get_ids(), &[7, 7]);
    }

    /// SPM byte fallback: a vocab that carries the 256 `<0xNN>`
    /// byte tokens (token_type == 6) must encode an out-of-vocab
    /// character as its raw UTF-8 bytes and reassemble it on decode.
    /// Without `byte_fallback: true` + the ByteFallback decoder step the
    /// char would collapse to `<unk>` and the round trip would be lossy.
    #[test]
    fn spm_byte_fallback_round_trips_rare_char() {
        // Vocab: <unk>, ▁, then all 256 <0xNN> byte tokens (type 6).
        let mut tokens: Vec<String> = vec!["<unk>".into(), "\u{2581}".into()];
        let mut types: Vec<i32> = vec![2, 1];
        let mut scores: Vec<f32> = vec![0.0, -1.0];
        for b in 0u16..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(-10.0);
        }
        let unk_id = 0u32;
        let tok = build_spm_from_parts(
            &tokens,
            &scores,
            &Some(types),
            None,
            None,
            None,
            Some(unk_id),
            true,
        )
        .expect("build spm with byte fallback");

        // "€" (U+20AC) is not a vocab piece → must byte-fall-back to
        // <0xE2><0x82><0xAC> and decode back to "€".
        let enc = tok.encode("€", false).expect("encode");
        let ids = enc.get_ids();
        assert!(
            !ids.contains(&unk_id),
            "byte fallback must avoid <unk>; got ids {ids:?}",
        );
        let decoded = tok.decode(ids, false).expect("decode");
        assert_eq!(decoded, "€", "round trip through byte fallback");
    }

    /// Gating check: a vocab with no byte tokens must NOT enable
    /// byte fallback, and the plain Metaspace decoder still round-trips
    /// in-vocab text.
    #[test]
    fn spm_without_byte_tokens_round_trips_ascii() {
        let tokens: Vec<String> = vec![
            "<unk>".into(),
            "\u{2581}".into(),
            "\u{2581}hi".into(),
            "hi".into(),
            "h".into(),
            "i".into(),
        ];
        let types: Vec<i32> = vec![2, 1, 1, 1, 1, 1];
        let scores: Vec<f32> = vec![0.0, -1.0, -0.5, -0.6, -2.0, -3.0];
        let tok = build_spm_from_parts(
            &tokens,
            &scores,
            &Some(types),
            None,
            None,
            None,
            Some(0),
            true,
        )
        .expect("build spm without byte fallback");
        let enc = tok.encode("hi", false).expect("encode");
        let decoded = tok.decode(enc.get_ids(), false).expect("decode");
        assert_eq!(decoded, "hi");
    }

    /// FIX B: `eog_token_ids` resolves EVERY end-of-turn / EOS control token
    /// the model carries (not just the one configured `eos_token_id`), and
    /// never returns an id for a content-bearing token. Here the vocab carries
    /// the ChatML pair `<|im_end|>` + `<|endoftext|>` (Qwen3's two terminals),
    /// so both resolve; the plain word "hi" does not.
    #[test]
    fn eog_token_ids_resolves_all_end_of_turn_tokens() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("hi".to_string(), json!(0));
        vocab.insert("<|im_end|>".to_string(), json!(1));
        vocab.insert("<|endoftext|>".to_string(), json!(2));
        let tj = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            // The two terminals are registered as special added tokens, as a
            // GGUF→tokenizer build marks CONTROL (type 3) tokens.
            "added_tokens": [
                {"id": 1, "content": "<|im_end|>", "special": true,
                 "single_word": false, "lstrip": false, "rstrip": false,
                 "normalized": false},
                {"id": 2, "content": "<|endoftext|>", "special": true,
                 "single_word": false, "lstrip": false, "rstrip": false,
                 "normalized": false},
            ],
            "normalizer": null,
            "pre_tokenizer": bpe_pretokenizer_json(None),
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false,
                      "ignore_merges": false, "vocab": vocab, "merges": []}
        });
        let inner =
            HfTokenizer::from_bytes(serde_json::to_vec(&tj).unwrap()).expect("eog BPE loads");
        let tok = Tokenizer {
            inner,
            bos_token_id: None,
            // GGUF recorded only ONE of the two terminals as the EOS.
            eos_token_id: Some(1),
            add_bos: false,
            add_eos: false,
            chat_template: None,
            byte_level_streaming: true,
            extra_eog: Vec::new(),
        };

        let mut eog = tok.eog_token_ids();
        eog.sort_unstable();
        assert_eq!(eog, vec![1, 2], "both ChatML terminals must resolve");
        assert!(
            !eog.contains(&0),
            "a content-bearing token must never be an EOG stop"
        );

        // And the visible detok drops them (skip_special_tokens = true), so
        // stopping on either never leaks its literal form into the output.
        assert_eq!(tok.decode(&[1], true).unwrap(), "");
        assert_eq!(tok.decode(&[2], true).unwrap(), "");
    }
    /// `tokenizer.ggml.add_bos_token` is honored by `encode(_, true)` — BOS first —
    /// and never doubled when the text already renders it (a chat template's
    /// `bos_token`); `encode(_, false)` and a tokenizer without the flag add nothing.
    #[test]
    fn encode_prepends_bos_once_when_the_model_asks() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("h".to_string(), json!(0));
        vocab.insert("<|begin_of_text|>".to_string(), json!(1));
        let tj = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<|begin_of_text|>", "special": true,
                 "single_word": false, "lstrip": false, "rstrip": false,
                 "normalized": false},
            ],
            "normalizer": null,
            "pre_tokenizer": bpe_pretokenizer_json(None),
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false,
                      "ignore_merges": false, "vocab": vocab, "merges": []}
        });
        let mk = |add_bos| Tokenizer {
            inner: HfTokenizer::from_bytes(serde_json::to_vec(&tj).unwrap()).expect("BPE loads"),
            bos_token_id: Some(1),
            eos_token_id: None,
            add_bos,
            add_eos: false,
            chat_template: None,
            byte_level_streaming: true,
            extra_eog: Vec::new(),
        };
        let tok = mk(true);
        assert_eq!(tok.encode("h", true).unwrap(), vec![1, 0]);
        assert_eq!(tok.encode("h", false).unwrap(), vec![0]);
        assert_eq!(tok.encode("<|begin_of_text|>h", true).unwrap(), vec![1, 0]);
        let streamed = tok
            .encode_streaming("h<|begin_of_text|>h", true)
            .unwrap()
            .collect_into_vec()
            .unwrap();
        assert_eq!(
            streamed,
            vec![1, 0, 1, 0],
            "BOS only before the first segment"
        );
        assert_eq!(mk(false).encode("h", true).unwrap(), vec![0]);
    }
    #[test]
    fn add_bos_default_follows_the_tokenizer_family() {
        assert!(default_add_bos("llama", None));
        assert!(default_add_bos("gpt2", Some("llama-bpe")));
        assert!(!default_add_bos("gpt2", Some("qwen2")));
        assert!(!default_add_bos("gpt2", None));
        assert!(!default_add_bos("bert", None));
    }
}
