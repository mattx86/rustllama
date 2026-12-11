//! The directory's tokenizer as GGUF metadata.
//!
//! The whole `tokenizer.json` rides along as `tokenizer.huggingface.json` (the GGUF
//! spec's key for it): the tokenizer crate builds the HF tokenizer from it as written —
//! normalizer, pre-tokenizer, merges, added tokens — rather than from a vocabulary
//! re-assembled under a guessed pre-tokenizer family. The `tokenizer.ggml.*` keys are
//! written too (tokens, token types, merges / scores, special ids, BOS / EOS flags, chat
//! template) for every reader that looks at the vocabulary alone.

use std::collections::HashMap;
use std::path::Path;

use serde::de::{Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::Value;

use crate::MetadataValue;

use super::{err, MlxResult};

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// A special token in `tokenizer_config.json`: a string, or `{"content": ...}`.
fn token_str(v: Option<&Value>) -> Option<String> {
    let v = v?;
    v.as_str()
        .map(str::to_string)
        .or_else(|| v.get("content")?.as_str().map(str::to_string))
}

fn first_id(v: Option<&Value>) -> Option<u32> {
    let v = v?;
    v.as_u64()
        .or_else(|| v.as_array()?.first()?.as_u64())
        .map(|x| x as u32)
}

/// The chat template: `tokenizer_config.json`'s (a string, or a list of named templates —
/// the `default` one), else `chat_template.jinja`, else `chat_template.json`.
fn chat_template(dir: &Path, tc: Option<&Value>) -> Option<String> {
    if let Some(t) = tc.and_then(|tc| tc.get("chat_template")) {
        if let Some(s) = t.as_str() {
            return Some(s.to_string());
        }
        if let Some(list) = t.as_array() {
            let named = |n: &str| {
                list.iter().find_map(|e| {
                    (e.get("name")?.as_str()? == n)
                        .then(|| e.get("template")?.as_str().map(str::to_string))
                        .flatten()
                })
            };
            if let Some(s) = named("default").or_else(|| {
                list.first()
                    .and_then(|e| e.get("template")?.as_str().map(str::to_string))
            }) {
                return Some(s);
            }
        }
    }
    if let Ok(s) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
        return Some(s);
    }
    read_json(&dir.join("chat_template.json"))
        .and_then(|v| v.get("chat_template")?.as_str().map(str::to_string))
}

/// The parts of `tokenizer.json` read here, deserialized straight into what the metadata
/// keeps (the vocabulary's pieces, the merges as `"a b"`). A `serde_json::Value` of the
/// whole file — a tree node for every piece and merge — was several times the file's
/// size, built and dropped on every open of the directory (peeks included).
#[derive(Deserialize, Default)]
#[serde(default)]
struct TokJson {
    model: TokModel,
    added_tokens: Vec<Added>,
    post_processor: Value,
    pre_tokenizer: Value,
    decoder: Value,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct TokModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    vocab: Vocab,
    merges: Option<Vec<Merge>>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Added {
    id: Option<u64>,
    content: Option<String>,
    special: Option<bool>,
}

/// `model.vocab`: `{piece: id}` (BPE, WordPiece) or `[[piece, score], ...]` (Unigram).
#[derive(Default)]
struct Vocab {
    pieces: Vec<(u32, String)>,
    scores: Vec<(u32, f32)>,
}

impl<'de> Deserialize<'de> for Vocab {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vocab;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("{piece: id} or [[piece, score], ...]")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Vocab, A::Error> {
                let mut v = Vocab::default();
                while let Some((piece, id)) = m.next_entry::<String, u64>()? {
                    v.pieces.push((id as u32, piece));
                }
                Ok(v)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Vocab, A::Error> {
                let mut v = Vocab::default();
                let mut i = 0u32;
                while let Some((piece, score)) = s.next_element::<(String, f64)>()? {
                    v.pieces.push((i, piece));
                    v.scores.push((i, score as f32));
                    i += 1;
                }
                Ok(v)
            }
            fn visit_unit<E>(self) -> Result<Vocab, E> {
                Ok(Vocab::default())
            }
        }
        d.deserialize_any(V)
    }
}

/// One merge, `"a b"` or `["a", "b"]`, as the `"a b"` the GGUF key holds (`None`: any
/// other shape).
struct Merge(Option<String>);

impl<'de> Deserialize<'de> for Merge {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Merge;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"a b\" or [\"a\", \"b\"]")
            }
            fn visit_str<E>(self, s: &str) -> Result<Merge, E> {
                Ok(Merge(Some(s.to_string())))
            }
            fn visit_string<E>(self, s: String) -> Result<Merge, E> {
                Ok(Merge(Some(s)))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Merge, A::Error> {
                let a = s.next_element::<std::borrow::Cow<str>>()?;
                let b = s.next_element::<std::borrow::Cow<str>>()?;
                let mut extra = false;
                while s.next_element::<IgnoredAny>()?.is_some() {
                    extra = true;
                }
                Ok(Merge(match (a, b) {
                    (Some(a), Some(b)) if !extra => Some(format!("{a} {b}")),
                    _ => None,
                }))
            }
            fn visit_unit<E>(self) -> Result<Merge, E> {
                Ok(Merge(None))
            }
        }
        d.deserialize_any(V)
    }
}

pub(crate) fn metadata(
    dir: &Path,
    root: &Value,
    vocab_size: usize,
) -> MlxResult<Vec<(String, MetadataValue)>> {
    let tj_path = dir.join("tokenizer.json");
    let tj_text = std::fs::read_to_string(&tj_path).map_err(|e| {
        err(
            &tj_path,
            format!("read: {e} (a tokenizer.json is required)"),
        )
    })?;
    let tj: TokJson =
        serde_json::from_str(&tj_text).map_err(|e| err(&tj_path, format!("json: {e}")))?;
    let tc = read_json(&dir.join("tokenizer_config.json"));
    let gen = read_json(&dir.join("generation_config.json"));
    let TokJson {
        model,
        added_tokens,
        post_processor,
        pre_tokenizer,
        decoder,
    } = tj;
    let TokModel {
        kind,
        vocab: Vocab {
            pieces: vocab_pieces,
            scores,
        },
        merges,
    } = model;
    let kind = kind.unwrap_or_else(|| "BPE".into());

    // id -> piece (the added tokens over the vocabulary's), and which are special.
    let max_id = vocab_pieces
        .iter()
        .map(|(i, _)| *i as usize + 1)
        .chain(
            added_tokens
                .iter()
                .filter_map(|t| t.id.map(|i| i as usize + 1)),
        )
        .max()
        .unwrap_or(0);
    let n = vocab_size.max(max_id);
    let mut pieces: Vec<Option<String>> = vec![None; n];
    for (i, p) in vocab_pieces {
        pieces[i as usize] = Some(p);
    }
    let mut special: HashMap<u32, bool> = HashMap::new();
    for t in added_tokens {
        if let (Some(id), Some(c)) = (t.id, t.content) {
            pieces[id as usize] = Some(c);
            special.insert(id as u32, t.special.unwrap_or(false));
        }
    }
    let by_piece: HashMap<&str, u32> = pieces
        .iter()
        .enumerate()
        .filter_map(|(i, p)| Some((p.as_deref()?, i as u32)))
        .collect();

    let tc_ref = tc.as_ref();
    let id_of = |key: &str| -> Option<u32> {
        token_str(tc_ref.and_then(|tc| tc.get(key))).and_then(|s| by_piece.get(s.as_str()).copied())
    };
    let cfg_id = |key: &str| {
        first_id(gen.as_ref().and_then(|g| g.get(key))).or_else(|| first_id(root.get(key)))
    };
    let bos = id_of("bos_token").or_else(|| cfg_id("bos_token_id"));
    let eos = id_of("eos_token").or_else(|| cfg_id("eos_token_id"));
    let pad = id_of("pad_token").or_else(|| cfg_id("pad_token_id"));
    let unk = id_of("unk_token");

    // BOS: the config's flag, else whether the tokenizer's own post-processor starts a
    // sequence with it (Llama 3's template does — inside a `Sequence` of processors,
    // after its ByteLevel one; the tokenizer crate drops the post-processor and adds BOS
    // itself from this flag).
    let pp = Some(&post_processor).filter(|v| !v.is_null());
    let template = pp
        .and_then(|pp| pp.get("processors"))
        .and_then(|ps| ps.as_array())
        .and_then(|ps| {
            ps.iter()
                .find(|p| p.get("type").and_then(|t| t.as_str()) == Some("TemplateProcessing"))
        })
        .or(pp);
    let pp_bos = bos.is_some_and(|b| {
        template
            .and_then(|pp| pp.get("single"))
            .and_then(|s| s.as_array())
            .and_then(|s| s.first())
            .and_then(|f| f.get("SpecialToken"))
            .and_then(|st| st.get("id"))
            .and_then(|id| id.as_str())
            .and_then(|s| by_piece.get(s))
            == Some(&b)
    });
    drop(by_piece);
    let add_bos = tc_ref
        .and_then(|tc| tc.get("add_bos_token"))
        .and_then(|v| v.as_bool())
        .unwrap_or(pp_bos);
    let add_eos = tc_ref
        .and_then(|tc| tc.get("add_eos_token"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let byte_level = |v: &Value| !v.is_null() && v.to_string().contains("\"ByteLevel\"");
    let ggml_model = match kind.as_str() {
        "BPE" if byte_level(&pre_tokenizer) || byte_level(&decoder) => "gpt2",
        "WordPiece" => "bert",
        _ => "llama",
    };

    let mut types = Vec::with_capacity(n);
    let tokens: Vec<MetadataValue> = pieces
        .into_iter()
        .enumerate()
        .map(|(i, p)| match p {
            Some(p) => {
                types.push(MetadataValue::I32(match special.get(&(i as u32)) {
                    Some(true) => 3,
                    Some(false) => 4,
                    None => 1,
                }));
                MetadataValue::String(p)
            }
            None => {
                types.push(MetadataValue::I32(5));
                MetadataValue::String(format!("[PAD{i}]"))
            }
        })
        .collect();

    let mut out = vec![
        (
            "tokenizer.ggml.model".to_string(),
            MetadataValue::String(ggml_model.into()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            MetadataValue::Array(tokens),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            MetadataValue::Array(types),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            MetadataValue::Bool(add_bos),
        ),
        (
            "tokenizer.ggml.add_eos_token".to_string(),
            MetadataValue::Bool(add_eos),
        ),
        (
            "tokenizer.huggingface.json".to_string(),
            MetadataValue::String(tj_text),
        ),
    ];
    if let Some(merges) = merges {
        let m: Vec<MetadataValue> = merges
            .into_iter()
            .filter_map(|m| m.0.map(MetadataValue::String))
            .collect();
        out.push(("tokenizer.ggml.merges".into(), MetadataValue::Array(m)));
    }
    if !scores.is_empty() {
        let mut s = vec![0f32; n];
        for (i, v) in scores {
            if let Some(x) = s.get_mut(i as usize) {
                *x = v;
            }
        }
        out.push((
            "tokenizer.ggml.scores".into(),
            MetadataValue::Array(s.into_iter().map(MetadataValue::F32).collect()),
        ));
    }
    for (k, v) in [
        ("tokenizer.ggml.bos_token_id", bos),
        ("tokenizer.ggml.eos_token_id", eos),
        ("tokenizer.ggml.padding_token_id", pad),
        ("tokenizer.ggml.unknown_token_id", unk),
    ] {
        if let Some(v) = v {
            out.push((k.into(), MetadataValue::U32(v)));
        }
    }
    if let Some(t) = chat_template(dir, tc_ref) {
        out.push(("tokenizer.chat_template".into(), MetadataValue::String(t)));
    }
    Ok(out)
}
