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

/// The special token a post-processor's single-sequence template starts with: a
/// `TemplateProcessing` itself, or the first one inside a `Sequence` (Llama 3.2's
/// tokenizer.json: `ByteLevel`, then the template that adds `<|begin_of_text|>`).
fn template_first_special(pp: &Value) -> Option<&str> {
    if let Some(procs) = pp.get("processors").and_then(|p| p.as_array()) {
        return procs.iter().find_map(template_first_special);
    }
    pp.get("single")?
        .as_array()?
        .first()?
        .get("SpecialToken")?
        .get("id")?
        .as_str()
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
    let tj: Value =
        serde_json::from_str(&tj_text).map_err(|e| err(&tj_path, format!("json: {e}")))?;
    let tc = read_json(&dir.join("tokenizer_config.json"));
    let gen = read_json(&dir.join("generation_config.json"));
    let null = Value::Null;
    let model = tj.get("model").unwrap_or(&null);
    let kind = model.get("type").and_then(|t| t.as_str()).unwrap_or("BPE");

    // id -> piece, and the pieces' scores (Unigram).
    let mut pieces: HashMap<u32, String> = HashMap::new();
    let mut scores: Vec<(u32, f32)> = Vec::new();
    match model.get("vocab") {
        Some(Value::Object(m)) => {
            for (t, id) in m {
                if let Some(id) = id.as_u64() {
                    pieces.insert(id as u32, t.clone());
                }
            }
        }
        Some(Value::Array(a)) => {
            for (i, e) in a.iter().enumerate() {
                if let Some(t) = e.get(0).and_then(|t| t.as_str()) {
                    pieces.insert(i as u32, t.to_string());
                }
                if let Some(s) = e.get(1).and_then(|s| s.as_f64()) {
                    scores.push((i as u32, s as f32));
                }
            }
        }
        _ => {}
    }
    let mut special: HashMap<u32, bool> = HashMap::new();
    if let Some(added) = tj.get("added_tokens").and_then(|a| a.as_array()) {
        for t in added {
            if let (Some(id), Some(c)) = (
                t.get("id").and_then(|i| i.as_u64()),
                t.get("content").and_then(|c| c.as_str()),
            ) {
                pieces.insert(id as u32, c.to_string());
                special.insert(
                    id as u32,
                    t.get("special").and_then(|s| s.as_bool()).unwrap_or(false),
                );
            }
        }
    }
    let by_piece: HashMap<&str, u32> = pieces.iter().map(|(&i, p)| (p.as_str(), i)).collect();
    let n = vocab_size.max(pieces.keys().map(|&i| i as usize + 1).max().unwrap_or(0));
    let mut tokens = Vec::with_capacity(n);
    let mut types = Vec::with_capacity(n);
    for i in 0..n as u32 {
        match pieces.get(&i) {
            Some(p) => {
                tokens.push(MetadataValue::String(p.clone()));
                types.push(MetadataValue::I32(match special.get(&i) {
                    Some(true) => 3,
                    Some(false) => 4,
                    None => 1,
                }));
            }
            None => {
                tokens.push(MetadataValue::String(format!("[PAD{i}]")));
                types.push(MetadataValue::I32(5));
            }
        }
    }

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
    // sequence with it (Llama 3's template does; the tokenizer crate drops the
    // post-processor and adds BOS itself from this flag).
    let pp_bos = bos.is_some_and(|b| {
        tj.get("post_processor")
            .and_then(template_first_special)
            .and_then(|s| by_piece.get(s))
            == Some(&b)
    });
    let add_bos = tc_ref
        .and_then(|tc| tc.get("add_bos_token"))
        .and_then(|v| v.as_bool())
        .unwrap_or(pp_bos);
    let add_eos = tc_ref
        .and_then(|tc| tc.get("add_eos_token"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let byte_level = |v: Option<&Value>| v.is_some_and(|v| v.to_string().contains("\"ByteLevel\""));
    let ggml_model = match kind {
        "BPE" if byte_level(tj.get("pre_tokenizer")) || byte_level(tj.get("decoder")) => "gpt2",
        "WordPiece" => "bert",
        _ => "llama",
    };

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
    if let Some(merges) = model.get("merges").and_then(|m| m.as_array()) {
        let m: Vec<MetadataValue> = merges
            .iter()
            .filter_map(|e| match e {
                Value::String(s) => Some(s.clone()),
                Value::Array(p) if p.len() == 2 => {
                    Some(format!("{} {}", p[0].as_str()?, p[1].as_str()?))
                }
                _ => None,
            })
            .map(MetadataValue::String)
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
