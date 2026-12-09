//! Text-embedding models behind one interface: the BERT-family encoders ([`BertModel`]) and
//! EmbeddingGemma (`gemma-embedding`: Gemma 3's layers run bidirectionally by [`GenModel`],
//! then the sentence-transformers head — pooling, two dense projections, L2 normalization).

use rustllama_gguf::Gguf;
use rustllama_tensor::Tensor;

use crate::bert_arch::{BertForwardError, BertModel};
use crate::gen_arch::{md_u32, GenModel};

/// A loaded embedding model.
pub enum EmbedModel {
    Bert(BertModel),
    Gemma(GemmaEmbed),
}

impl EmbedModel {
    /// The model `gguf` holds: EmbeddingGemma by its architecture, else BERT.
    pub fn load(gguf: &Gguf) -> Result<Self, String> {
        match gguf.architecture() {
            Some("gemma-embedding") => GemmaEmbed::load(gguf).map(Self::Gemma),
            _ => BertModel::load(gguf)
                .map(Self::Bert)
                .map_err(|e| format!("failed to parse embedding GGUF as BERT: {e}")),
        }
    }

    pub fn arch(&self) -> &str {
        match self {
            Self::Bert(m) => &m.cfg.arch,
            Self::Gemma(m) => &m.model.arch,
        }
    }

    /// The width of the vectors [`Self::forward_embed`] returns.
    pub fn dim(&self) -> usize {
        match self {
            Self::Bert(m) => m.cfg.d_model,
            Self::Gemma(m) => m.dim,
        }
    }

    pub fn n_layers(&self) -> usize {
        match self {
            Self::Bert(m) => m.cfg.n_layers,
            Self::Gemma(m) => m.n_layers,
        }
    }

    /// The embedding of one token sequence (as the tokenizer produced it, special tokens
    /// included), L2-normalized: what OpenAI's `/v1/embeddings` returns and what
    /// sentence-transformers' BGE / E5 heads end with. A BERT encoder's pooled row came
    /// back raw (bge-small-en-v1.5: norm ~9), so a dot product was not the cosine.
    pub fn forward_embed(&self, tokens: &[i32]) -> Result<Vec<f32>, BertForwardError> {
        match self {
            Self::Bert(m) => {
                let mut v = m.forward_embed(tokens)?;
                let n = v
                    .iter()
                    .map(|x| (*x as f64) * (*x as f64))
                    .sum::<f64>()
                    .sqrt();
                if n > 0.0 {
                    let inv = (1.0 / n) as f32;
                    v.iter_mut().for_each(|x| *x *= inv);
                }
                Ok(v)
            }
            Self::Gemma(m) => m.forward_embed(tokens),
        }
    }
}

/// How the token rows become one vector (GGUF `<arch>.pooling_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pooling {
    Mean,
    /// The first token's row.
    Cls,
    /// The last token's row.
    Last,
}

/// EmbeddingGemma: the encoder's normed rows pooled (mean), through sentence-transformers'
/// Dense modules (no bias, identity activation; 768 -> 3072 -> 768 on the 300M model),
/// L2-normalized.
pub struct GemmaEmbed {
    pub model: GenModel,
    /// `(weight, out, in)` in order.
    dense: Vec<(Tensor, usize, usize)>,
    pooling: Pooling,
    dim: usize,
    n_layers: usize,
}

impl GemmaEmbed {
    pub fn load(gguf: &Gguf) -> Result<Self, String> {
        crate::accel::apply_cpu_kernel_verdicts();
        let model = GenModel::load(gguf).map_err(|e| format!("gemma-embedding: {e}"))?;
        if !model.is_encoder() {
            return Err(format!("{}: not an encoder", model.arch));
        }
        let arch = model.arch.clone();
        let key = |s: &str| format!("{arch}.{s}");
        let pooling = match md_u32(gguf, &key("pooling_type")).unwrap_or(1) {
            1 => Pooling::Mean,
            2 => Pooling::Cls,
            3 => Pooling::Last,
            other => return Err(format!("{arch}: pooling_type {other} is not supported")),
        };
        // Sentence-transformers' Dense modules as the converter numbered them (`dense_2`,
        // `dense_3`, after the Transformer and Pooling modules), in order.
        let mut dense = Vec::new();
        let mut dim = model.d_model;
        for i in 2..8 {
            let name = format!("dense_{i}.weight");
            if gguf.tensor(&name).is_none() {
                continue;
            }
            let w = crate::llama_arch::load_weight(gguf, &name).map_err(|e| e.to_string())?;
            let fin = md_u32(gguf, &key(&format!("dense_{i}_feat_in"))).map_or(dim, |v| v as usize);
            let fout = md_u32(gguf, &key(&format!("dense_{i}_feat_out")))
                .map_or_else(|| w.element_count() as usize / fin.max(1), |v| v as usize);
            if fin != dim || w.element_count() as usize != fin * fout {
                return Err(format!(
                    "{arch}: {name} is {} values, not {dim} -> {fout}",
                    w.element_count()
                ));
            }
            dense.push((w, fout, fin));
            dim = fout;
        }
        let n_layers = md_u32(gguf, &key("block_count")).unwrap_or(0) as usize;
        tracing::info!(
            arch = %arch,
            d_model = model.d_model,
            dim,
            dense = dense.len(),
            pooling = ?pooling,
            "embedding encoder loaded"
        );
        Ok(Self {
            model,
            dense,
            pooling,
            dim,
            n_layers,
        })
    }

    pub fn forward_embed(&self, tokens: &[i32]) -> Result<Vec<f32>, BertForwardError> {
        let n = tokens.len();
        if n == 0 {
            return Err(BertForwardError::EmptyInput);
        }
        let max = self.model.ctx_train;
        if n > max {
            return Err(BertForwardError::SequenceTooLong { n, max });
        }
        let vocab = self.model.vocab;
        if let Some(&id) = tokens.iter().find(|&&t| t < 0 || t as usize >= vocab) {
            return Err(BertForwardError::TokenOutOfVocab { id, vocab });
        }
        let d = self.model.d_model;
        let h = self.model.encode(tokens);
        let mut v = match self.pooling {
            Pooling::Cls => h[..d].to_vec(),
            Pooling::Last => h[(n - 1) * d..].to_vec(),
            Pooling::Mean => {
                let mut s = vec![0f64; d];
                for row in h.chunks_exact(d) {
                    s.iter_mut().zip(row).for_each(|(a, b)| *a += *b as f64);
                }
                s.iter().map(|x| (x / n as f64) as f32).collect()
            }
        };
        crate::accel::set_current_layer_idx(0);
        for (w, fout, fin) in &self.dense {
            let mut o = vec![0f32; *fout];
            crate::gen_arch::mm(w, &v, &mut o, *fout, *fin, 1);
            v = o;
        }
        let nrm = v
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt();
        if nrm > 0.0 {
            let inv = (1.0 / nrm) as f32;
            v.iter_mut().for_each(|x| *x *= inv);
        }
        Ok(v)
    }
}
