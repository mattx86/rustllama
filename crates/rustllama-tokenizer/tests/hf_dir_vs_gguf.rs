//! A model directory's tokenizer (its `tokenizer.json`, carried by the virtual GGUF as
//! `tokenizer.huggingface.json`) against the same model's GGUF tokenizer: the same ids
//! for the same text, the same chat prompt, the same decode.
//!
//! Real models only: `RUSTLLAMA_TOK_PAIRS="<model dir>=<gguf>;..."`. A no-op where unset.

use rustllama_gguf::Gguf;
use rustllama_tokenizer::{ChatMessage, Tokenizer};

const TEXTS: &[&str] = &[
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog. 1234567 + 89 = 1234656",
    "  leading spaces,\ttabs\nand\n\nnewlines   ",
    "fn main() { println!(\"{}\", x.iter().map(|v| v * 2).sum::<u32>()); }",
    "Ünïcödé: naïve café — 東京タワー, 北京, 서울; emoji 🙂🚀; math ∑∫√",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<start_of_turn>user\nHi<end_of_turn>\n",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
    "   ",
    "a",
    "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nfor i in range(10):\n    print(fib(i))\n",
];

#[test]
fn directory_tokenizer_matches_the_gguf() {
    let Ok(pairs) = std::env::var("RUSTLLAMA_TOK_PAIRS") else {
        return;
    };
    for pair in pairs.split(';').filter(|p| !p.is_empty()) {
        let (dir, gguf) = pair.split_once('=').expect("<dir>=<gguf>");
        let td = Tokenizer::from_gguf(&Gguf::open(dir).unwrap()).unwrap();
        let tg = Tokenizer::from_gguf(&Gguf::open(gguf).unwrap()).unwrap();
        let mut mismatches = 0;
        for &t in TEXTS {
            for special in [false, true] {
                let a = td.encode(t, special).unwrap();
                let b = tg.encode(t, special).unwrap();
                if a != b {
                    mismatches += 1;
                    println!("{dir}: {t:?} (special {special}):\n  dir  {a:?}\n  gguf {b:?}");
                }
                assert_eq!(td.decode(&a, false).unwrap(), tg.decode(&b, false).unwrap());
            }
        }
        let msgs = [
            ChatMessage {
                role: "user",
                content: "What is 2 + 2?",
            },
            ChatMessage {
                role: "assistant",
                content: "4.",
            },
            ChatMessage {
                role: "user",
                content: "And 3 + 3?",
            },
        ];
        // The two chat templates are whatever each file ships (a GGUF's converter may have
        // carried another revision of it), so a different rendering is reported, not failed;
        // each rendering must still tokenize the same under both tokenizers.
        let pd = td.render_chat(&msgs, true).unwrap();
        let pg = tg.render_chat(&msgs, true).unwrap();
        if pd != pg {
            println!("{dir}: chat templates render differently:\n--- dir\n{pd}\n--- gguf\n{pg}");
        }
        let n_ids = td.encode(&pd, true).unwrap().len();
        for p in [&pd, &pg] {
            let a = td.encode(p, true).unwrap();
            let b = tg.encode(p, true).unwrap();
            if a != b {
                mismatches += 1;
                println!("{dir}: chat prompt ids differ:\n  dir  {a:?}\n  gguf {b:?}");
            }
        }
        println!(
            "{dir}: {} texts x 2 + chat prompt ({} ids), {mismatches} mismatches; BOS {:?} / {:?}, EOS {:?} / {:?}, eog {:?} / {:?}",
            TEXTS.len(),
            n_ids,
            td.bos_token_id(),
            tg.bos_token_id(),
            td.eos_token_id(),
            tg.eos_token_id(),
            td.eog_token_ids(),
            tg.eog_token_ids(),
        );
        assert_eq!(mismatches, 0, "{dir}: tokenization differs from {gguf}");
    }
}
