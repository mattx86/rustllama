//! RUSTLLAMA.md — standing instructions for rustllama's own chat clients (the `chat`
//! REPL, the TUI, the GUI), as CLAUDE.md is to Claude Code.
//!
//! Sources, most general first: the `RUSTLLAMA.md` beside config.toml (the user's own),
//! then every `RUSTLLAMA.md` from the filesystem root down to the working directory. A
//! file found twice (the working directory IS the config directory, as when the GUI
//! starts from its own folder) is read once. The text goes into the request's system
//! message at send time ([`apply`]) — never into the stored history, so a toggle takes
//! effect on the next turn and saved chats stay as typed.
//!
//! Sizing: the text rides EVERY request of the chat, so it is held to a token budget
//! ([`budget_tokens`]: a quarter of the context window by default) measured with the
//! server's own tokenizer (`/v1/tokenize`). The budget goes to the file nearest the
//! working directory first, then outward; a file that does not fit is cut at a line
//! break with a note saying so, and one with no room left is left out
//! ([`Fitted::warnings`]).
//! Because it sits in the system message, every count the server reports
//! (`prompt_tokens`, the client's context meters) includes it, and the server's
//! compaction keeps it (system messages are never dropped).

use std::future::Future;
use std::path::{Path, PathBuf};

/// The file name looked for in each directory.
pub const FILE_NAME: &str = "RUSTLLAMA.md";

/// A file is read up to this many bytes; the budget cuts far sooner on any real window.
const MAX_FILE_BYTES: usize = 512 * 1024;

/// Budget where the context window is unknown (an old server's metrics).
const DEFAULT_BUDGET: usize = 4096;

/// A file with fewer tokens of budget left than this is left out, not cut to a stub.
const MIN_SECTION_TOKENS: usize = 64;

/// One RUSTLLAMA.md found on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextFile {
    pub path: PathBuf,
    pub text: String,
}

/// What became of one file under the budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileReport {
    pub path: PathBuf,
    /// Tokens of the whole file's section (header included).
    pub tokens: usize,
    /// Tokens of it in the prompt: `tokens` when whole, less when cut, 0 when left out.
    pub kept_tokens: usize,
}

/// The RUSTLLAMA.md text for the system prompt, fitted to its budget.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Fitted {
    /// The block to add to the system message; empty when no file had any text.
    pub text: String,
    /// Tokens of `text` (as counted section by section).
    pub tokens: usize,
    /// The budget it was fitted to.
    pub budget: usize,
    /// Per file, most general first.
    pub files: Vec<FileReport>,
}

impl Fitted {
    /// True when nothing is added to the prompt.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// One line per file that was cut or left out, for the client to show.
    pub fn warnings(&self) -> Vec<String> {
        self.files
            .iter()
            .filter(|f| f.kept_tokens < f.tokens)
            .map(|f| {
                if f.kept_tokens == 0 {
                    format!(
                        "{} left out: {} tokens, no room in the {}-token RUSTLLAMA.md budget",
                        f.path.display(),
                        f.tokens,
                        self.budget
                    )
                } else {
                    format!(
                        "{} cut to {} of {} tokens (RUSTLLAMA.md budget {})",
                        f.path.display(),
                        f.kept_tokens,
                        f.tokens,
                        self.budget
                    )
                }
            })
            .collect()
    }

    /// A one-line summary: `2 files, 812 tokens (budget 8192)`.
    pub fn summary(&self) -> String {
        let n = self.files.iter().filter(|f| f.kept_tokens > 0).count();
        format!(
            "{n} file{}, {} tokens (budget {})",
            if n == 1 { "" } else { "s" },
            self.tokens,
            self.budget
        )
    }
}

/// The token budget for the RUSTLLAMA.md text: `max_tokens` where set (`[ui].
/// rustllama_md_max_tokens`), else a quarter of the context window — never more than
/// half the window, which the conversation and the reply need too.
pub fn budget_tokens(ctx_size: u32, max_tokens: u32) -> usize {
    let ctx = ctx_size as usize;
    let b = match (max_tokens as usize, ctx) {
        (0, 0) => DEFAULT_BUDGET,
        (0, c) => c / 4,
        (m, 0) => m,
        (m, c) => m.min(c / 2),
    };
    b.max(1)
}

/// Every RUSTLLAMA.md for a chat started in `cwd`, most general first: the one in
/// `user_dir` (config.toml's directory), then the root's down to `cwd`'s. Files that
/// are empty, unreadable or already listed are skipped.
pub fn discover(cwd: &Path, user_dir: Option<&Path>) -> Vec<ContextFile> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(u) = user_dir {
        dirs.push(u.to_path_buf());
    }
    let mut chain: Vec<PathBuf> = cwd.ancestors().map(Path::to_path_buf).collect();
    chain.reverse();
    dirs.extend(chain);
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut out = Vec::new();
    for d in dirs {
        let p = d.join(FILE_NAME);
        if !p.is_file() {
            continue;
        }
        let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        if let Some(text) = read_capped(&p) {
            if !text.trim().is_empty() {
                out.push(ContextFile { path: p, text });
            }
        }
    }
    out
}

fn read_capped(p: &Path) -> Option<String> {
    use std::io::Read as _;
    let f = std::fs::File::open(p).ok()?;
    let mut buf = Vec::new();
    f.take(MAX_FILE_BYTES as u64).read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

const PREAMBLE: &str = "# Project instructions (RUSTLLAMA.md)\n\n\
The user keeps these standing instructions in RUSTLLAMA.md files: their own first, then \
each directory's from the filesystem root down to the working directory, so a later one \
is more specific. Follow them.";

const CUT_NOTE: &str = "\n[... the rest of this file did not fit the RUSTLLAMA.md token budget]";

fn section(path: &Path, text: &str) -> String {
    format!("Contents of {}:\n\n{}", path.display(), text.trim_end())
}

/// Fit `files` (most general first) to `budget` tokens, counting with `count` (the
/// server's tokenizer; a `None` from it falls back to an estimate of a token per three
/// bytes, which over-counts English and code).
pub async fn fit<C, Fut>(files: Vec<ContextFile>, budget: usize, mut count: C) -> Fitted
where
    C: FnMut(String) -> Fut,
    Fut: Future<Output = Option<usize>>,
{
    let mut est = |s: String| {
        let n = s.len().div_ceil(3);
        let fut = count(s);
        async move { fut.await.unwrap_or(n) }
    };
    if files.is_empty() {
        return Fitted {
            budget,
            ..Fitted::default()
        };
    }
    let preamble_tokens = est(PREAMBLE.to_string()).await;
    let mut left = budget.saturating_sub(preamble_tokens + 4);
    // Nearest the working directory first; sections land back in file order below.
    let mut kept: Vec<Option<(String, usize)>> = vec![None; files.len()];
    let mut reports: Vec<FileReport> = files
        .iter()
        .map(|f| FileReport {
            path: f.path.clone(),
            tokens: 0,
            kept_tokens: 0,
        })
        .collect();
    for i in (0..files.len()).rev() {
        let f = &files[i];
        let whole = section(&f.path, &f.text);
        let n = est(whole.clone()).await;
        reports[i].tokens = n;
        if n <= left {
            left -= n;
            reports[i].kept_tokens = n;
            kept[i] = Some((whole, n));
            continue;
        }
        if left < MIN_SECTION_TOKENS {
            continue;
        }
        // Cut in proportion, at a line break, and re-count: a few rounds settle it.
        let body = f.text.trim_end();
        let mut frac = left as f64 / n as f64 * 0.95;
        for _ in 0..6 {
            let cut = cut_at_line(body, (body.len() as f64 * frac) as usize);
            if cut.trim().is_empty() {
                break;
            }
            let s = format!("{}{CUT_NOTE}", section(&f.path, cut));
            let m = est(s.clone()).await;
            if m <= left {
                left -= m;
                reports[i].kept_tokens = m;
                kept[i] = Some((s, m));
                break;
            }
            frac *= 0.85 * left as f64 / m as f64;
        }
    }
    let sections: Vec<(String, usize)> = kept.into_iter().flatten().collect();
    if sections.is_empty() {
        return Fitted {
            budget,
            files: reports,
            ..Fitted::default()
        };
    }
    let tokens = preamble_tokens + sections.iter().map(|s| s.1).sum::<usize>();
    let mut text = String::from(PREAMBLE);
    for (s, _) in &sections {
        text.push_str("\n\n");
        text.push_str(s);
    }
    Fitted {
        text,
        tokens,
        budget,
        files: reports,
    }
}

/// `s` cut to at most `max` bytes, at the last line break before that if there is one
/// in its second half (else at a char boundary).
fn cut_at_line(s: &str, max: usize) -> &str {
    if max >= s.len() {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let head = &s[..end];
    match head.rfind('\n') {
        Some(i) if i >= end / 2 => &s[..i],
        _ => head,
    }
}

/// Add `block` to the system message of a request's `messages`: appended to the first
/// message where that is the system prompt, else as a system message of its own in
/// front. Nothing for an empty block.
pub fn apply(messages: &mut Vec<crate::ChatMessage>, block: &str) {
    if block.is_empty() {
        return;
    }
    match messages.first_mut() {
        Some(m) if m.role == "system" => {
            if m.content.trim().is_empty() {
                m.content = block.to_string();
            } else {
                m.content.push_str("\n\n");
                m.content.push_str(block);
            }
        }
        _ => messages.insert(
            0,
            crate::ChatMessage {
                role: "system".into(),
                content: block.to_string(),
            },
        ),
    }
}

/// Discover and fit in one call, counting with the server at `client` (`model` names
/// the tokenizer; `None` = the default model).
pub async fn load(
    client: &crate::Client,
    model: Option<&str>,
    cwd: &Path,
    user_dir: Option<&Path>,
    budget: usize,
) -> Fitted {
    let files = discover(cwd, user_dir);
    fit(files, budget, |s| async move {
        client
            .tokenize(&s, model)
            .await
            .ok()
            .map(|r| r.count as usize)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(n: usize) -> String {
        (0..n).map(|i| format!("w{i}\n")).collect()
    }

    // One token per whitespace-separated word: easy to reason about.
    fn count_words(s: String) -> std::future::Ready<Option<usize>> {
        std::future::ready(Some(s.split_whitespace().count()))
    }

    #[test]
    fn budgets() {
        assert_eq!(budget_tokens(32768, 0), 8192);
        assert_eq!(budget_tokens(0, 0), DEFAULT_BUDGET);
        assert_eq!(budget_tokens(8192, 1000), 1000);
        // Never more than half the window.
        assert_eq!(budget_tokens(8192, 6000), 4096);
        assert_eq!(budget_tokens(0, 777), 777);
    }

    #[test]
    fn discovers_user_then_root_to_cwd_once_each() {
        let tmp = std::env::temp_dir().join(format!("rlmd-{}", std::process::id()));
        let a = tmp.join("a");
        let b = a.join("b");
        let user = tmp.join("user");
        std::fs::create_dir_all(&b).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        std::fs::write(user.join(FILE_NAME), "user rules").unwrap();
        std::fs::write(a.join(FILE_NAME), "outer").unwrap();
        std::fs::write(b.join(FILE_NAME), "inner").unwrap();
        let got = discover(&b, Some(&user));
        let texts: Vec<&str> = got.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(texts, ["user rules", "outer", "inner"]);
        // The config directory as the working directory: read once.
        let got = discover(&user, Some(&user));
        assert_eq!(got.len(), 1);
        // An empty file adds nothing.
        std::fs::write(a.join(FILE_NAME), "  \n").unwrap();
        assert_eq!(discover(&b, None).len(), 1);
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn fits_whole_files_and_reports_them() {
        let files = vec![
            ContextFile {
                path: PathBuf::from("u/RUSTLLAMA.md"),
                text: "be brief".into(),
            },
            ContextFile {
                path: PathBuf::from("p/RUSTLLAMA.md"),
                text: "use tabs".into(),
            },
        ];
        let f = futures::executor::block_on(fit(files, 1000, count_words));
        assert!(f.text.starts_with(PREAMBLE));
        let (u, p) = (
            f.text.find("be brief").unwrap(),
            f.text.find("use tabs").unwrap(),
        );
        assert!(u < p, "most general first");
        assert!(f.warnings().is_empty());
        assert_eq!(f.files.iter().filter(|r| r.kept_tokens > 0).count(), 2);
        assert!(f.tokens <= 1000);
    }

    #[test]
    fn nearest_file_wins_the_budget() {
        let files = vec![
            ContextFile {
                path: PathBuf::from("u/RUSTLLAMA.md"),
                text: words(400),
            },
            ContextFile {
                path: PathBuf::from("p/RUSTLLAMA.md"),
                text: words(300),
            },
        ];
        let f = futures::executor::block_on(fit(files, 500, count_words));
        assert!(f.tokens <= 500, "{} > 500", f.tokens);
        // The project file (nearest) is whole; the user file is cut with the note.
        assert_eq!(f.files[1].kept_tokens, f.files[1].tokens);
        assert!(f.files[0].kept_tokens > 0 && f.files[0].kept_tokens < f.files[0].tokens);
        assert!(f.text.contains("did not fit"));
        assert_eq!(f.warnings().len(), 1);
        // Too small a budget for anything: nothing added, both reported.
        let files = vec![ContextFile {
            path: PathBuf::from("p/RUSTLLAMA.md"),
            text: words(300),
        }];
        let f = futures::executor::block_on(fit(files, 40, count_words));
        assert!(f.is_empty());
        assert_eq!(f.warnings().len(), 1);
    }

    #[test]
    fn estimate_when_the_server_cannot_count() {
        let files = vec![ContextFile {
            path: PathBuf::from("p/RUSTLLAMA.md"),
            text: "x".repeat(3000),
        }];
        let f = futures::executor::block_on(fit(files, 500, |_| std::future::ready(None)));
        assert!(f.tokens <= 500 && f.tokens > 0);
    }

    #[test]
    fn applies_to_the_system_message() {
        let mut m = vec![crate::ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        apply(&mut m, "RULES");
        assert_eq!(
            (m[0].role.as_str(), m[0].content.as_str()),
            ("system", "RULES")
        );
        apply(&mut m, "MORE");
        assert_eq!(m[0].content, "RULES\n\nMORE");
        assert_eq!(m.len(), 2);
        apply(&mut m, "");
        assert_eq!(m[0].content, "RULES\n\nMORE");
    }

    #[test]
    fn cuts_at_line_breaks() {
        assert_eq!(cut_at_line("ab\ncd\nef", 7), "ab\ncd");
        assert_eq!(cut_at_line("abc", 10), "abc");
        assert_eq!(cut_at_line("ééé", 3), "é");
    }
}
