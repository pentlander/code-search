//! Semantic search over a repository's upstream trunk history.
//!
//! Each commit reachable from the upstream trunk (`origin/HEAD`, or
//! `origin/main` / `origin/master`) gets one embedding of its title, the
//! first paragraph of its message and the directories it touched. Local and
//! unpushed commits are never indexed: jj rewrites them constantly, and they
//! are not history yet. Indexing only reads refs that already exist; fetching
//! is left to `git fetch` / `jj git fetch`.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::db::{CommitRow, SearchDB};
use crate::indexer::{Embed, IndexOptions};

/// Token limit for commit embeddings. 256 holds the title, a first
/// paragraph and the directory summary; longer bodies ranked worse in
/// testing and cost twice as much to embed.
pub const COMMIT_MAX_TOKENS: usize = 256;
const BATCH_COMMITS: usize = 256;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);
const TRUNK_CANDIDATES: &[&str] = &[
    "origin/main",
    "origin/master",
    "upstream/main",
    "upstream/master",
];

pub struct Commit {
    pub hash: String,
    pub author: String,
    pub date: String,
    pub title: String,
    pub body: String,
    pub files: Vec<String>,
}

/// The upstream trunk to index.
#[derive(Debug, Clone)]
pub struct Trunk {
    pub git_dir: PathBuf,
    /// Short ref name, such as `origin/master`.
    pub name: String,
    pub tip: String,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct CommitIndexStats {
    pub commits_embedded: usize,
    /// Trunk commits not yet embedded because the budget ran out.
    pub commits_remaining: usize,
    /// Commits dropped because they are no longer on the trunk (after a
    /// force push or a change of trunk).
    pub commits_removed: usize,
    pub up_to_date: bool,
    pub elapsed_ms: u64,
}

/// The git directory behind a main checkout: `.git` itself, or the store a
/// jj repository records in `.jj/repo/store/git_target` (which is `.git` for
/// a colocated repository).
pub fn git_dir(repo_root: &Path) -> Option<PathBuf> {
    let dot_git = repo_root.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git);
    }
    // A submodule's repository root is its git directory under the
    // superproject's `.git/modules`.
    if repo_root.join("HEAD").is_file() && repo_root.join("objects").is_dir() {
        return Some(repo_root.to_path_buf());
    }
    let store = repo_root.join(".jj/repo/store");
    let target = std::fs::read_to_string(store.join("git_target")).ok()?;
    std::fs::canonicalize(store.join(target.trim())).ok()
}

fn git(git_dir: &Path) -> Command {
    let mut cmd = Command::new("git");
    // Keep user configuration out of the output we parse: unquoted UTF-8
    // paths, and no signature lines mixed into file lists.
    cmd.args([
        "-c",
        "core.quotePath=false",
        "-c",
        "log.showSignature=false",
    ])
    .arg("--git-dir")
    .arg(git_dir)
    .stdin(Stdio::null());
    cmd
}

fn git_output(git_dir: &Path, args: &[&str]) -> Option<String> {
    let out = git(git_dir)
        .args(args)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Find the upstream trunk: `explicit` if given, else what `origin/HEAD`
/// points at, else the first of origin/main, origin/master, upstream/main
/// and upstream/master that exists.
pub fn resolve_trunk(git_dir: &Path, explicit: Option<&str>) -> Result<Trunk, String> {
    let tip_of = |name: &str| {
        git_output(
            git_dir,
            &[
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("{name}^{{commit}}"),
            ],
        )
    };
    if let Some(name) = explicit {
        let tip = tip_of(name).ok_or_else(|| format!("--trunk {name} does not name a commit"))?;
        return Ok(Trunk {
            git_dir: git_dir.to_path_buf(),
            name: name.to_string(),
            tip,
        });
    }
    let from_head = git_output(
        git_dir,
        &["symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"],
    )
    .and_then(|r| r.strip_prefix("refs/remotes/").map(str::to_string));
    for name in from_head
        .iter()
        .map(String::as_str)
        .chain(TRUNK_CANDIDATES.iter().copied())
    {
        if let Some(tip) = tip_of(name) {
            return Ok(Trunk {
                git_dir: git_dir.to_path_buf(),
                name: name.to_string(),
                tip,
            });
        }
    }
    Err("No upstream trunk found (origin/HEAD, origin/main, origin/master, upstream/main or upstream/master). \
         Fetch the remote with `git fetch` or `jj git fetch`, or pass --trunk."
        .to_string())
}

/// The first paragraph of a commit message body with prose in it, skipping
/// markdown headings (`## Summary`), images, and trailer blocks
/// (`Co-authored-by: ...`).
pub fn first_paragraph(body: &str) -> String {
    let body = body.replace("\r\n", "\n");
    let is_heading = |l: &str| {
        let hashes = l.chars().take_while(|&c| c == '#').count();
        (1..=6).contains(&hashes) && l[hashes..].chars().next().is_none_or(char::is_whitespace)
    };
    let is_trailer = |l: &str| {
        l.split_once(": ").is_some_and(|(key, _)| {
            !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
        })
    };
    let mut paragraph: Vec<&str> = Vec::new();
    for line in body.lines().map(str::trim).chain(std::iter::once("")) {
        if !line.is_empty() {
            paragraph.push(line);
            continue;
        }
        let prose: Vec<&str> = paragraph
            .drain(..)
            .filter(|l| !is_heading(l) && !l.starts_with("!["))
            .collect();
        if prose.iter().all(|l| is_trailer(l)) {
            continue;
        }
        let text = prose.join(" ");
        if text.len() > 20 {
            return text;
        }
    }
    String::new()
}

/// Undo git's C-style quoting of a path (`"tab\there.txt"`, octal escapes for
/// bytes), which it still applies to control characters, quotes and
/// backslashes even with `core.quotePath=false`.
fn unquote_path(line: &str) -> String {
    let Some(inner) = line.strip_prefix('"').and_then(|l| l.strip_suffix('"')) else {
        return line.to_string();
    };
    let mut bytes = Vec::with_capacity(inner.len());
    let mut chars = inner.bytes().peekable();
    while let Some(b) = chars.next() {
        if b != b'\\' {
            bytes.push(b);
            continue;
        }
        match chars.next() {
            Some(b'n') => bytes.push(b'\n'),
            Some(b't') => bytes.push(b'\t'),
            Some(b'r') => bytes.push(b'\r'),
            Some(b'a') => bytes.push(0x07),
            Some(b'b') => bytes.push(0x08),
            Some(b'f') => bytes.push(0x0c),
            Some(b'v') => bytes.push(0x0b),
            Some(d @ b'0'..=b'7') => {
                let mut value = (d - b'0') as u32;
                for _ in 0..2 {
                    match chars.peek() {
                        Some(&n @ b'0'..=b'7') => {
                            value = value * 8 + (n - b'0') as u32;
                            chars.next();
                        }
                        _ => break,
                    }
                }
                bytes.push(value as u8);
            }
            Some(other) => bytes.push(other),
            None => bytes.push(b'\\'),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Directories touched, by their first two path components, most files first:
/// `packages/api (4), packages/web (1)`.
pub fn dir_summary(files: &[String], limit: usize) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for f in files {
        let dir: Vec<&str> = f.split('/').take(2).collect();
        *counts.entry(dir.join("/")).or_default() += 1;
    }
    let mut dirs: Vec<(String, usize)> = counts.into_iter().collect();
    dirs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    dirs.iter()
        .take(limit)
        .map(|(d, n)| format!("{d} ({n})"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn embedding_text(c: &Commit) -> String {
    format!(
        "{}\n{}\nChanged: {}",
        c.title,
        first_paragraph(&c.body),
        dir_summary(&c.files, 8)
    )
}

fn parse_record(record: &str) -> Option<Commit> {
    let mut fields = record.splitn(6, '\x1f');
    let hash = fields.next()?.trim().to_string();
    if hash.is_empty() {
        return None;
    }
    Some(Commit {
        hash,
        author: fields.next()?.to_string(),
        date: fields.next()?.to_string(),
        title: fields.next()?.to_string(),
        body: fields.next()?.trim().to_string(),
        files: fields
            .next()
            .unwrap_or("")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(unquote_path)
            .collect(),
    })
}

/// Embed trunk commits the database does not have yet, newest first, in
/// batches. Each batch commits on its own, so an interrupted run resumes.
///
/// The trunk's hashes come from `git rev-list`, which is fast even for a
/// long history; only commits not yet stored are read in full, one batch at
/// a time, so the budget bounds the run and known history is never walked.
pub fn index_commits(
    db: &mut SearchDB,
    embedder: &mut dyn Embed,
    trunk: &Trunk,
    opts: &IndexOptions,
) -> Result<CommitIndexStats, String> {
    let start = Instant::now();
    let mut stats = CommitIndexStats::default();
    let db_err = |e: rusqlite::Error| format!("DB error: {}", e);

    let stored_trunk = db.get_meta("commits_trunk").map_err(db_err)?;
    let stored_tip = db.get_meta("commits_tip").map_err(db_err)?;
    if !opts.force
        && stored_trunk.as_deref() == Some(&trunk.name)
        && stored_tip.as_deref() == Some(&trunk.tip)
    {
        stats.up_to_date = true;
        return Ok(stats);
    }

    // Fast-forward: only list what the trunk gained. Otherwise (first run,
    // force push, other trunk) list everything and drop what is gone.
    let since = stored_tip.clone().filter(|old| {
        !opts.force
            && stored_trunk.as_deref() == Some(&trunk.name)
            && git(&trunk.git_dir)
                .args(["merge-base", "--is-ancestor", old, &trunk.tip])
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
    });
    let expected_tip = if since.is_some() {
        stored_tip
    } else {
        // Until this rebuild finishes, nothing may claim the index matches a
        // tip: an interrupted run could otherwise leave commits from another
        // trunk looking current.
        db.clear_commit_tip().map_err(db_err)?;
        None
    };

    let mut range = vec![trunk.tip.clone()];
    if let Some(old) = &since {
        range.push(format!("^{old}"));
    }
    let listed = rev_list(&trunk.git_dir, &range)?;
    let known: HashSet<String> = if opts.force {
        HashSet::new()
    } else {
        db.commit_hashes().map_err(db_err)?
    };
    let unknown: Vec<&String> = listed.iter().filter(|h| !known.contains(*h)).collect();
    if !unknown.is_empty() {
        (opts.on_progress)(&format!(
            "Embedding {} {} commits...",
            unknown.len(),
            trunk.name
        ));
    }

    let mut last_report: Option<Instant> = None;
    for (i, chunk) in unknown.chunks(BATCH_COMMITS).enumerate() {
        if opts.budget.is_some_and(|b| start.elapsed() >= b) {
            stats.commits_remaining = unknown.len() - i * BATCH_COMMITS;
            break;
        }
        let mut batch = read_commits(&trunk.git_dir, chunk)?;
        store_batch(db, embedder, &mut batch, &mut stats)?;
        if last_report.unwrap_or(start).elapsed() >= PROGRESS_INTERVAL {
            (opts.on_progress)(&format!(
                "Embedded {}/{} commits",
                stats.commits_embedded,
                unknown.len()
            ));
            last_report = Some(Instant::now());
        }
    }
    if last_report.is_some() {
        (opts.on_progress)(&format!(
            "Embedded {}/{} commits",
            stats.commits_embedded,
            unknown.len()
        ));
    }

    if stats.commits_remaining == 0 {
        let keep: HashSet<String> = listed.into_iter().collect();
        stats.commits_removed = db
            .finalize_commits(
                expected_tip.as_deref(),
                since.is_none().then_some(&keep),
                &trunk.name,
                &trunk.tip,
            )
            .map_err(db_err)?;
    }
    stats.elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(stats)
}

/// Commit hashes in `range`, newest first.
fn rev_list(git_dir: &Path, range: &[String]) -> Result<Vec<String>, String> {
    let out = git(git_dir)
        .arg("rev-list")
        .args(range)
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("Cannot run git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git rev-list {} failed", range.join(" ")));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect())
}

/// Read the given commits with their messages and the files each touched
/// (against the first parent for merges).
fn read_commits(git_dir: &Path, hashes: &[&String]) -> Result<Vec<Commit>, String> {
    let mut child = git(git_dir)
        .args([
            "log",
            "--no-walk=unsorted",
            "--stdin",
            "--root",
            "--format=%x1e%H%x1f%an%x1f%aI%x1f%s%x1f%b%x1f",
            "--name-only",
            "--no-renames",
            "--diff-merges=first-parent",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Cannot run git: {e}"))?;
    let input: String = hashes.iter().map(|h| format!("{h}\n")).collect();
    let mut stdin = child.stdin.take().ok_or("git took no input")?;
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let mut commits = Vec::new();
    let stdout = child.stdout.take().ok_or("git produced no output")?;
    for record in BufReader::new(stdout).split(b'\x1e') {
        let record = record.map_err(|e| format!("Reading git log: {e}"))?;
        commits.extend(parse_record(&String::from_utf8_lossy(&record)));
    }
    let _ = writer.join();
    if !child.wait().is_ok_and(|s| s.success()) {
        return Err("git log failed while reading commits".to_string());
    }
    Ok(commits)
}

fn store_batch(
    db: &mut SearchDB,
    embedder: &mut dyn Embed,
    batch: &mut Vec<Commit>,
    stats: &mut CommitIndexStats,
) -> Result<(), String> {
    let texts: Vec<String> = batch.iter().map(embedding_text).collect();
    let vectors = embedder.embed_documents(&texts, COMMIT_MAX_TOKENS)?;
    if vectors.len() != batch.len() {
        return Err(format!(
            "Embedder returned {} vectors for {} commits",
            vectors.len(),
            batch.len()
        ));
    }
    let rows: Vec<CommitRow> = batch
        .drain(..)
        .zip(vectors)
        .map(|(c, embedding)| CommitRow {
            hash: c.hash,
            author: c.author,
            date: c.date,
            title: c.title,
            body: c.body,
            files: c.files,
            embedding,
        })
        .collect();
    db.insert_commits(&rows)
        .map_err(|e| format!("DB error: {}", e))?;
    stats.commits_embedded += rows.len();
    Ok(())
}
