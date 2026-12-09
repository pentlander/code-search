//! Incremental indexing of one workspace into its repository's database.
//!
//! For each file under the scanned directory:
//! 1. Size and mtime match the workspace's record: skip without reading.
//! 2. Otherwise hash it. If this workspace or any other already indexed the
//!    same (path, hash), record it without parsing or embedding.
//! 3. Otherwise parse it, reuse stored embeddings whose text is unchanged,
//!    and embed the rest.
//!
//! Work is committed in batches, so an interrupted run keeps what it
//! finished and the next run carries on from there.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use crate::chunker::{extract_chunks, ChunkInfo};
use crate::db::{FileRow, SearchDB, SymbolRow};
use crate::hasher::hash_bytes;
use crate::model::Embedder;
use crate::parser::ParserCache;
use crate::walker::collect_files;
use crate::workspace::Workspace;

/// Commit after this many symbols await embedding...
const BATCH_SYMBOLS: usize = 512;
/// ...or this many files are queued, whichever comes first.
const BATCH_FILES: usize = 256;
/// Report progress at most this often.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

/// Something that turns text into embeddings. `Embedder` in production;
/// tests substitute a deterministic stand-in.
pub trait Embed {
    fn embed(&mut self, texts: &[String], is_query: bool) -> Result<Vec<Vec<f32>>, String>;

    /// Embed documents with a token limit other than the default.
    fn embed_documents(
        &mut self,
        texts: &[String],
        max_tokens: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let _ = max_tokens;
        self.embed(texts, false)
    }
}

impl Embed for Embedder {
    fn embed(&mut self, texts: &[String], is_query: bool) -> Result<Vec<Vec<f32>>, String> {
        Embedder::embed(self, texts, is_query)
    }

    fn embed_documents(
        &mut self,
        texts: &[String],
        max_tokens: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.embed_raw(texts, max_tokens)
    }
}

pub struct IndexOptions<'a> {
    /// Re-parse and re-embed every file.
    pub force: bool,
    /// Stop starting new files once this much time has passed. The batch in
    /// progress still finishes, so a run can overshoot by one batch.
    pub budget: Option<Duration>,
    pub on_progress: &'a dyn Fn(&str),
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct IndexStats {
    pub files_scanned: usize,
    /// Size and mtime matched, or the content hash did.
    pub files_unchanged: usize,
    /// Content already indexed by another workspace or an earlier version.
    pub files_linked: usize,
    pub files_parsed: usize,
    pub files_failed: usize,
    pub files_deleted: usize,
    /// Changed files left for a later run because the budget ran out.
    pub files_remaining: usize,
    pub symbols_embedded: usize,
    pub symbols_reused: usize,
    pub workspaces_pruned: usize,
    pub elapsed_ms: u64,
}

struct Candidate {
    abs_path: PathBuf,
    rel_path: String,
    size: i64,
    mtime_ns: i64,
}

struct Entry {
    row: FileRow,
    /// Symbols to store, when the file was parsed in this run.
    chunks: Option<Vec<ChunkInfo>>,
}

/// Incrementally index `scan_dir`, which must lie inside `workspace.root`.
pub fn index_directory(
    scan_dir: &Path,
    workspace: &Workspace,
    db: &mut SearchDB,
    embedder: &mut dyn Embed,
    parser_cache: &mut ParserCache,
    opts: &IndexOptions,
) -> Result<IndexStats, String> {
    let start = Instant::now();
    let mut stats = IndexStats::default();
    let ws_key = workspace.key();
    let db_err = |e: rusqlite::Error| format!("DB error: {}", e);

    (opts.on_progress)("Scanning files...");
    let walked = collect_files(scan_dir, 100_000);
    let capped = walked.skipped > 0;
    let found = walked.found;
    stats.files_scanned = found.len();

    // The scanned directory (or file) relative to the workspace root.
    let scope = scan_dir
        .strip_prefix(&workspace.root)
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().into_owned());
    let existing: HashMap<String, FileRow> = db
        .workspace_files(&ws_key)
        .map_err(db_err)?
        .into_iter()
        .filter(|(path, _)| {
            scope.as_ref().is_none_or(|s| {
                path == s
                    || path
                        .strip_prefix(s.as_str())
                        .is_some_and(|r| r.starts_with('/'))
            })
        })
        .collect();

    // Files this walk skips but that still belong in the index: ones in a
    // hidden directory (indexed when that directory was searched directly)
    // and ones past the file cap. They get the same stat check as walked
    // files, so they stay current. Anything else the walk no longer finds
    // is gone or newly ignored, and is forgotten below.
    let found_set: HashSet<String> = found
        .iter()
        .map(|p| {
            p.strip_prefix(&workspace.root)
                .unwrap_or(p)
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let below_scope = |path: &str| -> String {
        match &scope {
            Some(s) => path[s.len()..].trim_start_matches('/').to_string(),
            None => path.to_string(),
        }
    };
    let retained: Vec<PathBuf> = existing
        .keys()
        .filter(|p| !found_set.contains(*p))
        .filter(|p| capped || below_scope(p).split('/').any(|c| c.starts_with('.')))
        .map(|p| workspace.root.join(p))
        .filter(|abs| abs.is_file())
        .collect();

    // Stat pass: anything whose size and mtime match is unchanged.
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    for abs_path in found.into_iter().chain(retained) {
        let rel_path = abs_path
            .strip_prefix(&workspace.root)
            .unwrap_or(&abs_path)
            .to_string_lossy()
            .into_owned();
        let Ok(meta) = std::fs::metadata(&abs_path) else {
            continue;
        };
        seen.insert(rel_path.clone());
        let size = meta.len() as i64;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(-1, |d| d.as_nanos() as i64);
        let same_stat = existing
            .get(&rel_path)
            .is_some_and(|f| f.size == size && f.mtime_ns == mtime_ns && mtime_ns >= 0);
        if same_stat && !opts.force {
            stats.files_unchanged += 1;
            continue;
        }
        candidates.push(Candidate {
            abs_path,
            rel_path,
            size,
            mtime_ns,
        });
    }

    let removed: Vec<String> = existing
        .keys()
        .filter(|p| !seen.contains(*p))
        .cloned()
        .collect();
    if !removed.is_empty() {
        db.commit_batch(&ws_key, &[], &[], &[], &removed)
            .map_err(db_err)?;
        stats.files_deleted = removed.len();
    }

    if !candidates.is_empty() {
        (opts.on_progress)(&format!(
            "Checking {} new or modified files...",
            candidates.len()
        ));
    }
    let total = candidates.len();
    let mut done = 0;
    let mut batch: Vec<Entry> = Vec::new();
    let mut pending_symbols = 0;
    let mut last_report: Option<Instant> = None;

    for candidate in candidates {
        let content = match std::fs::read(&candidate.abs_path) {
            Ok(c) => c,
            Err(_) => {
                stats.files_failed += 1;
                continue;
            }
        };
        let hash = hash_bytes(&content);
        let previous = existing.get(&candidate.rel_path);
        let mut row = FileRow {
            path: candidate.rel_path.clone(),
            hash: hash.clone(),
            size: candidate.size,
            mtime_ns: candidate.mtime_ns,
            language: None,
            symbol_count: 0,
        };

        let known = db.known_version(&row.path, &hash).map_err(db_err)?;
        if let (Some((language, symbol_count)), false) = (known, opts.force) {
            if previous.is_some_and(|p| p.hash == hash) {
                stats.files_unchanged += 1;
            } else {
                stats.files_linked += 1;
            }
            row.language = language;
            row.symbol_count = symbol_count;
            batch.push(Entry { row, chunks: None });
        } else if opts.budget.is_some_and(|b| start.elapsed() >= b) {
            stats.files_remaining += 1;
            continue;
        } else {
            match extract_chunks(&candidate.abs_path, &workspace.root, parser_cache) {
                Ok(chunks) => {
                    row.language = Some(
                        chunks
                            .first()
                            .map(|c| c.language.clone())
                            .unwrap_or_else(|| "unknown".to_string()),
                    );
                    row.symbol_count = chunks.len() as i32;
                    pending_symbols += chunks.len();
                    stats.files_parsed += 1;
                    batch.push(Entry {
                        row,
                        chunks: Some(chunks),
                    });
                }
                Err(_) => {
                    // Record the failure so later runs skip this version.
                    stats.files_failed += 1;
                    batch.push(Entry { row, chunks: None });
                }
            }
        }

        if pending_symbols >= BATCH_SYMBOLS || batch.len() >= BATCH_FILES {
            done += batch.len();
            flush(&mut batch, &ws_key, db, embedder, opts.force, &mut stats)?;
            pending_symbols = 0;
            if last_report.unwrap_or(start).elapsed() >= PROGRESS_INTERVAL {
                (opts.on_progress)(&progress_line(done, total, &stats));
                last_report = Some(Instant::now());
            }
        }
    }
    if !batch.is_empty() {
        done += batch.len();
        flush(&mut batch, &ws_key, db, embedder, opts.force, &mut stats)?;
    }
    // Close out a progress sequence with the final count.
    if last_report.is_some() {
        (opts.on_progress)(&progress_line(done, total, &stats));
    }

    stats.workspaces_pruned = db.prune_missing_workspaces().map_err(db_err)?.len();
    stats.elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(stats)
}

fn progress_line(done: usize, total: usize, stats: &IndexStats) -> String {
    format!(
        "Indexed {}/{} new or modified files ({} symbols embedded)",
        done, total, stats.symbols_embedded
    )
}

/// Embed the batch's new symbols and commit everything in it.
fn flush(
    batch: &mut Vec<Entry>,
    ws_key: &str,
    db: &mut SearchDB,
    embedder: &mut dyn Embed,
    force: bool,
    stats: &mut IndexStats,
) -> Result<(), String> {
    let db_err = |e: rusqlite::Error| format!("DB error: {}", e);
    let mut symbols: Vec<SymbolRow> = Vec::new();
    let mut to_embed: Vec<usize> = Vec::new();

    for entry in batch.iter() {
        let Some(chunks) = &entry.chunks else {
            continue;
        };
        let reusable = if force {
            HashMap::new()
        } else {
            db.embeddings_for_path(&entry.row.path).map_err(db_err)?
        };
        for chunk in chunks {
            let embedding = match reusable.get(&chunk.embedding_text) {
                Some(bytes) => {
                    stats.symbols_reused += 1;
                    // Copy rather than cast: a Vec<u8> need not be f32-aligned.
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_ne_bytes(*b))
                        .collect()
                }
                None => {
                    to_embed.push(symbols.len());
                    Vec::new()
                }
            };
            symbols.push(SymbolRow {
                file_path: entry.row.path.clone(),
                file_hash: entry.row.hash.clone(),
                line: chunk.line,
                name: chunk.name.clone(),
                kind: chunk.kind.clone(),
                language: chunk.language.clone(),
                end_line: chunk.end_line,
                signature: chunk.signature.clone(),
                embedding_text: chunk.embedding_text.clone(),
                embedding,
            });
        }
    }

    if !to_embed.is_empty() {
        let texts: Vec<String> = to_embed
            .iter()
            .map(|&i| symbols[i].embedding_text.clone())
            .collect();
        let vectors = embedder.embed(&texts, false)?;
        if vectors.len() != texts.len() {
            return Err(format!(
                "Embedder returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            ));
        }
        for (&i, vector) in to_embed.iter().zip(vectors) {
            symbols[i].embedding = vector;
        }
        stats.symbols_embedded += to_embed.len();
    }

    let rows: Vec<FileRow> = batch.iter().map(|e| e.row.clone()).collect();
    let rewritten: Vec<(String, String)> = batch
        .iter()
        .filter(|e| e.chunks.is_some())
        .map(|e| (e.row.path.clone(), e.row.hash.clone()))
        .collect();
    let left_out = db
        .commit_batch(ws_key, &rows, &symbols, &rewritten, &[])
        .map_err(db_err)?;
    // Their shared version was dropped meanwhile; the next run parses them.
    stats.files_linked -= left_out.len().min(stats.files_linked);
    stats.files_remaining += left_out.len();
    batch.clear();
    Ok(())
}
