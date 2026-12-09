//! SQLite database layer with simsimd brute-force vector search.
//!
//! One database per repository, shared by its jj workspaces and git
//! worktrees. `files` is each workspace's view, like a git index: path,
//! content hash, and the size and mtime that let unchanged files skip
//! hashing. `symbols` holds one row per symbol of each (path, hash) version,
//! shared by every workspace that has that version. Embeddings are BLOBs
//! scanned with simsimd L2² distance and a top-K heap.

use rusqlite::{params, Connection, OptionalExtension, Result as SqlResult, TransactionBehavior};
use simsimd::SpatialSimilarity;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::time::Duration;

const SCHEMA_VERSION: i32 = 5;

/// One workspace's record of one file.
#[derive(Debug, Clone, PartialEq)]
pub struct FileRow {
    pub path: String,
    pub hash: String,
    pub size: i64,
    pub mtime_ns: i64,
    /// `None` when the file could not be parsed or read.
    pub language: Option<String>,
    pub symbol_count: i32,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub file_path: String,
    pub name: String,
    pub kind: String,
    pub language: String,
    pub line: i32,
    pub end_line: Option<i32>,
    pub signature: Option<String>,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct Stats {
    /// Files and symbols visible to the requested workspace.
    pub file_count: i64,
    pub symbol_count: i64,
    /// Totals across every workspace in the database.
    pub workspace_count: i64,
    pub stored_symbol_count: i64,
}

/// One trunk commit with its embedding.
pub struct CommitRow {
    pub hash: String,
    pub author: String,
    /// Author date, ISO 8601.
    pub date: String,
    pub title: String,
    pub body: String,
    pub files: Vec<String>,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct CommitResult {
    pub hash: String,
    pub author: String,
    pub date: String,
    pub title: String,
    pub body: String,
    pub files: Vec<String>,
    pub score: f64,
}

/// Commit history tables. Created with IF NOT EXISTS on every open, so
/// adding them did not need a schema version bump that would discard the
/// code index. Commits belong to the repository, not to a workspace.
const COMMIT_SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS commits (
        hash TEXT PRIMARY KEY,
        author TEXT NOT NULL,
        date TEXT NOT NULL,
        title TEXT NOT NULL,
        body TEXT NOT NULL,
        embedding BLOB NOT NULL
    ) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS commit_files (
        hash TEXT NOT NULL,
        path TEXT NOT NULL,
        PRIMARY KEY (hash, path)
    ) WITHOUT ROWID;";

pub struct SymbolRow {
    pub file_path: String,
    pub file_hash: String,
    pub line: i32,
    pub name: String,
    pub kind: String,
    pub language: String,
    pub end_line: Option<i32>,
    pub signature: Option<String>,
    pub embedding_text: String,
    pub embedding: Vec<f32>,
}

pub struct SearchDB {
    conn: Connection,
}

impl SearchDB {
    pub fn open(db_path: &Path) -> SqlResult<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }

        let conn = Connection::open(db_path)?;

        // Several agents may index workspaces of one repository at once.
        // WAL lets readers run during a write; batches keep writes short.
        conn.busy_timeout(Duration::from_secs(60))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "mmap_size", 3_000_000_000i64)?;
        conn.pragma_update(None, "temp_store", 2)?;
        conn.pragma_update(None, "cache_size", -64000)?;

        let mut db = Self { conn };
        db.init_schema()?;
        db.conn.execute_batch(COMMIT_SCHEMA)?;
        Ok(db)
    }

    fn schema_version(conn: &Connection) -> SqlResult<Option<i32>> {
        let has_meta: i64 = conn.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'meta'",
            [],
            |r| r.get(0),
        )?;
        if has_meta == 0 {
            return Ok(None);
        }
        let version: Option<String> = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(version.and_then(|v| v.parse().ok()))
    }

    fn init_schema(&mut self) -> SqlResult<()> {
        // Errors propagate: a busy or unreadable database must never be
        // mistaken for an old schema and wiped.
        if Self::schema_version(&self.conn)? == Some(SCHEMA_VERSION) {
            return Ok(());
        }

        // Re-check under the write lock: another process may have just
        // created the schema (and committed work into it).
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        if Self::schema_version(&tx)? == Some(SCHEMA_VERSION) {
            return tx.commit();
        }
        tx.execute_batch(
            "DROP TABLE IF EXISTS files;
             DROP TABLE IF EXISTS symbols;
             DROP TABLE IF EXISTS vec_symbols;
             DROP TABLE IF EXISTS meta;

             CREATE TABLE meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );

             CREATE TABLE files (
                 workspace TEXT NOT NULL,
                 path TEXT NOT NULL,
                 hash TEXT NOT NULL,
                 size INTEGER NOT NULL,
                 mtime_ns INTEGER NOT NULL,
                 language TEXT,
                 symbol_count INTEGER NOT NULL,
                 indexed_at INTEGER NOT NULL,
                 PRIMARY KEY (workspace, path)
             ) WITHOUT ROWID;

             CREATE INDEX files_by_version ON files (path, hash);

             CREATE TABLE symbols (
                 file_path TEXT NOT NULL,
                 file_hash TEXT NOT NULL,
                 line INTEGER NOT NULL,
                 name TEXT NOT NULL,
                 kind TEXT NOT NULL,
                 language TEXT NOT NULL,
                 end_line INTEGER,
                 signature TEXT,
                 embedding_text TEXT NOT NULL,
                 embedding BLOB NOT NULL,
                 PRIMARY KEY (file_path, file_hash, line)
             ) WITHOUT ROWID;",
        )?;
        for (key, value) in [
            ("schema_version", SCHEMA_VERSION.to_string()),
            ("model", "CodeRankEmbed".to_string()),
            ("dimensions", "768".to_string()),
        ] {
            tx.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                params![key, value],
            )?;
        }
        tx.commit()
    }

    /// Every file a workspace has recorded.
    pub fn workspace_files(&self, workspace: &str) -> SqlResult<HashMap<String, FileRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT path, hash, size, mtime_ns, language, symbol_count
             FROM files WHERE workspace = ?",
        )?;
        let rows = stmt.query_map(params![workspace], |r| {
            Ok(FileRow {
                path: r.get(0)?,
                hash: r.get(1)?,
                size: r.get(2)?,
                mtime_ns: r.get(3)?,
                language: r.get(4)?,
                symbol_count: r.get(5)?,
            })
        })?;
        rows.map(|row| row.map(|f| (f.path.clone(), f))).collect()
    }

    /// Whether any workspace (this one included) already indexed this
    /// version of the file with its symbols intact, and if so its language
    /// and symbol count. A record whose symbols are missing doesn't count,
    /// so the file gets parsed again instead of linked to nothing.
    pub fn known_version(
        &self,
        path: &str,
        hash: &str,
    ) -> SqlResult<Option<(Option<String>, i32)>> {
        self.conn
            .prepare_cached(
                "SELECT language, symbol_count FROM files f WHERE path = ?1 AND hash = ?2
                 AND (symbol_count = 0 OR EXISTS
                      (SELECT 1 FROM symbols WHERE file_path = ?1 AND file_hash = ?2))
                 LIMIT 1",
            )?
            .query_row(params![path, hash], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()
    }

    /// Embeddings already computed for any version of this path, keyed by
    /// embedding text. The text includes the path, so these are the only
    /// stored embeddings a symbol of this file could reuse.
    pub fn embeddings_for_path(&self, path: &str) -> SqlResult<HashMap<String, Vec<u8>>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT embedding_text, embedding FROM symbols WHERE file_path = ?")?;
        let rows = stmt.query_map(params![path], |r| Ok((r.get(0)?, r.get(1)?)))?;
        rows.collect()
    }

    /// Store one indexing batch atomically and return the paths it had to
    /// leave out.
    ///
    /// `rewritten` lists the (path, hash) versions this batch parsed; their
    /// complete symbol sets are in `symbols` and replace any stored rows.
    /// Every other file row refers to a version indexed earlier. If its
    /// symbols vanished since (another process dropped the version as
    /// unused), the row is left out so a later run indexes the file again.
    /// Versions a workspace moves away from are dropped once no workspace
    /// records them; the old hash is read here, under the write lock, so a
    /// concurrent run of the same workspace cannot hide one.
    pub fn commit_batch(
        &mut self,
        workspace: &str,
        files: &[FileRow],
        symbols: &[SymbolRow],
        rewritten: &[(String, String)],
        removed_paths: &[String],
    ) -> SqlResult<Vec<String>> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64;
        let rewritten_set: std::collections::HashSet<(&str, &str)> = rewritten
            .iter()
            .map(|(p, h)| (p.as_str(), h.as_str()))
            .collect();
        let mut left_out = Vec::new();
        let mut released: Vec<(String, String)> = Vec::new();

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut clear_version =
                tx.prepare_cached("DELETE FROM symbols WHERE file_path = ? AND file_hash = ?")?;
            for (path, hash) in rewritten {
                clear_version.execute(params![path, hash])?;
            }

            let mut insert_symbol = tx.prepare_cached(
                "INSERT OR REPLACE INTO symbols
                 (file_path, file_hash, line, name, kind, language, end_line, signature, embedding_text, embedding)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            for sym in symbols {
                let embedding: &[u8] = bytemuck::cast_slice(&sym.embedding);
                insert_symbol.execute(params![
                    sym.file_path,
                    sym.file_hash,
                    sym.line,
                    sym.name,
                    sym.kind,
                    sym.language,
                    sym.end_line,
                    sym.signature,
                    sym.embedding_text,
                    embedding
                ])?;
            }

            let mut has_symbols = tx.prepare_cached(
                "SELECT 1 FROM symbols WHERE file_path = ? AND file_hash = ? LIMIT 1",
            )?;
            let mut current_hash =
                tx.prepare_cached("SELECT hash FROM files WHERE workspace = ? AND path = ?")?;
            let mut upsert_file = tx.prepare_cached(
                "INSERT OR REPLACE INTO files
                 (workspace, path, hash, size, mtime_ns, language, symbol_count, indexed_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            for f in files {
                let shared = !rewritten_set.contains(&(f.path.as_str(), f.hash.as_str()));
                if shared && f.symbol_count > 0 && !has_symbols.exists(params![f.path, f.hash])? {
                    left_out.push(f.path.clone());
                    continue;
                }
                let old: Option<String> = current_hash
                    .query_row(params![workspace, f.path], |r| r.get(0))
                    .optional()?;
                upsert_file.execute(params![
                    workspace,
                    f.path,
                    f.hash,
                    f.size,
                    f.mtime_ns,
                    f.language,
                    f.symbol_count,
                    now
                ])?;
                if let Some(old) = old.filter(|old| *old != f.hash) {
                    released.push((f.path.clone(), old));
                }
            }

            let mut remove_file =
                tx.prepare_cached("DELETE FROM files WHERE workspace = ? AND path = ?")?;
            for path in removed_paths {
                let old: Option<String> = current_hash
                    .query_row(params![workspace, path], |r| r.get(0))
                    .optional()?;
                remove_file.execute(params![workspace, path])?;
                if let Some(old) = old {
                    released.push((path.clone(), old));
                }
            }

            Self::drop_unused_versions(&tx, &released)?;
        }
        tx.commit()?;
        Ok(left_out)
    }

    /// Delete symbols of the given versions unless some workspace still
    /// records them.
    fn drop_unused_versions(
        tx: &rusqlite::Transaction,
        versions: &[(String, String)],
    ) -> SqlResult<()> {
        let mut drop_version = tx.prepare_cached(
            "DELETE FROM symbols WHERE file_path = ?1 AND file_hash = ?2
             AND NOT EXISTS (SELECT 1 FROM files WHERE path = ?1 AND hash = ?2)",
        )?;
        for (path, hash) in versions {
            drop_version.execute(params![path, hash])?;
        }
        Ok(())
    }

    /// Forget workspaces whose root no longer exists, along with symbols
    /// only they used. Returns the roots removed.
    pub fn prune_missing_workspaces(&mut self) -> SqlResult<Vec<String>> {
        let workspaces: Vec<String> = {
            let mut stmt = self.conn.prepare("SELECT DISTINCT workspace FROM files")?;
            let rows = stmt.query_map([], |r| r.get(0))?;
            rows.collect::<SqlResult<_>>()?
        };
        let missing: Vec<String> = workspaces
            .into_iter()
            .filter(|w| !Path::new(w).exists())
            .collect();
        if missing.is_empty() {
            return Ok(missing);
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        for workspace in &missing {
            let versions: Vec<(String, String)> = {
                let mut stmt = tx.prepare("SELECT path, hash FROM files WHERE workspace = ?")?;
                let rows = stmt.query_map(params![workspace], |r| Ok((r.get(0)?, r.get(1)?)))?;
                rows.collect::<SqlResult<_>>()?
            };
            tx.execute("DELETE FROM files WHERE workspace = ?", params![workspace])?;
            Self::drop_unused_versions(&tx, &versions)?;
        }
        tx.commit()?;
        Ok(missing)
    }

    /// Search one workspace using simsimd L2².
    pub fn search(
        &self,
        query_embedding: &[f32],
        top_k: i32,
        workspace: &str,
        language: Option<&str>,
        kind: Option<&str>,
        path_prefix: Option<&str>,
    ) -> SqlResult<Vec<SearchResult>> {
        let mut where_clauses = vec!["f.workspace = ?"];
        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> =
            vec![Box::new(workspace.to_string())];

        if let Some(prefix) = path_prefix {
            // The file itself, or paths under `prefix/`, which sort between
            // "prefix/" and "prefix0" ('0' follows '/'). This uses the
            // primary key without LIKE's wildcard characters.
            where_clauses.push("(f.path = ? OR (f.path >= ? AND f.path < ?))");
            param_values.push(Box::new(prefix.to_string()));
            param_values.push(Box::new(format!("{}/", prefix)));
            param_values.push(Box::new(format!("{}0", prefix)));
        }
        if let Some(lang) = language {
            where_clauses.push("s.language = ?");
            param_values.push(Box::new(lang.to_string()));
        }
        if let Some(k) = kind {
            where_clauses.push("s.kind = ?");
            param_values.push(Box::new(k.to_string()));
        }

        let sql = format!(
            "SELECT s.file_path, s.line, s.name, s.kind, s.language, s.end_line, s.signature, s.embedding
             FROM files f
             JOIN symbols s ON s.file_path = f.path AND s.file_hash = f.hash
             WHERE {}",
            where_clauses.join(" AND ")
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|p| p.as_ref()).collect();
        let mut rows = stmt.query(params_ref.as_slice())?;

        let top_k = top_k.max(0) as usize;
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);

        while let Some(row) = rows.next()? {
            let blob = row.get_ref(7)?.as_blob()?;
            let emb: &[f32] = bytemuck::cast_slice(blob);
            let dist = f32::l2sq(query_embedding, emb).unwrap_or(f64::MAX);

            if heap.len() < top_k || heap.peek().is_some_and(|worst| dist < worst.dist) {
                if heap.len() == top_k {
                    heap.pop();
                }
                heap.push(HeapItem {
                    dist,
                    file_path: row.get(0)?,
                    line: row.get(1)?,
                    name: row.get(2)?,
                    kind: row.get(3)?,
                    language: row.get(4)?,
                    end_line: row.get(5)?,
                    signature: row.get(6)?,
                });
            }
        }

        let mut results: Vec<_> = heap.into_vec();
        results.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());

        Ok(results
            .into_iter()
            .map(|item| SearchResult {
                file_path: item.file_path,
                name: item.name,
                kind: item.kind,
                language: item.language,
                line: item.line,
                end_line: item.end_line,
                signature: item.signature,
                score: 1.0 - (item.dist / 2.0),
            })
            .collect())
    }

    pub fn get_stats(&self, workspace: &str) -> SqlResult<Stats> {
        let (file_count, symbol_count) = self.conn.query_row(
            "SELECT count(*), coalesce(sum(symbol_count), 0) FROM files WHERE workspace = ?",
            params![workspace],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let workspace_count =
            self.conn
                .query_row("SELECT count(DISTINCT workspace) FROM files", [], |r| {
                    r.get(0)
                })?;
        let stored_symbol_count = self
            .conn
            .query_row("SELECT count(*) FROM symbols", [], |r| r.get(0))?;
        Ok(Stats {
            file_count,
            symbol_count,
            workspace_count,
            stored_symbol_count,
        })
    }
}

// ─── Commit history ────────────────────────────────────────────────────

impl SearchDB {
    pub fn get_meta(&self, key: &str) -> SqlResult<Option<String>> {
        self.conn
            .query_row("SELECT value FROM meta WHERE key = ?", params![key], |r| r.get(0))
            .optional()
    }

    pub fn set_meta(&mut self, key: &str, value: &str) -> SqlResult<()> {
        self.conn
            .execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", params![key, value])
            .map(|_| ())
    }

    pub fn commit_hashes(&self) -> SqlResult<std::collections::HashSet<String>> {
        let mut stmt = self.conn.prepare("SELECT hash FROM commits")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        rows.collect()
    }

    pub fn insert_commits(&mut self, commits: &[CommitRow]) -> SqlResult<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut insert = tx.prepare_cached(
                "INSERT OR REPLACE INTO commits (hash, author, date, title, body, embedding)
                 VALUES (?, ?, ?, ?, ?, ?)",
            )?;
            let mut clear_files = tx.prepare_cached("DELETE FROM commit_files WHERE hash = ?")?;
            let mut insert_file =
                tx.prepare_cached("INSERT OR IGNORE INTO commit_files (hash, path) VALUES (?, ?)")?;
            for c in commits {
                let embedding: &[u8] = bytemuck::cast_slice(&c.embedding);
                insert.execute(params![c.hash, c.author, c.date, c.title, c.body, embedding])?;
                clear_files.execute(params![c.hash])?;
                for path in &c.files {
                    insert_file.execute(params![c.hash, path])?;
                }
            }
        }
        tx.commit()
    }

    /// Forget which trunk tip the commit index matches, before a rebuild.
    pub fn clear_commit_tip(&mut self) -> SqlResult<()> {
        self.conn
            .execute(
                "DELETE FROM meta WHERE key IN ('commits_trunk', 'commits_tip')",
                [],
            )
            .map(|_| ())
    }

    /// Finish a commit indexing run atomically: if the stored tip is still
    /// `expected_tip` (no concurrent run finished first), delete commits not
    /// in `keep` (when given) and record the new trunk and tip. Returns how
    /// many commits were deleted. If another run got there first, change
    /// nothing; the next run reconciles from that run's tip.
    pub fn finalize_commits(
        &mut self,
        expected_tip: Option<&str>,
        keep: Option<&std::collections::HashSet<String>>,
        trunk: &str,
        tip: &str,
    ) -> SqlResult<usize> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current: Option<String> = tx
            .query_row(
                "SELECT value FROM meta WHERE key = 'commits_tip'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if current.as_deref() != expected_tip {
            return Ok(0);
        }
        let mut removed = 0;
        if let Some(keep) = keep {
            let gone: Vec<String> = {
                let mut stmt = tx.prepare("SELECT hash FROM commits")?;
                let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
                rows.filter(|h| h.as_ref().map_or(true, |h| !keep.contains(h)))
                    .collect::<SqlResult<_>>()?
            };
            for hash in &gone {
                tx.execute("DELETE FROM commits WHERE hash = ?", params![hash])?;
                tx.execute("DELETE FROM commit_files WHERE hash = ?", params![hash])?;
            }
            removed = gone.len();
        }
        for (key, value) in [("commits_trunk", trunk), ("commits_tip", tip)] {
            tx.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                params![key, value],
            )?;
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn commit_count(&self) -> SqlResult<i64> {
        self.conn.query_row("SELECT count(*) FROM commits", [], |r| r.get(0))
    }

    /// Rank commits by L2² distance to the query. Optional filters: commits
    /// touching `path` (a file, or anything under a directory), an author
    /// name containing `author`, an author date on or after `since`
    /// (compared as ISO 8601 text, so `2026-11` and `2026-11-15` work).
    pub fn search_commits(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        path: Option<&str>,
        author: Option<&str>,
        since: Option<&str>,
    ) -> SqlResult<Vec<CommitResult>> {
        let mut where_clauses: Vec<&str> = Vec::new();
        let mut values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        if let Some(p) = path {
            where_clauses.push(
                "EXISTS (SELECT 1 FROM commit_files f WHERE f.hash = c.hash
                         AND (f.path = ? OR (f.path >= ? AND f.path < ?)))",
            );
            values.push(Box::new(p.to_string()));
            values.push(Box::new(format!("{p}/")));
            values.push(Box::new(format!("{p}0")));
        }
        if let Some(a) = author {
            // instr, not LIKE: % and _ in a name are literal.
            where_clauses.push("instr(lower(c.author), lower(?)) > 0");
            values.push(Box::new(a.to_string()));
        }
        if let Some(d) = since {
            where_clauses.push("c.date >= ?");
            values.push(Box::new(d.to_string()));
        }
        let sql = format!(
            "SELECT c.hash, c.embedding FROM commits c {}",
            if where_clauses.is_empty() {
                String::new()
            } else {
                format!("WHERE {}", where_clauses.join(" AND "))
            }
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::types::ToSql> = values.iter().map(|v| v.as_ref()).collect();
        let mut rows = stmt.query(refs.as_slice())?;
        let mut scored: Vec<(f64, String)> = Vec::new();
        while let Some(row) = rows.next()? {
            let blob = row.get_ref(1)?.as_blob()?;
            let emb: Vec<f32> = blob
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            let dist = f32::l2sq(query_embedding, &emb).unwrap_or(f64::MAX);
            scored.push((dist, row.get(0)?));
        }
        scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);

        let mut detail = self.conn.prepare_cached(
            "SELECT author, date, title, body FROM commits WHERE hash = ?",
        )?;
        let mut files = self
            .conn
            .prepare_cached("SELECT path FROM commit_files WHERE hash = ? ORDER BY path")?;
        let mut results = Vec::new();
        for (dist, hash) in scored {
            // A concurrent rebuild may have dropped it since the scan.
            let Some((author, date, title, body)) = detail
                .query_row(params![hash], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })
                .optional()?
            else {
                continue;
            };
            let files = files
                .query_map(params![hash], |r| r.get(0))?
                .collect::<SqlResult<Vec<String>>>()?;
            results.push(CommitResult {
                hash,
                author,
                date,
                title,
                body,
                files,
                score: 1.0 - dist / 2.0,
            });
        }
        Ok(results)
    }
}

// ─── Top-K heap item ───────────────────────────────────────────────────

struct HeapItem {
    dist: f64,
    file_path: String,
    name: String,
    kind: String,
    language: String,
    line: i32,
    end_line: Option<i32>,
    signature: Option<String>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}
