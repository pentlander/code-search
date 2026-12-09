//! code-search: Standalone CLI for semantic code search and tree-sitter navigation.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Parser as ClapParser, Subcommand};

use code_search::db::SearchDB;
use code_search::history;
use code_search::indexer::{self, IndexOptions, IndexStats};
use code_search::model::Embedder;
use code_search::nav::{self, Categories, InspectOptions, InspectTarget, Role};
use code_search::parser::ParserCache;
use code_search::search::multi_query_search;
use code_search::symbols::{extract_symbols, format_outline, format_symbols, ExtractOptions};
use code_search::walker::collect_files;
use code_search::workspace::Workspace;

const DEFAULT_MAX_LINES: usize = 2000;
const DEFAULT_MAX_BYTES: usize = 50 * 1024;

// ─── CLI structure ─────────────────────────────────────────────────────

#[derive(ClapParser)]
#[command(name = "code-search", about = "Semantic code search and tree-sitter navigation")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Incremental index a directory for semantic search
    Index {
        /// Directory to index (default: current directory)
        #[arg(long, default_value = ".")]
        path: String,

        /// SQLite database (default: $CODE_SEARCH_DB, else one per repository in ~/.cache/semantic-search/indexes)
        #[arg(long)]
        db: Option<String>,

        /// Force full rebuild (ignore incremental cache)
        #[arg(long)]
        force: bool,

        /// Index the upstream trunk's commit history instead of source files
        #[arg(long)]
        commits: bool,

        /// With --commits: the trunk ref (default: origin/HEAD, else origin/main or origin/master)
        #[arg(long)]
        trunk: Option<String>,
    },

    /// Semantic search over the upstream trunk's commits (title, message and files touched)
    Commits {
        /// Search queries (multiple queries are merged and deduplicated)
        queries: Vec<String>,

        /// Only commits that touched this file or directory
        #[arg(long)]
        path: Option<String>,

        /// Only commits whose author name contains this text
        #[arg(long)]
        author: Option<String>,

        /// Only commits authored on or after this date (YYYY-MM-DD, or a prefix such as YYYY-MM)
        #[arg(long)]
        since: Option<String>,

        /// Number of results to return
        #[arg(long, default_value = "10")]
        top_k: usize,

        /// Minimum similarity score 0-1
        #[arg(long, default_value = "0.0")]
        threshold: f64,

        /// Trunk ref to index (default: origin/HEAD, else origin/main or origin/master)
        #[arg(long)]
        trunk: Option<String>,

        /// Stop embedding new commits after this many seconds and search what is
        /// indexed; the next search continues
        #[arg(long, value_name = "SECONDS")]
        index_budget: Option<f64>,

        /// SQLite database (default: $CODE_SEARCH_DB, else one per repository in ~/.cache/semantic-search/indexes)
        #[arg(long)]
        db: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Semantic search using natural language queries
    Search {
        /// Search queries (multiple queries are merged and deduplicated)
        queries: Vec<String>,

        /// Directory to search (default: current directory)
        #[arg(long, default_value = ".")]
        path: String,

        /// Number of results to return
        #[arg(long, default_value = "25")]
        top_k: i32,

        /// Minimum similarity score 0-1
        #[arg(long, default_value = "0.0")]
        threshold: f64,

        /// Filter by language
        #[arg(long)]
        language: Option<String>,

        /// Filter by symbol kind
        #[arg(long)]
        kind: Option<String>,

        /// Stop indexing new or modified files after this many seconds and
        /// search what is indexed; the next search continues
        #[arg(long, value_name = "SECONDS")]
        index_budget: Option<f64>,

        /// SQLite database (default: $CODE_SEARCH_DB, else one per repository in ~/.cache/semantic-search/indexes)
        #[arg(long)]
        db: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Analyze code structure using tree-sitter (like code_nav)
    Symbols {
        /// File or directory path to analyze
        path: String,

        /// "outline" (tree), "symbols" (flat list), "inspect" (inside one
        /// symbol) or "scope" (enclosing symbols at a line)
        #[arg(long, default_value = "outline",
              value_parser = ["outline", "symbols", "inspect", "scope"])]
        action: String,

        /// 1-based line: required for scope; selects the symbol for inspect
        #[arg(long)]
        line: Option<usize>,

        /// 1-based column on --line, for an exact position
        #[arg(long, requires = "line")]
        column: Option<usize>,

        /// Symbol to inspect, optionally qualified ("Type::method" or "Type.method")
        #[arg(long, conflicts_with = "line")]
        symbol: Option<String>,

        /// Inspect: maximum nesting depth of reported items (default 3).
        /// Outline/symbols: maximum symbol nesting depth, 0 = top level only
        #[arg(long)]
        depth: Option<usize>,

        /// Inspect: comma-separated categories (control_flow, calls, locals, nested_symbols)
        #[arg(long)]
        include: Option<String>,

        /// Filter by symbol kind
        #[arg(long)]
        kind: Option<String>,

        /// Regex pattern to filter symbols by name
        #[arg(long)]
        name_pattern: Option<String>,

        /// Include function/method signatures
        #[arg(long)]
        signatures: bool,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Find all occurrences of an identifier in code
    FindIdents {
        /// Identifier name to search for (exact match)
        name: String,

        /// File or directory to search in
        path: String,

        /// Lines of context around each match
        #[arg(long, default_value = "0")]
        context: usize,

        /// Only report this syntactic role
        #[arg(long, value_parser = Role::ALL)]
        role: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Show index statistics
    Stats {
        /// Directory to check (default: current directory)
        #[arg(long, default_value = ".")]
        path: String,

        /// SQLite database (default: $CODE_SEARCH_DB, else one per repository in ~/.cache/semantic-search/indexes)
        #[arg(long)]
        db: Option<String>,
    },
}

// ─── Helpers ───────────────────────────────────────────────────────────

/// Resolve `path`, the workspace containing it, and its repository's
/// index database (shared by all of the repository's workspaces).
fn locate(path: &str, db_arg: Option<&str>) -> Result<(PathBuf, Workspace, PathBuf), String> {
    let target_dir = std::fs::canonicalize(path)
        .map_err(|e| format!("Cannot resolve path {}: {}", path, e))?;
    let workspace = Workspace::locate(&target_dir);
    let db_path = match db_arg
        .map(str::to_string)
        .or_else(|| std::env::var("CODE_SEARCH_DB").ok().filter(|p| !p.is_empty()))
    {
        Some(p) => PathBuf::from(p),
        None => workspace.db_path(&cache_dir().join("indexes")),
    };
    Ok((target_dir, workspace, db_path))
}

/// `path` relative to the workspace root, without requiring it to exist
/// (history can name deleted files). The longest existing ancestor is
/// canonicalized, so /tmp vs /private/tmp style aliases still match.
/// `None` for the workspace root itself.
fn repo_relative(workspace: &Workspace, path: &str) -> Result<Option<String>, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("No current directory: {e}"))?;
    let mut abs = PathBuf::new();
    for part in cwd.join(path).components() {
        match part {
            std::path::Component::ParentDir => {
                abs.pop();
            }
            std::path::Component::CurDir => {}
            other => abs.push(other),
        }
    }
    let mut existing = abs.as_path();
    let mut rest: Vec<&std::ffi::OsStr> = Vec::new();
    while !existing.exists() {
        rest.push(existing.file_name().unwrap_or_default());
        existing = existing.parent().unwrap_or(Path::new("/"));
    }
    let mut resolved = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    resolved.extend(rest.iter().rev());
    let rel = resolved.strip_prefix(&workspace.root).map_err(|_| {
        format!(
            "--path {path} is outside the workspace {}",
            workspace.root.display()
        )
    })?;
    Ok((!rel.as_os_str().is_empty()).then(|| rel.to_string_lossy().into_owned()))
}

fn cache_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache").join("semantic-search")
}

fn index_with_progress(
    target_dir: &Path,
    workspace: &Workspace,
    db: &mut SearchDB,
    embedder: &mut Embedder,
    force: bool,
    budget: Option<Duration>,
) -> Result<IndexStats, String> {
    let mut parser_cache = ParserCache::new();
    indexer::index_directory(
        target_dir,
        workspace,
        db,
        embedder,
        &mut parser_cache,
        &IndexOptions {
            force,
            budget,
            on_progress: &|msg| eprintln!("{}", msg),
        },
    )
}

fn model_dir() -> PathBuf {
    cache_dir()
        .join("models")
        .join("CodeRankEmbed-safetensors")
}

fn tokenizer_path() -> PathBuf {
    cache_dir()
        .join("models")
        .join("CodeRankEmbed-onnx-q8")
        .join("tokenizer.json")
}

fn truncate_output(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    let total_bytes = text.len();

    if total_lines <= DEFAULT_MAX_LINES && total_bytes <= DEFAULT_MAX_BYTES {
        return text.to_string();
    }

    let mut output = String::new();
    let mut byte_count = 0;
    let mut line_count = 0;

    for line in &lines {
        if line_count >= DEFAULT_MAX_LINES || byte_count + line.len() > DEFAULT_MAX_BYTES {
            break;
        }
        if line_count > 0 {
            output.push('\n');
            byte_count += 1;
        }
        output.push_str(line);
        byte_count += line.len();
        line_count += 1;
    }

    output.push_str(&format!(
        "\n\n[Output truncated: showing {} of {} lines ({} of {} bytes)]",
        line_count,
        total_lines,
        byte_count,
        total_bytes
    ));
    output
}

// ─── Command implementations ───────────────────────────────────────────

fn parse_budget(index_budget: Option<f64>) -> Result<Option<Duration>, String> {
    index_budget
        .map(|secs| Duration::try_from_secs_f64(secs.max(0.0)))
        .transpose()
        .map_err(|e| format!("Invalid --index-budget: {}", e))
}

fn open_trunk(workspace: &Workspace, trunk: Option<&str>) -> Result<history::Trunk, String> {
    let git_dir = history::git_dir(&workspace.repo_root).ok_or_else(|| {
        format!(
            "No git repository found for {} (commit search needs git, or jj with a git backend)",
            workspace.repo_root.display()
        )
    })?;
    history::resolve_trunk(&git_dir, trunk)
}

fn index_commits_with_progress(
    db: &mut SearchDB,
    embedder: &mut Embedder,
    trunk: &history::Trunk,
    force: bool,
    budget: Option<Duration>,
) -> Result<history::CommitIndexStats, String> {
    history::index_commits(
        db,
        embedder,
        trunk,
        &IndexOptions {
            force,
            budget,
            on_progress: &|msg| eprintln!("{}", msg),
        },
    )
}

fn cmd_index(
    path: &str,
    db_arg: Option<&str>,
    force: bool,
    commits: bool,
    trunk: Option<&str>,
) -> Result<(), String> {
    let (target_dir, workspace, db_path) = locate(path, db_arg)?;
    let mut db = SearchDB::open(&db_path).map_err(|e| format!("DB error: {}", e))?;
    let mut embedder = Embedder::load(&model_dir(), &tokenizer_path())?;

    if commits {
        let trunk = open_trunk(&workspace, trunk)?;
        let stats = index_commits_with_progress(&mut db, &mut embedder, &trunk, force, None)?;
        let total = db.commit_count().map_err(|e| format!("DB error: {}", e))?;
        eprintln!(
            "Commit index for {} complete in {}ms: {} embedded, {} removed, {} total",
            trunk.name, stats.elapsed_ms, stats.commits_embedded, stats.commits_removed, total
        );
        eprintln!("  Database: {}", db_path.display());
        return Ok(());
    }

    let stats = index_with_progress(&target_dir, &workspace, &mut db, &mut embedder, force, None)?;

    eprintln!(
        "Index complete in {}ms: {} files scanned, {} unchanged, {} shared with another version or workspace, {} parsed; {} symbols embedded, {} reused",
        stats.elapsed_ms,
        stats.files_scanned,
        stats.files_unchanged,
        stats.files_linked,
        stats.files_parsed,
        stats.symbols_embedded,
        stats.symbols_reused,
    );
    if stats.files_failed > 0 {
        eprintln!("  {} files could not be read or parsed", stats.files_failed);
    }
    if stats.files_deleted > 0 {
        eprintln!("  {} files removed from index", stats.files_deleted);
    }
    if stats.workspaces_pruned > 0 {
        eprintln!("  {} deleted workspaces forgotten", stats.workspaces_pruned);
    }
    eprintln!("  Database: {}", db_path.display());

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_search(
    queries: &[String],
    path: &str,
    top_k: i32,
    threshold: f64,
    language: Option<&str>,
    kind: Option<&str>,
    index_budget: Option<f64>,
    db_arg: Option<&str>,
    json: bool,
) -> Result<(), String> {
    let (target_dir, workspace, db_path) = locate(path, db_arg)?;
    let mut db = SearchDB::open(&db_path).map_err(|e| format!("DB error: {}", e))?;
    let mut embedder = Embedder::load(&model_dir(), &tokenizer_path())?;

    let budget = parse_budget(index_budget)?;
    let index_stats = index_with_progress(&target_dir, &workspace, &mut db, &mut embedder, false, budget)?;

    // Path prefix for scoping
    let path_prefix = target_dir
        .strip_prefix(&workspace.root)
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().to_string());

    let results = multi_query_search(
        queries,
        top_k,
        threshold,
        &workspace.key(),
        language,
        kind,
        path_prefix.as_deref(),
        &db,
        &mut embedder,
    )?;

    if json {
        let json_results: Vec<serde_json::Value> = results
            .iter()
            .map(|r| {
                serde_json::json!({
                    "file_path": r.file_path,
                    "name": r.name,
                    "kind": r.kind,
                    "language": r.language,
                    "line": r.line,
                    "end_line": r.end_line,
                    "signature": r.signature,
                    "score": r.score,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&json_results).unwrap());
    } else {
        if results.is_empty() {
            let stats = db
                .get_stats(&workspace.key())
                .map_err(|e| format!("DB error: {}", e))?;
            println!(
                "No results (searched {} symbols across {} files)",
                stats.symbol_count, stats.file_count
            );
        } else {
            println!(
                "{:<7} {:<50} Symbol",
                "Score", "File"
            );
            for r in &results {
                let line_range = match r.end_line {
                    Some(el) => format!("{}-{}", r.line, el),
                    None => format!("{}", r.line),
                };
                let file_str = format!("{}:{}", r.file_path, line_range);
                let sig = r.signature.as_deref().unwrap_or(&r.name);
                println!("{:<7.2} {:<50} {}", r.score, file_str, sig);
            }
        }
    }

    // Last on stderr, where the pi adapter looks for it.
    if index_stats.files_remaining > 0 {
        eprintln!(
            "Index incomplete: {} new or modified files are not indexed yet, so results may miss them. Search again to continue indexing.",
            index_stats.files_remaining
        );
    }

    Ok(())
}

/// Flags that only `inspect` and `scope` take.
struct NavArgs<'a> {
    line: Option<usize>,
    column: Option<usize>,
    symbol: Option<&'a str>,
    depth: Option<usize>,
    include: Option<&'a str>,
}

fn cmd_symbols(
    path: &str,
    action: &str,
    kind: Option<&str>,
    name_pattern: Option<&str>,
    signatures: bool,
    nav_args: NavArgs,
    _json: bool,
) -> Result<(), String> {
    let abs_path =
        std::fs::canonicalize(path).map_err(|e| format!("Path not found: {}: {}", path, e))?;

    if action == "inspect" || action == "scope" {
        if kind.is_some() || name_pattern.is_some() {
            return Err("--kind and --name-pattern apply only to outline and symbols".to_string());
        }
        return cmd_navigate(path, &abs_path, action, signatures, &nav_args);
    }
    if nav_args.line.is_some()
        || nav_args.column.is_some()
        || nav_args.symbol.is_some()
        || nav_args.include.is_some()
    {
        return Err(
            "--line, --column, --symbol and --include apply only to inspect and scope".to_string(),
        );
    }

    let mut parser_cache = ParserCache::new();

    let metadata = std::fs::metadata(&abs_path)
        .map_err(|e| format!("Cannot stat {}: {}", path, e))?;

    if metadata.is_dir() {
        let has_filter = kind.is_some() || name_pattern.is_some();
        let max_files = if has_filter { 10000 } else { 200 };
        let result = collect_files(&abs_path, max_files);
        let cwd = std::env::current_dir().unwrap_or_else(|_| abs_path.clone());

        let mut sections = Vec::new();

        for file in &result.found {
            match parser_cache.parse_file(file) {
                Ok(parse_result) => {
                    let opts = ExtractOptions {
                        signatures,
                        kind: kind.map(|s| s.to_string()),
                        name_pattern: name_pattern.map(|s| s.to_string()),
                        top_level_only: true,
                        max_depth: Some(nav_args.depth.unwrap_or(2)),
                    };

                    let syms = extract_symbols(
                        &parse_result.tree,
                        parse_result.language.grammar,
                        &parse_result.source,
                        &opts,
                    );
                    if syms.is_empty() {
                        continue;
                    }
                    let rel_path = file
                        .strip_prefix(&cwd)
                        .unwrap_or(file)
                        .to_string_lossy();

                    let formatted = if action == "outline" {
                        format_outline(&syms, signatures)
                    } else {
                        format_symbols(&syms, signatures)
                    };

                    sections.push(format!(
                        "── {} ({}) ──\n{}",
                        rel_path, parse_result.language.name, formatted
                    ));
                }
                Err(_) => continue,
            }
        }

        let output = sections.join("\n\n");
        let truncated = truncate_output(&output);
        println!("{}", truncated);

        if result.skipped > 0 {
            eprintln!(
                "[Scanned {} of {} files. {} skipped (limit: {})]",
                result.found.len(),
                result.found.len() + result.skipped,
                result.skipped,
                max_files
            );
        }
    } else {
        let parse_result = parser_cache.parse_file(&abs_path)?;

        let opts = ExtractOptions {
            signatures,
            kind: kind.map(|s| s.to_string()),
            name_pattern: name_pattern.map(|s| s.to_string()),
            max_depth: nav_args.depth,
            ..Default::default()
        };

        let syms = extract_symbols(
            &parse_result.tree,
            parse_result.language.grammar,
            &parse_result.source,
            &opts,
        );

        let output = if action == "outline" {
            format_outline(&syms, signatures)
        } else {
            format_symbols(&syms, signatures)
        };

        if output.trim().is_empty() {
            let filters = [
                kind.map(|k| format!("kind=\"{}\"", k)),
                name_pattern.map(|p| format!("namePattern=\"{}\"", p)),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(", ");
            if !filters.is_empty() {
                println!("No symbols matching {} found in {}", filters, path);
            } else {
                println!("No symbols found in {}", path);
            }
        } else {
            let truncated = truncate_output(&output);
            println!("{}", truncated);
        }
    }

    Ok(())
}

fn cmd_navigate(
    path: &str,
    abs_path: &Path,
    action: &str,
    signatures: bool,
    args: &NavArgs,
) -> Result<(), String> {
    if abs_path.is_dir() {
        return Err(format!(
            "{} needs a file, not a directory: {}",
            action, path
        ));
    }
    let mut parser_cache = ParserCache::new();
    let parsed = parser_cache.parse_file(abs_path)?;
    let grammar = parsed.language.grammar;

    let output = if action == "scope" {
        if args.symbol.is_some() || args.depth.is_some() || args.include.is_some() {
            return Err("scope takes only --line and --column".to_string());
        }
        let line = args.line.ok_or("scope needs --line")?;
        nav::scope(
            &parsed.tree,
            grammar,
            &parsed.source,
            line,
            args.column,
            signatures,
        )?
    } else {
        let target = match (args.line, args.symbol) {
            (Some(line), None) => InspectTarget::Line {
                line,
                column: args.column,
            },
            (None, Some(symbol)) => InspectTarget::Symbol(symbol),
            _ => return Err("inspect needs exactly one of --line or --symbol".to_string()),
        };
        let include = match args.include {
            Some(list) => Categories::parse(list)?,
            None => Categories::all(),
        };
        nav::inspect(
            &parsed.tree,
            grammar,
            &parsed.source,
            path,
            target,
            &InspectOptions {
                depth: args.depth.unwrap_or(3),
                include,
                signatures,
            },
        )?
    };
    println!("{}", truncate_output(&output));
    Ok(())
}

/// A name search filters its own output and skips files without the name
/// before parsing, so it can scan far more than an unfiltered outline.
const FIND_IDENTS_MAX_FILES: usize = 100_000;

fn cmd_find_idents(
    name: &str,
    path: &str,
    context: usize,
    role: Option<&str>,
    _json: bool,
) -> Result<(), String> {
    let role = role.and_then(Role::parse);
    let abs_path =
        std::fs::canonicalize(path).map_err(|e| format!("Path not found: {}: {}", path, e))?;

    let mut parser_cache = ParserCache::new();
    let cwd = std::env::current_dir().unwrap_or_else(|_| abs_path.clone());
    let rel = |file: &Path| {
        file.strip_prefix(&cwd)
            .unwrap_or(file)
            .to_string_lossy()
            .to_string()
    };

    let (files, skipped) = if abs_path.is_dir() {
        let result = collect_files(&abs_path, FIND_IDENTS_MAX_FILES);
        (result.found, result.skipped)
    } else {
        (vec![abs_path.clone()], 0)
    };
    let single_file = !abs_path.is_dir();

    let mut lines = Vec::new();
    let mut total = 0;
    let mut file_count = 0;
    // Roles the --role filter hid, so an empty result can say what exists.
    let mut other_roles: std::collections::BTreeMap<&str, usize> = Default::default();
    for file in &files {
        // Most files cannot contain the name; skip them before parsing.
        if !single_file
            && !std::fs::read(file)
                .is_ok_and(|bytes| String::from_utf8_lossy(&bytes).contains(name))
        {
            continue;
        }
        let parsed = match parser_cache.parse_file(file) {
            Ok(p) => p,
            // An explicitly named file must parse; directory scans skip what they cannot.
            Err(e) if single_file => return Err(e),
            Err(_) => continue,
        };
        if parsed.language.grammar == "markdown" {
            continue;
        }
        let (hits, others): (Vec<nav::IdentMatch>, Vec<nav::IdentMatch>) =
            nav::find_identifiers(&parsed.tree, parsed.language.grammar, &parsed.source, name)
                .into_iter()
                .partition(|m| role.is_none_or(|r| m.role == r));
        for m in others {
            *other_roles.entry(m.role.as_str()).or_default() += 1;
        }
        if hits.is_empty() {
            continue;
        }
        let source_lines: Vec<&str> = parsed.source.lines().collect();
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(rel(file));
        for (i, m) in hits.iter().enumerate() {
            let tag = match &m.scope {
                Some(scope) => format!("[{} in {}]", m.role.as_str(), scope),
                None => format!("[{}]", m.role.as_str()),
            };
            if context == 0 {
                let text = source_lines.get(m.line - 1).map(|l| l.trim()).unwrap_or("");
                lines.push(format!("  {}:{}  {}  {}", m.line, m.col, tag, text));
                continue;
            }
            if i > 0 {
                lines.push("  --".to_string());
            }
            lines.push(format!("  {}:{}  {}", m.line, m.col, tag));
            let first = m.line.saturating_sub(context).max(1);
            let last = (m.line + context).min(source_lines.len());
            for n in first..=last {
                let marker = if n == m.line { ">" } else { " " };
                let text = source_lines.get(n - 1).map(|l| l.trim_end()).unwrap_or("");
                lines.push(format!("{} {}:  {}", marker, n, text));
            }
        }
        total += hits.len();
        file_count += 1;
    }

    let role_note = role
        .map(|r| format!(" with role {}", r.as_str()))
        .unwrap_or_default();
    if total == 0 {
        println!(
            "No occurrences of \"{}\"{} found in {}",
            name, role_note, path
        );
        if !other_roles.is_empty() {
            let listed: Vec<String> = other_roles
                .iter()
                .map(|(r, n)| format!("{} {}", n, r))
                .collect();
            println!("Other roles: {}.", listed.join(", "));
            if role == Some(Role::Write) && other_roles.contains_key("declaration") {
                println!(
                    "Initializations such as `x := v`, `let x = v` and `const x = v` count as declarations."
                );
            }
        }
    } else {
        println!("{}", truncate_output(&lines.join("\n")));
        eprintln!(
            "{} {} across {} {}{}",
            total,
            if total == 1 {
                "occurrence"
            } else {
                "occurrences"
            },
            file_count,
            if file_count == 1 { "file" } else { "files" },
            role.map(|r| format!(" (role: {})", r.as_str()))
                .unwrap_or_default()
        );
    }
    if skipped > 0 {
        eprintln!(
            "[Scanned {} of {} files. {} skipped (limit: {})]",
            files.len(),
            files.len() + skipped,
            skipped,
            FIND_IDENTS_MAX_FILES
        );
    }
    Ok(())
}

fn cmd_stats(path: &str, db_arg: Option<&str>) -> Result<(), String> {
    let (_, workspace, db_path) = locate(path, db_arg)?;

    if !db_path.exists() {
        println!("No index found at {}", db_path.display());
        println!("Run `code-search index` to create one.");
        return Ok(());
    }

    let db = SearchDB::open(&db_path).map_err(|e| format!("DB error: {}", e))?;
    let stats = db
        .get_stats(&workspace.key())
        .map_err(|e| format!("DB error: {}", e))?;

    println!("Index: {}", db_path.display());
    println!("Workspace: {}", workspace.root.display());
    println!("Files: {}", stats.file_count);
    println!("Symbols: {}", stats.symbol_count);
    println!(
        "Stored across {} workspace{}: {} symbols",
        stats.workspace_count,
        if stats.workspace_count == 1 { "" } else { "s" },
        stats.stored_symbol_count
    );
    let commits = db.commit_count().map_err(|e| format!("DB error: {}", e))?;
    if commits > 0 {
        let trunk = db.get_meta("commits_trunk").ok().flatten().unwrap_or_default();
        let tip = db.get_meta("commits_tip").ok().flatten().unwrap_or_default();
        println!(
            "Commits: {} from {} at {}",
            commits,
            trunk,
            &tip[..tip.len().min(10)]
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_commits(
    queries: &[String],
    path: Option<&str>,
    author: Option<&str>,
    since: Option<&str>,
    top_k: usize,
    threshold: f64,
    trunk: Option<&str>,
    index_budget: Option<f64>,
    db_arg: Option<&str>,
    json: bool,
) -> Result<(), String> {
    if queries.is_empty() {
        return Err("Give at least one query".to_string());
    }
    if let Some(d) = since {
        let shape_ok = d.len() >= 4
            && d.len() <= 10
            && d.chars().enumerate().all(|(i, c)| {
                if i == 4 || i == 7 {
                    c == '-'
                } else {
                    c.is_ascii_digit()
                }
            })
            && ![5, 6, 8, 9].contains(&d.len());
        if !shape_ok {
            return Err(format!(
                "--since takes a date: YYYY, YYYY-MM or YYYY-MM-DD (got {d:?})"
            ));
        }
    }
    let (_, workspace, db_path) = locate(".", db_arg)?;
    // Without --path, search the whole history whatever the current directory.
    let path_filter = match path {
        Some(p) => repo_relative(&workspace, p)?,
        None => None,
    };
    let trunk = open_trunk(&workspace, trunk)?;
    let mut db = SearchDB::open(&db_path).map_err(|e| format!("DB error: {}", e))?;
    let mut embedder = Embedder::load(&model_dir(), &tokenizer_path())?;
    let stats =
        index_commits_with_progress(&mut db, &mut embedder, &trunk, false, parse_budget(index_budget)?)?;

    let query_vectors = embedder.embed(queries, true)?;
    let mut best: std::collections::HashMap<String, code_search::db::CommitResult> =
        std::collections::HashMap::new();
    for qv in &query_vectors {
        let results = db
            .search_commits(qv, top_k, path_filter.as_deref(), author, since)
            .map_err(|e| format!("Search error: {}", e))?;
        for r in results {
            if best.get(&r.hash).is_none_or(|b| r.score > b.score) {
                best.insert(r.hash.clone(), r);
            }
        }
    }
    let mut results: Vec<_> = best.into_values().filter(|r| r.score >= threshold).collect();
    results.sort_by(|a, b| b.score.total_cmp(&a.score));
    results.truncate(top_k);

    let summary = |body: &str| {
        let para = history::first_paragraph(body);
        match para.char_indices().nth(200) {
            Some((i, _)) => format!("{}…", &para[..i]),
            None => para,
        }
    };
    if json {
        let rows: Vec<serde_json::Value> = results
            .iter()
            .map(|r| {
                serde_json::json!({
                    "hash": r.hash,
                    "date": r.date,
                    "author": r.author,
                    "title": r.title,
                    "summary": summary(&r.body),
                    "dirs": history::dir_summary(&r.files, 6),
                    "files_changed": r.files.len(),
                    "score": r.score,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    } else if results.is_empty() {
        let total = db.commit_count().map_err(|e| format!("DB error: {}", e))?;
        println!("No results (searched {} commits on {})", total, trunk.name);
    } else {
        for r in &results {
            println!(
                "{:.2}  {}  {}  {}  {}",
                r.score,
                &r.hash[..r.hash.len().min(10)],
                &r.date[..r.date.len().min(10)],
                r.author,
                r.title
            );
            let s = summary(&r.body);
            if !s.is_empty() {
                println!("      {}", s);
            }
            println!("      Changed: {}", history::dir_summary(&r.files, 6));
        }
    }

    if stats.commits_remaining > 0 {
        eprintln!(
            "Index incomplete: {} trunk commits are not indexed yet, so results may miss them. Search again to continue indexing.",
            stats.commits_remaining
        );
    }
    Ok(())
}

// ─── Main ──────────────────────────────────────────────────────────────

fn main() {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Index {
            path,
            db,
            force,
            commits,
            trunk,
        } => cmd_index(&path, db.as_deref(), force, commits, trunk.as_deref()),
        Commands::Commits {
            queries,
            path,
            author,
            since,
            top_k,
            threshold,
            trunk,
            index_budget,
            db,
            json,
        } => cmd_commits(
            &queries,
            path.as_deref(),
            author.as_deref(),
            since.as_deref(),
            top_k,
            threshold,
            trunk.as_deref(),
            index_budget,
            db.as_deref(),
            json,
        ),
        Commands::Search {
            queries,
            path,
            top_k,
            threshold,
            language,
            kind,
            index_budget,
            db,
            json,
        } => cmd_search(
            &queries,
            &path,
            top_k,
            threshold,
            language.as_deref(),
            kind.as_deref(),
            index_budget,
            db.as_deref(),
            json,
        ),
        Commands::Symbols {
            path,
            action,
            line,
            column,
            symbol,
            depth,
            include,
            kind,
            name_pattern,
            signatures,
            json,
        } => cmd_symbols(
            &path,
            &action,
            kind.as_deref(),
            name_pattern.as_deref(),
            signatures,
            NavArgs {
                line,
                column,
                symbol: symbol.as_deref(),
                depth,
                include: include.as_deref(),
            },
            json,
        ),
        Commands::FindIdents {
            name,
            path,
            context,
            role,
            json,
        } => cmd_find_idents(&name, &path, context, role.as_deref(), json),
        Commands::Stats { path, db } => cmd_stats(&path, db.as_deref()),
    };

    if let Err(e) = result {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
