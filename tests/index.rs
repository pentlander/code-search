//! Index sharing across workspaces, incremental skips, and resumable
//! indexing. A bag-of-words embedder stands in for the model.

use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use code_search::db::{FileRow, SearchDB, SymbolRow};
use code_search::indexer::{index_directory, Embed, IndexOptions, IndexStats};
use code_search::parser::ParserCache;
use code_search::search::multi_query_search;
use code_search::workspace::Workspace;

/// Hashes each word of the text into one of 768 dimensions and normalizes,
/// so texts sharing words score close together. Counts texts embedded.
#[derive(Default)]
struct WordEmbedder {
    embedded: Cell<usize>,
}

impl Embed for WordEmbedder {
    fn embed(&mut self, texts: &[String], is_query: bool) -> Result<Vec<Vec<f32>>, String> {
        if !is_query {
            self.embedded.set(self.embedded.get() + texts.len());
        }
        Ok(texts
            .iter()
            .map(|text| {
                let mut v = vec![0f32; 768];
                for word in text
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                {
                    let h = word
                        .to_lowercase()
                        .bytes()
                        .fold(1469598103934665603u64, |h, b| {
                            (h ^ b as u64).wrapping_mul(1099511628211)
                        });
                    v[(h % 768) as usize] += 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                v.iter().map(|x| x / norm).collect()
            })
            .collect())
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("code-search-{}-{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::canonicalize(dir).unwrap()
}

fn write(path: &Path, contents: impl AsRef<[u8]>) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

/// A colocated jj + git main checkout.
fn main_checkout(root: &Path) {
    fs::create_dir_all(root.join(".jj/repo")).unwrap();
    fs::create_dir_all(root.join(".git")).unwrap();
}

/// A secondary jj workspace whose `.jj/repo` points at `main`.
fn jj_workspace(root: &Path, main: &Path) {
    let store = main.join(".jj/repo");
    write(&root.join(".jj/repo"), store.to_string_lossy().as_bytes());
}

const A: &str = "package demo\n\nfunc ParseConfig(path string) error {\n\treturn nil\n}\n";
const B: &str = "package demo\n\nfunc OpenSocket(addr string) error {\n\treturn nil\n}\n";
const B_EDITED: &str = "package demo\n\nfunc OpenSocket(addr string) error {\n\treturn nil\n}\n\nfunc RetryWithBackoff(n int) error {\n\treturn nil\n}\n";
const C: &str = "package demo\n\nfunc RenderTemplate(name string) string {\n\treturn name\n}\n";

fn index(
    ws: &Workspace,
    db: &mut SearchDB,
    embedder: &mut WordEmbedder,
    budget: Option<Duration>,
) -> IndexStats {
    index_directory(
        &ws.root,
        ws,
        db,
        embedder,
        &mut ParserCache::new(),
        &IndexOptions {
            force: false,
            budget,
            on_progress: &|_| {},
        },
    )
    .unwrap()
}

fn top_names(
    ws: &Workspace,
    db: &SearchDB,
    embedder: &mut WordEmbedder,
    query: &str,
) -> Vec<String> {
    multi_query_search(
        &[query.to_string()],
        3,
        0.0,
        &ws.key(),
        None,
        None,
        None,
        db,
        embedder,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.name)
    .collect()
}

#[test]
fn workspaces_and_worktrees_share_the_main_checkout_database() {
    let base = scratch("locate");
    let main = base.join("monorepo");
    main_checkout(&main);
    fs::create_dir_all(main.join("pkg/sub")).unwrap();

    let jj_ws = base.join("feature");
    jj_workspace(&jj_ws, &main);
    // jj writes the store path relative to `.jj`.
    let relative_ws = base.join("relative");
    write(&relative_ws.join(".jj/repo"), "../../monorepo/.jj/repo");

    let git_wt = base.join("worktree");
    fs::create_dir_all(main.join(".git/worktrees/worktree")).unwrap();
    write(&main.join(".git/worktrees/worktree/commondir"), "../..\n");
    write(
        &git_wt.join(".git"),
        format!(
            "gitdir: {}\n",
            main.join(".git/worktrees/worktree").display()
        ),
    );

    let plain = base.join("plain");
    fs::create_dir_all(&plain).unwrap();

    let at_main = Workspace::locate(&main.join("pkg/sub"));
    assert_eq!(at_main.root, main);
    assert_eq!(at_main.repo_root, main);
    for (dir, root) in [
        (&jj_ws, &jj_ws),
        (&relative_ws, &relative_ws),
        (&git_wt, &git_wt),
    ] {
        let ws = Workspace::locate(dir);
        assert_eq!(&ws.root, root);
        assert_eq!(ws.repo_root, main, "{}", dir.display());
    }
    let cache = Path::new("/cache");
    assert_eq!(
        Workspace::locate(&jj_ws).db_path(cache),
        at_main.db_path(cache)
    );
    assert!(at_main
        .db_path(cache)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("monorepo-"));

    let alone = Workspace::locate(&plain);
    assert_eq!(alone.root, plain);
    assert_ne!(alone.db_path(cache), at_main.db_path(cache));
}

#[test]
fn second_workspace_embeds_only_what_differs_and_searches_only_itself() {
    let base = scratch("share");
    let main = base.join("main");
    main_checkout(&main);
    for (name, body) in [("a.go", A), ("b.go", B), ("c.go", C)] {
        write(&main.join(name), body);
    }
    let main_ws = Workspace::locate(&main);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();

    let first = index(&main_ws, &mut db, &mut embedder, None);
    assert_eq!((first.files_parsed, first.symbols_embedded), (3, 3));

    // Nothing changed: the stat check skips every file.
    let again = index(&main_ws, &mut db, &mut embedder, None);
    assert_eq!(again.files_unchanged, 3);
    assert_eq!(
        again.files_parsed + again.files_linked + again.symbols_embedded,
        0
    );

    // A second workspace with one edited file.
    let feature = base.join("feature");
    jj_workspace(&feature, &main);
    for (name, body) in [("a.go", A), ("b.go", B_EDITED), ("c.go", C)] {
        write(&feature.join(name), body);
    }
    let feature_ws = Workspace::locate(&feature);
    let shared = index(&feature_ws, &mut db, &mut embedder, None);
    assert_eq!(shared.files_linked, 2, "{shared:?}");
    assert_eq!(shared.files_parsed, 1);
    // OpenSocket's embedding text is unchanged, so only the new function is embedded.
    assert_eq!((shared.symbols_reused, shared.symbols_embedded), (1, 1));

    assert_eq!(
        top_names(&feature_ws, &db, &mut embedder, "RetryWithBackoff")[0],
        "RetryWithBackoff"
    );
    assert!(!top_names(&main_ws, &db, &mut embedder, "RetryWithBackoff")
        .contains(&"RetryWithBackoff".to_string()));

    let stats = db.get_stats(&feature_ws.key()).unwrap();
    assert_eq!((stats.file_count, stats.symbol_count), (3, 4));
    assert_eq!((stats.workspace_count, stats.stored_symbol_count), (2, 5));

    // Editing a file in main drops the version nobody uses any more.
    write(&main.join("a.go"), A.replace("ParseConfig", "LoadSettings"));
    let edited = index(&main_ws, &mut db, &mut embedder, None);
    assert_eq!((edited.files_parsed, edited.symbols_embedded), (1, 1));
    // ParseConfig is still in the feature workspace's a.go.
    assert_eq!(db.get_stats(&main_ws.key()).unwrap().stored_symbol_count, 6);

    // Deleting the workspace forgets it and the versions only it had.
    fs::remove_dir_all(&feature).unwrap();
    let pruned = index(&main_ws, &mut db, &mut embedder, None);
    assert_eq!(pruned.workspaces_pruned, 1);
    let stats = db.get_stats(&main_ws.key()).unwrap();
    assert_eq!((stats.workspace_count, stats.stored_symbol_count), (1, 3));

    // Deleting a file removes it from the workspace and the database.
    fs::remove_file(main.join("c.go")).unwrap();
    let removed = index(&main_ws, &mut db, &mut embedder, None);
    assert_eq!(removed.files_deleted, 1);
    assert_eq!(db.get_stats(&main_ws.key()).unwrap().stored_symbol_count, 2);
}

#[test]
fn budget_defers_parsing_but_still_links_known_files() {
    let base = scratch("budget");
    let main = base.join("main");
    main_checkout(&main);
    write(&main.join("a.go"), A);
    write(&main.join("b.go"), B);
    let main_ws = Workspace::locate(&main);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();
    index(&main_ws, &mut db, &mut embedder, None);

    let feature = base.join("feature");
    jj_workspace(&feature, &main);
    write(&feature.join("a.go"), A);
    write(&feature.join("b.go"), B);
    write(&feature.join("c.go"), C);
    let feature_ws = Workspace::locate(&feature);

    let partial = index(&feature_ws, &mut db, &mut embedder, Some(Duration::ZERO));
    assert_eq!(partial.files_linked, 2);
    assert_eq!(partial.files_remaining, 1);
    assert_eq!(partial.symbols_embedded, 0);
    assert_eq!(
        top_names(&feature_ws, &db, &mut embedder, "OpenSocket")[0],
        "OpenSocket"
    );

    let rest = index(&feature_ws, &mut db, &mut embedder, None);
    assert_eq!(
        (
            rest.files_unchanged,
            rest.files_parsed,
            rest.files_remaining
        ),
        (2, 1, 0)
    );
    assert_eq!(rest.symbols_embedded, 1);
}

#[test]
fn unreadable_files_are_recorded_and_not_retried() {
    let base = scratch("invalid");
    let main = base.join("main");
    main_checkout(&main);
    write(&main.join("a.go"), A);
    write(&main.join("bad.go"), [0xff, 0xfe, 0x00, 0x80]);
    let ws = Workspace::locate(&main);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();

    let first = index(&ws, &mut db, &mut embedder, None);
    assert_eq!(first.files_parsed + first.files_failed, 2, "{first:?}");
    let again = index(&ws, &mut db, &mut embedder, None);
    assert_eq!(again.files_unchanged, 2);
}

#[test]
fn gitignore_applies_in_workspaces_without_a_git_directory() {
    let base = scratch("ignore");
    let main = base.join("main");
    main_checkout(&main);
    let feature = base.join("feature");
    jj_workspace(&feature, &main);
    write(&feature.join(".gitignore"), "generated/\n");
    write(&feature.join("a.go"), A);
    write(&feature.join("generated/b.go"), B);
    let ws = Workspace::locate(&feature);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let stats = index(&ws, &mut db, &mut WordEmbedder::default(), None);
    assert_eq!(stats.files_scanned, 1);
}

fn file_row(path: &str, hash: &str, symbol_count: i32) -> FileRow {
    FileRow {
        path: path.to_string(),
        hash: hash.to_string(),
        size: 1,
        mtime_ns: 1,
        language: Some("go".to_string()),
        symbol_count,
    }
}

fn symbol(path: &str, hash: &str, line: i32) -> SymbolRow {
    SymbolRow {
        file_path: path.to_string(),
        file_hash: hash.to_string(),
        line,
        name: format!("f{line}"),
        kind: "function".to_string(),
        language: "go".to_string(),
        end_line: Some(line),
        signature: None,
        embedding_text: format!("go | {path} | f{line}"),
        embedding: vec![0.0; 768],
    }
}

#[test]
fn a_shared_version_dropped_before_commit_is_left_out() {
    let base = scratch("race");
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    db.commit_batch(
        "/a",
        &[file_row("x.go", "h1", 1)],
        &[symbol("x.go", "h1", 1)],
        &[("x.go".into(), "h1".into())],
        &[],
    )
    .unwrap();
    // Workspace B decides to share x.go@h1; meanwhile A moves on to h2,
    // which drops h1 because nobody else records it yet.
    db.commit_batch(
        "/a",
        &[file_row("x.go", "h2", 1)],
        &[symbol("x.go", "h2", 1)],
        &[("x.go".into(), "h2".into())],
        &[],
    )
    .unwrap();
    let left_out = db
        .commit_batch("/b", &[file_row("x.go", "h1", 1)], &[], &[], &[])
        .unwrap();
    assert_eq!(left_out, vec!["x.go".to_string()]);
    assert!(db.workspace_files("/b").unwrap().is_empty());
}

#[test]
fn rewriting_a_version_replaces_all_of_its_symbols() {
    let base = scratch("rewrite");
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let v = [("x.go".to_string(), "h1".to_string())];
    db.commit_batch(
        "/a",
        &[file_row("x.go", "h1", 2)],
        &[symbol("x.go", "h1", 1), symbol("x.go", "h1", 5)],
        &v,
        &[],
    )
    .unwrap();
    db.commit_batch(
        "/a",
        &[file_row("x.go", "h1", 1)],
        &[symbol("x.go", "h1", 1)],
        &v,
        &[],
    )
    .unwrap();
    assert_eq!(db.get_stats("/a").unwrap().stored_symbol_count, 1);
}

#[test]
fn the_replaced_hash_comes_from_the_database_not_the_run_start() {
    let base = scratch("stale-old");
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    for h in ["h1", "h2", "h3"] {
        // Each commit could come from a different run of the same workspace.
        db.commit_batch(
            "/a",
            &[file_row("x.go", h, 1)],
            &[symbol("x.go", h, 1)],
            &[("x.go".into(), h.into())],
            &[],
        )
        .unwrap();
    }
    assert_eq!(db.get_stats("/a").unwrap().stored_symbol_count, 1);
}

#[test]
fn gitignore_files_above_a_git_repository_do_not_apply() {
    let base = scratch("parent-ignore");
    write(&base.join(".gitignore"), "src/\n");
    let repo = base.join("repo");
    fs::create_dir_all(repo.join(".git")).unwrap();
    write(&repo.join("src/a.go"), A);
    let ws = Workspace::locate(&repo);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    assert_eq!(
        index(&ws, &mut db, &mut WordEmbedder::default(), None).files_scanned,
        1
    );
}

#[test]
fn hidden_directories_keep_their_records_when_the_root_is_indexed() {
    let base = scratch("hidden");
    let main = base.join("main");
    main_checkout(&main);
    write(&main.join("a.go"), A);
    write(&main.join(".pi/b.go"), B);
    let ws = Workspace::locate(&main);
    let hidden = Workspace::locate(&main.join(".pi"));
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();
    let in_hidden = |db: &mut SearchDB, embedder: &mut WordEmbedder| {
        index_directory(
            &main.join(".pi"),
            &hidden,
            db,
            embedder,
            &mut ParserCache::new(),
            &IndexOptions {
                force: false,
                budget: None,
                on_progress: &|_| {},
            },
        )
        .unwrap()
    };
    assert_eq!(in_hidden(&mut db, &mut embedder).symbols_embedded, 1);
    assert_eq!(index(&ws, &mut db, &mut embedder, None).files_deleted, 0);
    let again = in_hidden(&mut db, &mut embedder);
    assert_eq!((again.files_unchanged, again.symbols_embedded), (1, 0));

    // A file as the search scope.
    let names: Vec<String> = multi_query_search(
        &["OpenSocket".to_string()],
        5,
        0.0,
        &ws.key(),
        None,
        None,
        Some(".pi/b.go"),
        &db,
        &mut embedder,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.name)
    .collect();
    assert_eq!(names, vec!["OpenSocket".to_string()]);
}

#[test]
fn newly_ignored_files_are_forgotten_and_hidden_ones_stay_current() {
    let base = scratch("retain");
    let main = base.join("main");
    main_checkout(&main);
    write(&main.join("gen/a.go"), A);
    write(&main.join(".pi/b.go"), B);
    let ws = Workspace::locate(&main);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();
    index(&ws, &mut db, &mut embedder, None);
    index_directory(
        &main.join(".pi"),
        &ws,
        &mut db,
        &mut embedder,
        &mut ParserCache::new(),
        &IndexOptions {
            force: false,
            budget: None,
            on_progress: &|_| {},
        },
    )
    .unwrap();

    write(&main.join(".gitignore"), "gen/\n");
    write(&main.join(".pi/b.go"), B_EDITED);
    let stats = index(&ws, &mut db, &mut embedder, None);
    assert_eq!(stats.files_deleted, 1, "{stats:?}");
    assert_eq!(
        (stats.files_parsed, stats.symbols_embedded),
        (1, 1),
        "{stats:?}"
    );
    assert!(!top_names(&ws, &db, &mut embedder, "ParseConfig").contains(&"ParseConfig".to_string()));
    assert_eq!(
        top_names(&ws, &db, &mut embedder, "RetryWithBackoff")[0],
        "RetryWithBackoff"
    );
}

#[test]
fn a_record_without_its_symbols_is_parsed_again() {
    let base = scratch("orphan-row");
    let main = base.join("main");
    main_checkout(&main);
    write(&main.join("a.go"), A);
    let ws = Workspace::locate(&main);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    // A record from an older build: symbol_count says 1, no symbols stored.
    let hash = code_search::hasher::hash_bytes(A.as_bytes());
    db.commit_batch(
        &ws.key(),
        &[file_row("a.go", &hash, 1)],
        &[],
        &[("a.go".into(), hash.clone())],
        &[],
    )
    .unwrap();
    let stats = index(&ws, &mut db, &mut WordEmbedder::default(), None);
    assert_eq!(
        (stats.files_parsed, stats.files_remaining),
        (1, 0),
        "{stats:?}"
    );
}

#[test]
fn jj_workspaces_use_their_own_gitignores_but_not_ones_above_them() {
    let base = scratch("jj-ignore");
    let main = base.join("main");
    main_checkout(&main);
    write(&base.join(".gitignore"), "src/\n");
    let feature = base.join("feature");
    jj_workspace(&feature, &main);
    write(&feature.join(".gitignore"), "pkg/gen/\n");
    write(&feature.join("src/a.go"), A);
    write(&feature.join("pkg/b.go"), B);
    write(&feature.join("pkg/gen/c.go"), C);
    let ws = Workspace::locate(&feature);
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let mut embedder = WordEmbedder::default();
    assert_eq!(index(&ws, &mut db, &mut embedder, None).files_scanned, 2);
    let sub = index_directory(
        &feature.join("pkg"),
        &ws,
        &mut db,
        &mut embedder,
        &mut ParserCache::new(),
        &IndexOptions {
            force: false,
            budget: None,
            on_progress: &|_| {},
        },
    )
    .unwrap();
    assert_eq!(sub.files_scanned, 1, "{sub:?}");
}
