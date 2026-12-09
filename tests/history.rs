//! Commit history indexing against throwaway git repositories, with a
//! bag-of-words embedder standing in for the model.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use code_search::db::SearchDB;
use code_search::history::{git_dir, index_commits, resolve_trunk, CommitIndexStats, Trunk};
use code_search::indexer::{Embed, IndexOptions};

struct WordEmbedder;

impl Embed for WordEmbedder {
    fn embed(&mut self, texts: &[String], _is_query: bool) -> Result<Vec<Vec<f32>>, String> {
        Ok(texts
            .iter()
            .map(|text| {
                let mut v = vec![0f32; 768];
                for word in text
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| w.len() > 2)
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
    let dir = std::env::temp_dir().join(format!(
        "code-search-history-{}-{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::canonicalize(dir).unwrap()
}

fn git(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(repo)
        .args([
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {:?}: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn commit(repo: &Path, author: &str, date: &str, file: &str, title: &str, body: &str) -> String {
    let path = repo.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, format!("{title}\n")).unwrap();
    git(repo, &["add", file]);
    let out = Command::new("git")
        .current_dir(repo)
        .args([
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
        ])
        .arg(format!("user.name={author}"))
        .args(["commit", "-q", "-m", title, "-m", body])
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_AUTHOR_DATE", date)
        .env("GIT_COMMITTER_DATE", date)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    git(repo, &["rev-parse", "HEAD"])
}

/// Point origin/main (and origin/HEAD) at the current HEAD, as a fetch would.
fn publish(repo: &Path) {
    git(repo, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
    git(
        repo,
        &[
            "symbolic-ref",
            "refs/remotes/origin/HEAD",
            "refs/remotes/origin/main",
        ],
    );
}

fn repo_with_history(name: &str) -> (PathBuf, PathBuf) {
    let base = scratch(name);
    let repo = base.join("repo");
    fs::create_dir_all(&repo).unwrap();
    git(&repo, &["init", "-q", "-b", "main"]);
    commit(
        &repo,
        "Ann",
        "2026-10-01T10:00:00Z",
        "packages/billing/invoice.go",
        "feat(billing): send invoices by email",
        "Invoices are emailed to the workspace owner each month.",
    );
    commit(
        &repo,
        "Bob",
        "2026-11-01T10:00:00Z",
        "packages/storage/volume.go",
        "fix(storage): resize volumes without downtime",
        "## Summary\n\nVolumes grow online instead of detaching the disk first.",
    );
    commit(
        &repo,
        "Ann",
        "2026-12-01T10:00:00Z",
        "packages/auth/passkey.go",
        "feat(auth): sign in with passkeys",
        "Users sign in with a passkey instead of a password.",
    );
    publish(&repo);
    (base, repo)
}

fn run(db: &mut SearchDB, trunk: &Trunk, budget: Option<Duration>) -> CommitIndexStats {
    index_commits(
        db,
        &mut WordEmbedder,
        trunk,
        &IndexOptions {
            force: false,
            budget,
            on_progress: &|_| {},
        },
    )
    .unwrap()
}

fn titles(
    db: &SearchDB,
    query: &str,
    path: Option<&str>,
    author: Option<&str>,
    since: Option<&str>,
) -> Vec<String> {
    let q = WordEmbedder
        .embed(&[query.to_string()], true)
        .unwrap()
        .remove(0);
    db.search_commits(&q, 10, path, author, since)
        .unwrap()
        .into_iter()
        .map(|r| r.title)
        .collect()
}

#[test]
fn indexes_only_the_upstream_trunk_and_searches_it() {
    let (base, repo) = repo_with_history("search");
    // A local commit that was never pushed.
    commit(
        &repo,
        "Cat",
        "2026-12-02T10:00:00Z",
        "packages/auth/wip.go",
        "wip: passkey experiments",
        "local only",
    );
    let trunk = resolve_trunk(&git_dir(&repo).unwrap(), None).unwrap();
    assert_eq!(trunk.name, "origin/main");
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();

    let stats = run(&mut db, &trunk, None);
    assert_eq!(stats.commits_embedded, 3);
    assert_eq!(db.commit_count().unwrap(), 3);
    assert!(run(&mut db, &trunk, None).up_to_date);

    assert_eq!(
        titles(&db, "volumes resize downtime", None, None, None)[0],
        "fix(storage): resize volumes without downtime"
    );
    assert!(!titles(&db, "passkey experiments", None, None, None)
        .iter()
        .any(|t| t.starts_with("wip")));
    assert_eq!(
        titles(&db, "passkeys", Some("packages/billing"), None, None),
        vec!["feat(billing): send invoices by email"]
    );
    assert!(titles(&db, "passkeys", Some("packages/bill"), None, None).is_empty());
    assert_eq!(titles(&db, "anything", None, Some("Bob"), None).len(), 1);
    assert_eq!(
        titles(&db, "anything", None, None, Some("2026-11")).len(),
        2
    );
}

#[test]
fn new_trunk_commits_are_added_and_force_pushed_ones_dropped() {
    let (base, repo) = repo_with_history("incremental");
    let gd = git_dir(&repo).unwrap();
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    run(&mut db, &resolve_trunk(&gd, None).unwrap(), None);

    commit(
        &repo,
        "Dee",
        "2026-12-03T10:00:00Z",
        "packages/storage/snap.go",
        "feat(storage): snapshot schedules",
        "Volumes take nightly snapshots.",
    );
    publish(&repo);
    let added = run(&mut db, &resolve_trunk(&gd, None).unwrap(), None);
    assert_eq!((added.commits_embedded, added.commits_removed), (1, 0));

    // Rewrite the trunk: drop the last two commits, add a different one.
    git(&repo, &["reset", "-q", "--hard", "HEAD~2"]);
    commit(
        &repo,
        "Eve",
        "2026-12-04T10:00:00Z",
        "packages/auth/sso.go",
        "feat(auth): generic SAML sign in",
        "SAML for everyone.",
    );
    publish(&repo);
    let rewritten = run(&mut db, &resolve_trunk(&gd, None).unwrap(), None);
    assert_eq!(
        (rewritten.commits_embedded, rewritten.commits_removed),
        (1, 2)
    );
    assert_eq!(db.commit_count().unwrap(), 3);
}

#[test]
fn an_exhausted_budget_leaves_commits_for_the_next_search() {
    let (base, repo) = repo_with_history("budget");
    let trunk = resolve_trunk(&git_dir(&repo).unwrap(), None).unwrap();
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    let partial = run(&mut db, &trunk, Some(Duration::ZERO));
    assert_eq!(
        (partial.commits_embedded, partial.commits_remaining),
        (0, 3)
    );
    assert_eq!(db.get_meta("commits_tip").unwrap(), None);
    let rest = run(&mut db, &trunk, None);
    assert_eq!((rest.commits_embedded, rest.commits_remaining), (3, 0));
    assert_eq!(db.get_meta("commits_tip").unwrap(), Some(trunk.tip));
}

#[test]
fn trunk_resolution_and_jj_git_stores() {
    let (base, repo) = repo_with_history("resolve");
    let gd = git_dir(&repo).unwrap();
    assert_eq!(resolve_trunk(&gd, Some("main")).unwrap().name, "main");
    assert!(resolve_trunk(&gd, Some("nope")).is_err());

    // Without origin/HEAD, origin/main is found by name.
    git(
        &repo,
        &["symbolic-ref", "--delete", "refs/remotes/origin/HEAD"],
    );
    assert_eq!(resolve_trunk(&gd, None).unwrap().name, "origin/main");
    // With no remote refs at all there is no upstream trunk.
    git(&repo, &["update-ref", "-d", "refs/remotes/origin/main"]);
    assert!(resolve_trunk(&gd, None)
        .unwrap_err()
        .contains("No upstream trunk"));

    // A jj repository records its git store relative to .jj/repo/store.
    let jj = base.join("jj-only");
    fs::create_dir_all(jj.join(".jj/repo/store")).unwrap();
    fs::write(
        jj.join(".jj/repo/store/git_target"),
        format!("{}\n", gd.display()),
    )
    .unwrap();
    assert_eq!(git_dir(&jj).unwrap(), fs::canonicalize(&gd).unwrap());
    let colocated = base.join("colocated");
    fs::create_dir_all(colocated.join(".jj/repo/store")).unwrap();
    fs::create_dir_all(colocated.join(".git")).unwrap();
    fs::write(colocated.join(".jj/repo/store/git_target"), "../../../.git").unwrap();
    assert_eq!(git_dir(&colocated).unwrap(), colocated.join(".git"));
}

#[test]
fn unusual_paths_are_stored_as_written_and_filterable() {
    let (base, repo) = repo_with_history("paths");
    commit(
        &repo,
        "Ann",
        "2026-12-05T10:00:00Z",
        "café/naïve.txt",
        "docs: add the naïve guide",
        "Accented names.",
    );
    commit(
        &repo,
        "Ann",
        "2026-12-06T10:00:00Z",
        "odd/tab\there \"q\".txt",
        "docs: an odd file name",
        "Tabs and quotes.",
    );
    publish(&repo);
    let trunk = resolve_trunk(&git_dir(&repo).unwrap(), None).unwrap();
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    run(&mut db, &trunk, None);
    assert_eq!(
        titles(&db, "guide", Some("café"), None, None),
        vec!["docs: add the naïve guide"]
    );
    assert_eq!(
        titles(&db, "odd", Some("odd/tab\there \"q\".txt"), None, None),
        vec!["docs: an odd file name"]
    );
}

#[test]
fn summaries_skip_headings_and_trailers() {
    use code_search::history::first_paragraph;
    assert_eq!(
        first_paragraph("## Summary\r\n\r\nVolumes grow online without detaching.\r\n"),
        "Volumes grow online without detaching."
    );
    assert_eq!(
        first_paragraph(
            "Co-authored-by: Someone <s@example.com>\nSigned-off-by: X <x@example.com>"
        ),
        ""
    );
    assert_eq!(
        first_paragraph("#1234 broke the deploy gate, so revert it."),
        "#1234 broke the deploy gate, so revert it."
    );
}

#[test]
fn an_interrupted_run_on_another_trunk_does_not_look_current() {
    let (base, repo) = repo_with_history("switch");
    let gd = git_dir(&repo).unwrap();
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    run(&mut db, &resolve_trunk(&gd, None).unwrap(), None);

    // A release branch with its own commits, indexed partway.
    git(&repo, &["checkout", "-q", "-b", "release"]);
    for i in 0..300 {
        let date = format!("2026-12-10T10:{:02}:{:02}Z", i / 60, i % 60);
        commit(
            &repo,
            "Rel",
            &date,
            &format!("rel/{i}.txt"),
            &format!("release fix {i}"),
            "Release only.",
        );
    }
    git(
        &repo,
        &["update-ref", "refs/remotes/origin/release", "HEAD"],
    );
    let release = resolve_trunk(&gd, Some("origin/release")).unwrap();
    // Stop after the first batch, as a budget or Ctrl-C would.
    let opts = IndexOptions {
        force: false,
        budget: None,
        on_progress: &|_| {},
    };
    let mut budget_after_one = CountingEmbedder {
        calls: 0,
        fail_after: 1,
    };
    assert!(index_commits(&mut db, &mut budget_after_one, &release, &opts).is_err());
    assert!(db.commit_count().unwrap() > 3);

    // Back on the real trunk: not up to date, and the release commits go.
    let back = run(&mut db, &resolve_trunk(&gd, None).unwrap(), None);
    assert!(!back.up_to_date);
    assert_eq!(db.commit_count().unwrap(), 3);
}

/// Embeds `fail_after` batches, then fails, like a run cut off mid-way.
struct CountingEmbedder {
    calls: usize,
    fail_after: usize,
}

impl Embed for CountingEmbedder {
    fn embed(&mut self, texts: &[String], is_query: bool) -> Result<Vec<Vec<f32>>, String> {
        if self.calls == self.fail_after {
            return Err("interrupted".to_string());
        }
        self.calls += 1;
        WordEmbedder.embed(texts, is_query)
    }
}

#[test]
fn finalizing_is_skipped_when_another_run_finished_first() {
    let base = scratch("finalize");
    let mut db = SearchDB::open(&base.join("index.db")).unwrap();
    db.set_meta("commits_tip", "t2").unwrap();
    // This run started when no tip was stored, so it must not overwrite t2.
    let keep = std::collections::HashSet::new();
    assert_eq!(
        db.finalize_commits(None, Some(&keep), "origin/main", "t1")
            .unwrap(),
        0
    );
    assert_eq!(db.get_meta("commits_tip").unwrap(), Some("t2".to_string()));
    db.finalize_commits(Some("t2"), None, "origin/main", "t3")
        .unwrap();
    assert_eq!(db.get_meta("commits_tip").unwrap(), Some("t3".to_string()));
}

#[test]
fn a_submodule_git_directory_is_its_own_store() {
    let (_, repo) = repo_with_history("submodule");
    let modules = repo.join(".git");
    assert_eq!(git_dir(&modules).unwrap(), modules);
}
