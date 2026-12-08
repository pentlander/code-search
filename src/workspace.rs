//! Find the workspace a directory belongs to and the repository it shares
//! with other jj workspaces or git worktrees.
//!
//! The workspace root anchors result paths. The repository root names the
//! index database, so every workspace of one repository shares one database
//! and identical files are indexed once.

use std::path::{Path, PathBuf};

use xxhash_rust::xxh64::xxh64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Workspace {
    /// Root of the checkout containing the directory.
    pub root: PathBuf,
    /// Root of the main checkout; equal to `root` outside secondary workspaces.
    pub repo_root: PathBuf,
}

impl Workspace {
    /// Locate the closest jj workspace or git worktree enclosing `dir`
    /// (which should be canonical). jj wins when both markers sit in the
    /// same directory, as in a colocated repository. Without either marker
    /// the directory is its own workspace.
    pub fn locate(dir: &Path) -> Workspace {
        for candidate in dir.ancestors() {
            let jj = candidate.join(".jj");
            if jj.is_dir() {
                if let Some(repo_root) = jj_repo_root(&jj) {
                    return Workspace::new(candidate, &repo_root);
                }
            }
            let git = candidate.join(".git");
            if git.exists() {
                if let Some(repo_root) = git_repo_root(&git) {
                    return Workspace::new(candidate, &repo_root);
                }
            }
        }
        Workspace::new(dir, dir)
    }

    fn new(root: &Path, repo_root: &Path) -> Workspace {
        let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        Workspace {
            root: canonical(root),
            repo_root: canonical(repo_root),
        }
    }

    /// Index database for this workspace's repository:
    /// `<cache_dir>/<repo name>-<hash of repo root>.db`.
    pub fn db_path(&self, cache_dir: &Path) -> PathBuf {
        let name = self
            .repo_root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "root".to_string());
        let hash = xxh64(self.repo_root.as_os_str().as_encoded_bytes(), 0);
        cache_dir.join(format!("{}-{:08x}.db", name, hash as u32))
    }

    /// The workspace root as stored in the database.
    pub fn key(&self) -> String {
        self.root.to_string_lossy().into_owned()
    }
}

/// `<main>/.jj/repo` is a directory in the main workspace and a file holding
/// its path (relative to `.jj`, or absolute) in secondary workspaces.
fn jj_repo_root(jj_dir: &Path) -> Option<PathBuf> {
    let repo = jj_dir.join("repo");
    let store = if repo.is_dir() {
        repo
    } else {
        let target = std::fs::read_to_string(&repo).ok()?;
        jj_dir.join(target.trim())
    };
    let store = std::fs::canonicalize(store).ok()?;
    Some(owner_of(&store, &[".jj", "repo"]))
}

/// `.git` is a directory in the main worktree. In a linked worktree it is a
/// file `gitdir: <main>/.git/worktrees/<name>`, whose `commondir` file
/// points back at `<main>/.git`.
fn git_repo_root(dot_git: &Path) -> Option<PathBuf> {
    if dot_git.is_dir() {
        return dot_git.parent().map(Path::to_path_buf);
    }
    let contents = std::fs::read_to_string(dot_git).ok()?;
    let gitdir = contents.trim().strip_prefix("gitdir:")?.trim();
    let gitdir = dot_git.parent()?.join(gitdir);
    let common = match std::fs::read_to_string(gitdir.join("commondir")) {
        Ok(rel) => gitdir.join(rel.trim()),
        Err(_) => gitdir,
    };
    let common = std::fs::canonicalize(common).ok()?;
    Some(owner_of(&common, &[".git"]))
}

/// Strip the trailing `suffix` components (`.jj/repo`, `.git`) to get the
/// checkout that owns a store; keep the store path itself when it has
/// another shape, such as a bare repository or a submodule's git dir.
fn owner_of(store: &Path, suffix: &[&str]) -> PathBuf {
    let mut owner = store;
    for part in suffix.iter().rev() {
        match (owner.file_name(), owner.parent()) {
            (Some(name), Some(parent)) if name == *part => owner = parent,
            _ => return store.to_path_buf(),
        }
    }
    owner.to_path_buf()
}
