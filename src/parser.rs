//! Tree-sitter parser initialization.

use std::fs;
use std::path::Path;

use tree_sitter::{Parser, Tree};

use crate::languages::{get_language_for_extension, load_language, LanguageInfo};

/// Reuses one tree-sitter parser across files. It used to keep every parsed
/// tree too, but each command parses a file at most once, so those trees were
/// never reused and whole-repository scans held all of them in memory.
pub struct ParserCache {
    parser: Parser,
}

pub struct ParseResult {
    pub tree: Tree,
    pub language: LanguageInfo,
    pub source: String,
}

impl ParserCache {
    pub fn new() -> Self {
        Self {
            parser: Parser::new(),
        }
    }

    /// Parse a file, returning the tree, language info, and source text.
    pub fn parse_file(&mut self, file_path: &Path) -> Result<ParseResult, String> {
        let abs_path = fs::canonicalize(file_path)
            .map_err(|e| format!("Cannot resolve path {}: {}", file_path.display(), e))?;

        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{}", e))
            .unwrap_or_default();

        let lang_info = get_language_for_extension(&ext)
            .ok_or_else(|| format!("Unsupported language for extension \"{}\"", ext))?
            .clone();

        let source = fs::read_to_string(&abs_path)
            .map_err(|e| format!("Cannot read {}: {}", abs_path.display(), e))?;

        let ts_lang = load_language(lang_info.grammar)
            .ok_or_else(|| format!("Cannot load grammar for \"{}\"", lang_info.grammar))?;

        self.parser
            .set_language(&ts_lang)
            .map_err(|e| format!("Cannot set language: {}", e))?;

        let tree = self
            .parser
            .parse(&source, None)
            .ok_or_else(|| format!("Failed to parse {}", abs_path.display()))?;

        Ok(ParseResult {
            tree,
            language: lang_info,
            source,
        })
    }
}
