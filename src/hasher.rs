//! Fast content hashing using xxhash for incremental index diffing.

use xxhash_rust::xxh64::xxh64;

/// Hash file content, returning a hex string.
pub fn hash_content(content: &str) -> String {
    hash_bytes(content.as_bytes())
}

/// Hash raw bytes, so files need not be valid UTF-8 to be compared.
pub fn hash_bytes(bytes: &[u8]) -> String {
    format!("{:016x}", xxh64(bytes, 0))
}
