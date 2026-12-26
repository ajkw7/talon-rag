use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use talon_core::{Chunk, Document, Result, TalonError};
use talon_embed::fnv1a_hash;

/// Window and overlap of the chunker in releases that stored only chunks.
const LEGACY_MAX_WORDS: usize = 120;
const LEGACY_OVERLAP_WORDS: usize = 20;

/// Everything persisted for one document: the original, its chunks and their embeddings.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentRecord {
    pub document: Document,
    /// `Embedder::fingerprint` of the model that produced the vectors.
    pub embedder: String,
    pub version: RecordVersion,
    pub chunks: Vec<(Chunk, Vec<f32>)>,
}

/// Compares copies of a document held by two stores.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordVersion {
    /// Hash of the content, chunking and embedder: equal revisions mean equal copies.
    pub revision: String,
    /// Write time in Unix milliseconds: decides which of two different copies is newer.
    pub updated_ms: i64,
}

impl DocumentRecord {
    pub fn new(
        document: Document,
        embedder: String,
        chunks: Vec<(Chunk, Vec<f32>)>,
    ) -> Result<Self> {
        let bodies: Vec<&str> = chunks.iter().map(|(c, _)| c.body.as_str()).collect();
        let identity = serde_json::to_vec(&(&document, &embedder, bodies))?;
        let updated_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| i64::try_from(d.as_millis()).ok())
            .unwrap_or(0);
        Ok(Self {
            document,
            embedder,
            version: RecordVersion {
                revision: format!("{:016x}", fnv1a_hash(&identity)),
                updated_ms,
            },
            chunks,
        })
    }

    pub(crate) fn check_dim(&self, dim: usize) -> Result<()> {
        for (_, vector) in &self.chunks {
            if vector.len() != dim {
                return Err(TalonError::DimensionMismatch {
                    expected: dim,
                    actual: vector.len(),
                });
            }
        }
        Ok(())
    }
}

/// A document as read back from a store.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredDocument {
    Current(DocumentRecord),
    /// Written by a release that stored only chunks, or incomplete: it must be embedded again.
    Stale(Document),
}

/// Rebuild a document from chunks alone. Whitespace is normalized, because chunks do not keep it.
pub(crate) fn rebuild_document(mut chunks: Vec<Chunk>) -> Option<Document> {
    chunks.sort_by_key(|c| c.chunk_index);
    let mut words: Vec<&str> = Vec::new();
    let mut previous: Vec<&str> = Vec::new();
    for chunk in &chunks {
        let current: Vec<&str> = chunk.body.split_whitespace().collect();
        let overlap = &previous[previous.len().saturating_sub(LEGACY_OVERLAP_WORDS)..];
        let skip = if previous.len() == LEGACY_MAX_WORDS && current.starts_with(overlap) {
            overlap.len()
        } else {
            0
        };
        words.extend(&current[skip..]);
        previous = current;
    }
    let content = words.join(" ");
    let first = chunks.first()?;
    Some(Document {
        id: first.doc_id.clone(),
        title: first.title.clone(),
        content,
        metadata: first.metadata.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_core::{ChunkConfig, chunk_document};

    #[test]
    fn rebuild_document_removes_chunk_overlap() -> Result<()> {
        for len in [1, 120, 121, 220, 221, 500] {
            let document = Document {
                id: "d".into(),
                title: "T".into(),
                content: (0..len)
                    .map(|i| format!("w{i}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                metadata: serde_json::json!({"k": 1}),
            };
            let mut chunks = chunk_document(&document, ChunkConfig::default())?;
            chunks.reverse();
            assert_eq!(rebuild_document(chunks), Some(document));
        }
        assert_eq!(rebuild_document(Vec::new()), None);
        Ok(())
    }
}
