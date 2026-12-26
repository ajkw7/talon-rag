use crate::error::Result;
use crate::types::{Chunk, ChunkConfig, Document};

/// Split a document into overlapping word windows bounded by `config.max_chunks_per_doc`.
pub fn chunk_document(doc: &Document, config: ChunkConfig) -> Result<Vec<Chunk>> {
    doc.validate()?;
    config.validate()?;

    let words: Vec<&str> = doc.content.split_whitespace().collect();
    if words.is_empty() {
        return Ok(vec![Chunk {
            chunk_id: format!("{}::0", doc.id),
            doc_id: doc.id.clone(),
            chunk_index: 0,
            title: doc.title.clone(),
            body: doc.title.clone(),
            metadata: doc.metadata.clone(),
        }]);
    }

    let step = config.max_words - config.overlap_words;
    debug_assert!(step > 0);

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut chunk_index = 0usize;

    while start < words.len() && chunk_index < config.max_chunks_per_doc {
        let end = (start + config.max_words).min(words.len());
        let body = words[start..end].join(" ");
        chunks.push(Chunk {
            chunk_id: format!("{}::{chunk_index}", doc.id),
            doc_id: doc.id.clone(),
            chunk_index,
            title: doc.title.clone(),
            body,
            metadata: doc.metadata.clone(),
        });

        if end == words.len() {
            break;
        }
        start += step;
        chunk_index += 1;
    }

    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_document_splits_with_overlap() {
        let words: Vec<String> = (0..10).map(|i| format!("w{i}")).collect();
        let doc = Document {
            id: "doc1".into(),
            title: "Test".into(),
            content: words.join(" "),
            metadata: serde_json::json!({"source": "unit"}),
        };
        let cfg = ChunkConfig {
            max_words: 4,
            overlap_words: 1,
            max_chunks_per_doc: 16,
        };
        let chunks = chunk_document(&doc, cfg).unwrap_or_default();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].body, "w0 w1 w2 w3");
        assert_eq!(chunks[1].body, "w3 w4 w5 w6");
        assert_eq!(chunks[2].body, "w6 w7 w8 w9");
        assert_eq!(chunks[1].chunk_id, "doc1::1");
    }

    #[test]
    fn chunk_document_enforces_max_chunks() {
        let words: Vec<String> = (0..50).map(|i| format!("t{i}")).collect();
        let doc = Document {
            id: "doc2".into(),
            title: "Cap".into(),
            content: words.join(" "),
            metadata: serde_json::Value::Null,
        };
        let cfg = ChunkConfig {
            max_words: 5,
            overlap_words: 0,
            max_chunks_per_doc: 3,
        };
        let chunks = chunk_document(&doc, cfg).unwrap_or_default();
        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn chunk_config_rejects_invalid_overlap() {
        let cfg = ChunkConfig {
            max_words: 4,
            overlap_words: 4,
            max_chunks_per_doc: 10,
        };
        assert!(cfg.validate().is_err());
    }
}
