use crate::error::{Result, TalonError};
use crate::types::{Chunk, ChunkConfig, Document};

/// Split a document into overlapping word windows.
///
/// A document that needs more than `config.max_chunks_per_doc` windows is rejected rather than cut
/// short, so a successful result always covers every word.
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

    let needed = 1 + words.len().saturating_sub(config.max_words).div_ceil(step);
    if needed > config.max_chunks_per_doc {
        let max_words = config.max_words + (config.max_chunks_per_doc - 1) * step;
        return Err(TalonError::InvalidInput(format!(
            "document '{}' has {} words and needs {needed} chunks, over the limit of {} \
             ({max_words} words); split it into smaller documents",
            doc.id,
            words.len(),
            config.max_chunks_per_doc
        )));
    }

    let mut chunks = Vec::with_capacity(needed);
    let mut start = 0usize;
    let mut chunk_index = 0usize;

    while start < words.len() {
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
    fn chunk_document_rejects_text_beyond_max_chunks() -> Result<()> {
        let doc = |words: usize| Document {
            id: "doc2".into(),
            title: "Cap".into(),
            content: (0..words)
                .map(|i| format!("t{i}"))
                .collect::<Vec<_>>()
                .join(" "),
            metadata: serde_json::Value::Null,
        };
        let cfg = ChunkConfig {
            max_words: 5,
            overlap_words: 1,
            max_chunks_per_doc: 3,
        };
        // Three windows of five words with one word of overlap hold exactly 13 words.
        let chunks = chunk_document(&doc(13), cfg)?;
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[2].body, "t8 t9 t10 t11 t12");

        let message = chunk_document(&doc(14), cfg)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(message.contains("needs 4 chunks"), "{message}");
        assert!(message.contains("13 words"), "{message}");
        Ok(())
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
