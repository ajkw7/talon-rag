use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use talon_core::{Chunk, Document, Result, TalonError};
use tantivy::collector::{DocSetCollector, TopDocs};
use tantivy::query::{BooleanQuery, PhraseQuery, Query, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, STORED, STRING, Schema, TEXT, Value};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

use crate::record::{DocumentRecord, RecordVersion, StoredDocument, rebuild_document};

const WRITER_HEAP_BYTES: usize = 50_000_000;

#[derive(Clone, Copy)]
struct Fields {
    chunk_id: Field,
    doc_id: Field,
    chunk_index: Field,
    title: Field,
    body: Field,
    metadata_json: Field,
}

/// Second value of the stored-only `metadata_json` field, after the chunk's own metadata.
///
/// Keeping the vectors and the original document inside the chunk's Tantivy document means that a
/// single commit covers everything, without a schema change that older data directories would fail.
#[derive(Serialize, Deserialize)]
struct StoredChunk {
    embedding: Vec<f32>,
    /// Present on the first chunk only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<StoredHeader>,
}

#[derive(Serialize, Deserialize)]
struct StoredHeader {
    document: Document,
    embedder: String,
    version: RecordVersion,
    chunk_count: usize,
}

fn build_schema() -> (Schema, Fields) {
    let mut builder = Schema::builder();
    let chunk_id = builder.add_text_field("chunk_id", STRING | STORED);
    let doc_id = builder.add_text_field("doc_id", STRING | STORED);
    let chunk_index = builder.add_u64_field("chunk_index", STORED);
    let title = builder.add_text_field("title", TEXT | STORED);
    let body = builder.add_text_field("body", TEXT | STORED);
    let metadata_json = builder.add_text_field("metadata_json", STORED);
    (
        builder.build(),
        Fields {
            chunk_id,
            doc_id,
            chunk_index,
            title,
            body,
            metadata_json,
        },
    )
}

fn open_writer(index: &Index) -> Result<IndexWriter> {
    index
        .writer(WRITER_HEAP_BYTES)
        .map_err(|e| TalonError::Storage(format!("tantivy writer error: {e}")))
}

fn field_text(doc: &TantivyDocument, field: Field) -> String {
    doc.get_first(field)
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

/// Tantivy BM25 lexical index supporting in-memory and persistent directory storage.
///
/// It also stores each document's original text and embeddings, so a persistent index is enough to
/// restore the whole engine.
pub struct TantivyIndex {
    index: Index,
    reader: IndexReader,
    /// `None` after a failed write, until the next one opens a new writer.
    writer: Mutex<Option<IndexWriter>>,
    fields: Fields,
}

impl TantivyIndex {
    fn init(index: Index, fields: Fields) -> Result<Self> {
        let writer = open_writer(&index)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|e| TalonError::Storage(format!("tantivy reader error: {e}")))?;
        Ok(Self {
            index,
            reader,
            writer: Mutex::new(Some(writer)),
            fields,
        })
    }

    pub fn open_in_ram() -> Result<Self> {
        let (schema, fields) = build_schema();
        let index = Index::create_in_ram(schema);
        Self::init(index, fields)
    }

    pub fn open_in_dir(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let (schema, fields) = build_schema();
        let index = Index::open_or_create(
            tantivy::directory::MmapDirectory::open(dir)
                .map_err(|e| TalonError::Storage(format!("tantivy dir error: {e}")))?,
            schema,
        )
        .map_err(|e| TalonError::Storage(format!("tantivy open_or_create error: {e}")))?;
        Self::init(index, fields)
    }

    /// Apply `change` and commit it. On failure nothing of it is kept.
    fn write(&self, change: impl FnOnce(&mut IndexWriter) -> Result<()>) -> Result<()> {
        let mut slot = self
            .writer
            .lock()
            .map_err(|_| TalonError::Storage("tantivy writer lock poisoned".into()))?;
        // Taking the writer means that a failure drops it, along with the operations it queued,
        // which the next commit would otherwise include.
        let mut writer = match slot.take() {
            Some(writer) => writer,
            None => open_writer(&self.index)?,
        };
        change(&mut writer)?;
        writer
            .commit()
            .map_err(|e| TalonError::Storage(format!("tantivy commit error: {e}")))?;
        *slot = Some(writer);
        drop(slot);
        // The commit is durable by now, so a failed reload must not be reported as a failed write.
        if let Err(e) = self.reader.reload() {
            tracing::error!("tantivy reload failed, searches are stale until the next write: {e}");
        }
        Ok(())
    }

    /// Replace the stored version of each document, in one atomic commit.
    pub fn replace_documents(&self, records: &[DocumentRecord]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        self.write(|writer| {
            for record in records {
                writer.delete_term(self.doc_term(&record.document.id));
                for (i, (chunk, embedding)) in record.chunks.iter().enumerate() {
                    let stored = StoredChunk {
                        embedding: embedding.clone(),
                        header: (i == 0).then(|| StoredHeader {
                            document: record.document.clone(),
                            embedder: record.embedder.clone(),
                            version: record.version.clone(),
                            chunk_count: record.chunks.len(),
                        }),
                    };
                    let mut doc = TantivyDocument::default();
                    doc.add_text(self.fields.chunk_id, &chunk.chunk_id);
                    doc.add_text(self.fields.doc_id, &chunk.doc_id);
                    doc.add_u64(self.fields.chunk_index, chunk.chunk_index as u64);
                    doc.add_text(self.fields.title, &chunk.title);
                    doc.add_text(self.fields.body, &chunk.body);
                    doc.add_text(
                        self.fields.metadata_json,
                        serde_json::to_string(&chunk.metadata)?,
                    );
                    doc.add_text(self.fields.metadata_json, serde_json::to_string(&stored)?);
                    writer.add_document(doc).map_err(|e| {
                        TalonError::Storage(format!("tantivy add_document error: {e}"))
                    })?;
                }
            }
            Ok(())
        })
    }

    pub fn delete_document(&self, doc_id: &str) -> Result<()> {
        self.write(|writer| {
            writer.delete_term(self.doc_term(doc_id));
            Ok(())
        })
    }

    fn doc_term(&self, doc_id: &str) -> Term {
        Term::from_field_text(self.fields.doc_id, doc_id)
    }

    /// Read every stored document, keyed by id.
    pub fn load_documents(&self) -> Result<BTreeMap<String, StoredDocument>> {
        let searcher = self.reader.searcher();
        let mut grouped: BTreeMap<String, Vec<TantivyDocument>> = BTreeMap::new();
        for segment in searcher.segment_readers() {
            let store = segment
                .get_store_reader(1)
                .map_err(|e| TalonError::Storage(format!("tantivy store error: {e}")))?;
            for doc in store.iter::<TantivyDocument>(segment.alive_bitset()) {
                let doc =
                    doc.map_err(|e| TalonError::Storage(format!("tantivy doc fetch error: {e}")))?;
                grouped
                    .entry(field_text(&doc, self.fields.doc_id))
                    .or_default()
                    .push(doc);
            }
        }
        Ok(grouped
            .into_iter()
            .filter_map(|(id, docs)| Some((id, self.assemble(&docs)?)))
            .collect())
    }

    /// Read the stored version of one document.
    pub fn load_document(&self, doc_id: &str) -> Result<Option<StoredDocument>> {
        let searcher = self.reader.searcher();
        let query = TermQuery::new(self.doc_term(doc_id), IndexRecordOption::Basic);
        let addresses = searcher
            .search(&query, &DocSetCollector)
            .map_err(|e| TalonError::Storage(format!("tantivy search error: {e}")))?;
        let mut docs = Vec::with_capacity(addresses.len());
        for address in addresses {
            docs.push(
                searcher
                    .doc(address)
                    .map_err(|e| TalonError::Storage(format!("tantivy doc fetch error: {e}")))?,
            );
        }
        Ok(self.assemble(&docs))
    }

    /// Combine all stored chunks of one document.
    fn assemble(&self, docs: &[TantivyDocument]) -> Option<StoredDocument> {
        let mut header = None;
        let mut chunks = Vec::with_capacity(docs.len());
        let mut embeddings = Vec::with_capacity(docs.len());
        let mut docs: Vec<_> = docs.iter().map(|doc| (self.read_chunk(doc), doc)).collect();
        docs.sort_by_key(|(chunk, _)| chunk.chunk_index);
        for (chunk, doc) in docs {
            chunks.push(chunk);
            let stored = doc
                .get_all(self.fields.metadata_json)
                .nth(1)
                .and_then(|v| v.as_str())
                .and_then(|raw| serde_json::from_str::<StoredChunk>(raw).ok());
            if let Some(stored) = stored {
                embeddings.push(stored.embedding);
                header = header.or(stored.header);
            }
        }
        match header {
            Some(h) if h.chunk_count == chunks.len() && embeddings.len() == chunks.len() => {
                Some(StoredDocument::Current(DocumentRecord {
                    document: h.document,
                    embedder: h.embedder,
                    version: h.version,
                    chunks: chunks.into_iter().zip(embeddings).collect(),
                }))
            }
            Some(h) => Some(StoredDocument::Stale(h.document)),
            None => rebuild_document(chunks).map(StoredDocument::Stale),
        }
    }

    fn read_chunk(&self, doc: &TantivyDocument) -> Chunk {
        let metadata = serde_json::from_str(&field_text(doc, self.fields.metadata_json))
            .unwrap_or(serde_json::Value::Null);
        let chunk_index = doc
            .get_first(self.fields.chunk_index)
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        Chunk {
            chunk_id: field_text(doc, self.fields.chunk_id),
            doc_id: field_text(doc, self.fields.doc_id),
            chunk_index,
            title: field_text(doc, self.fields.title),
            body: field_text(doc, self.fields.body),
            metadata,
        }
    }

    /// Chunks whose title or body contain any word of `query_text`, best first. A part in double
    /// quotes, or a word like `std::vec` that the index splits, only matches as a phrase. No other
    /// character has a special meaning.
    pub fn search(&self, query_text: &str, top_k: usize) -> Result<Vec<(Chunk, f32)>> {
        if top_k == 0 || query_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let query = self.text_query(query_text)?;
        let top_docs = searcher
            .search(&query, &TopDocs::with_limit(top_k))
            .map_err(|e| TalonError::Storage(format!("tantivy search error: {e}")))?;

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            if !score.is_finite() {
                continue;
            }
            let doc: TantivyDocument = searcher
                .doc(addr)
                .map_err(|e| TalonError::Storage(format!("tantivy doc fetch error: {e}")))?;
            results.push((self.read_chunk(&doc), score));
        }
        Ok(results)
    }

    fn text_query(&self, query_text: &str) -> Result<BooleanQuery> {
        let mut clauses: Vec<Box<dyn Query>> = Vec::new();
        for field in [self.fields.title, self.fields.body] {
            let mut analyzer = self
                .index
                .tokenizer_for_field(field)
                .map_err(|e| TalonError::Storage(format!("tantivy tokenizer error: {e}")))?;
            for part in query_parts(query_text) {
                let mut terms = Vec::new();
                analyzer.token_stream(part).process(&mut |token| {
                    terms.push((token.position, Term::from_field_text(field, &token.text)));
                });
                if terms.len() > 1 {
                    clauses.push(Box::new(PhraseQuery::new_with_offset(terms)));
                } else if let Some((_, term)) = terms.pop() {
                    clauses.push(Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)));
                }
            }
        }
        Ok(BooleanQuery::union(clauses))
    }

    pub fn chunk_count(&self) -> usize {
        self.reader.searcher().num_docs() as usize
    }
}

/// The words of a query. What is between a pair of double quotes counts as one word.
fn query_parts(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = text;
    while let Some((before, quoted, after)) = rest.split_once('"').and_then(|(before, tail)| {
        let (quoted, after) = tail.split_once('"')?;
        Some((before, quoted, after))
    }) {
        parts.extend(before.split_whitespace());
        parts.push(quoted);
        rest = after;
    }
    parts.extend(rest.split_whitespace());
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str, body: &str) -> Result<DocumentRecord> {
        let document = Document {
            id: id.into(),
            title: "T".into(),
            content: body.into(),
            metadata: serde_json::Value::Null,
        };
        let chunk = Chunk {
            chunk_id: format!("{id}#0"),
            doc_id: id.into(),
            chunk_index: 0,
            title: "T".into(),
            body: body.into(),
            metadata: serde_json::Value::Null,
        };
        DocumentRecord::new(document, "test".into(), vec![(chunk, vec![1.0])])
    }

    #[test]
    fn queries_are_plain_text() -> Result<()> {
        let index = TantivyIndex::open_in_ram()?;
        let bodies = [
            ("cpp", "how to call std::vec push_back"),
            (
                "log",
                "error: timeout while connecting, a well-known failure",
            ),
            ("url", "open http://localhost:8080/health to check"),
            ("order", "fusion by rank, reciprocal"),
            ("phrase", "reciprocal rank fusion"),
        ];
        for (id, body) in bodies {
            index.replace_documents(&[record(id, body)?])?;
        }

        for (query, expected) in [
            ("vec", vec!["cpp"]),
            ("std::vec", vec!["cpp"]),
            ("push_back(", vec!["cpp"]),
            ("vec::std", vec![]),
            ("error: timeout", vec!["log"]),
            ("error:timeout", vec!["log"]),
            ("timeout -known", vec!["log"]),
            ("timeout NOT connecting", vec!["log"]),
            ("title:timeout [", vec![]),
            ("http://localhost:8080/health", vec!["url"]),
            ("reciprocal rank", vec!["order", "phrase"]),
            ("\"reciprocal rank\"", vec!["phrase"]),
            ("say \"reciprocal rank\" vec", vec!["cpp", "phrase"]),
            ("\"reciprocal rank", vec!["order", "phrase"]),
            (":: \"\" -", vec![]),
        ] {
            let mut found: Vec<String> = index
                .search(query, 10)?
                .into_iter()
                .map(|(chunk, _)| chunk.doc_id)
                .collect();
            found.sort();
            assert_eq!(found, expected, "{query}");
        }
        Ok(())
    }
}
