use std::path::Path;
use std::sync::Mutex;

use talon_core::{Chunk, Result, TalonError};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, STORED, STRING, Schema, TEXT, Value};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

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

fn field_text(doc: &TantivyDocument, field: Field) -> String {
    doc.get_first(field)
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

/// Tantivy BM25 lexical index supporting in-memory and persistent directory storage.
pub struct TantivyIndex {
    index: Index,
    reader: IndexReader,
    writer: Mutex<IndexWriter>,
    fields: Fields,
}

impl TantivyIndex {
    fn init(index: Index, fields: Fields) -> Result<Self> {
        let writer = index
            .writer(WRITER_HEAP_BYTES)
            .map_err(|e| TalonError::Storage(format!("tantivy writer error: {e}")))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|e| TalonError::Storage(format!("tantivy reader error: {e}")))?;
        Ok(Self {
            index,
            reader,
            writer: Mutex::new(writer),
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

    pub fn upsert_chunks(&self, chunks: &[Chunk]) -> Result<()> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| TalonError::Storage("tantivy writer lock poisoned".into()))?;
        for chunk in chunks {
            let term = Term::from_field_text(self.fields.chunk_id, &chunk.chunk_id);
            writer.delete_term(term);

            let metadata_json = serde_json::to_string(&chunk.metadata)?;
            let mut doc = TantivyDocument::default();
            doc.add_text(self.fields.chunk_id, &chunk.chunk_id);
            doc.add_text(self.fields.doc_id, &chunk.doc_id);
            doc.add_u64(self.fields.chunk_index, chunk.chunk_index as u64);
            doc.add_text(self.fields.title, &chunk.title);
            doc.add_text(self.fields.body, &chunk.body);
            doc.add_text(self.fields.metadata_json, metadata_json);
            writer
                .add_document(doc)
                .map_err(|e| TalonError::Storage(format!("tantivy add_document error: {e}")))?;
        }
        writer
            .commit()
            .map_err(|e| TalonError::Storage(format!("tantivy commit error: {e}")))?;
        drop(writer);
        self.reader
            .reload()
            .map_err(|e| TalonError::Storage(format!("tantivy reload error: {e}")))?;
        Ok(())
    }

    pub fn delete_document(&self, doc_id: &str) -> Result<()> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| TalonError::Storage("tantivy writer lock poisoned".into()))?;
        let term = Term::from_field_text(self.fields.doc_id, doc_id);
        writer.delete_term(term);
        writer
            .commit()
            .map_err(|e| TalonError::Storage(format!("tantivy commit error: {e}")))?;
        drop(writer);
        self.reader
            .reload()
            .map_err(|e| TalonError::Storage(format!("tantivy reload error: {e}")))?;
        Ok(())
    }

    pub fn search(&self, query_text: &str, top_k: usize) -> Result<Vec<(Chunk, f32)>> {
        if top_k == 0 || query_text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let parser = QueryParser::for_index(&self.index, vec![self.fields.title, self.fields.body]);
        let query = parser.parse_query_lenient(query_text).0;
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
            let meta_raw = field_text(&doc, self.fields.metadata_json);
            let metadata = serde_json::from_str(&meta_raw).unwrap_or(serde_json::Value::Null);
            let chunk_index = doc
                .get_first(self.fields.chunk_index)
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            results.push((
                Chunk {
                    chunk_id: field_text(&doc, self.fields.chunk_id),
                    doc_id: field_text(&doc, self.fields.doc_id),
                    chunk_index,
                    title: field_text(&doc, self.fields.title),
                    body: field_text(&doc, self.fields.body),
                    metadata,
                },
                score,
            ));
        }
        Ok(results)
    }

    pub fn chunk_count(&self) -> usize {
        self.reader.searcher().num_docs() as usize
    }
}
