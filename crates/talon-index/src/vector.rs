use std::collections::HashMap;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use async_trait::async_trait;
use pgvector::Vector;
use sqlx::Row;
use sqlx::postgres::{PgPoolOptions, PgRow};
use talon_core::{Chunk, Document, Result, TalonError};
use talon_embed::cosine_similarity;

use crate::record::{DocumentRecord, RecordVersion, StoredDocument, rebuild_document};

/// Largest dimension pgvector can index with HNSW on the `vector` type.
const MAX_PG_DIM: usize = 2000;
/// Bounds of `hnsw.ef_search`: pgvector's default and its maximum.
const MIN_EF_SEARCH: usize = 40;
const MAX_EF_SEARCH: usize = 1000;

#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Replace all stored chunks of the document. On failure the previous version must remain.
    async fn replace_document(&self, record: &DocumentRecord) -> Result<()>;
    /// Returns whether anything was stored under `doc_id`.
    async fn delete_document(&self, doc_id: &str) -> Result<bool>;
    /// Versions of all stored documents; `None` marks one that `load_document` returns as stale.
    async fn list_versions(&self) -> Result<HashMap<String, Option<RecordVersion>>>;
    async fn load_document(&self, doc_id: &str) -> Result<Option<StoredDocument>>;
    async fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<(Chunk, f32)>>;
    async fn chunk_count(&self) -> Result<usize>;
    fn dim(&self) -> usize;
    fn backend_name(&self) -> &'static str;
}

/// Exact cosine-similarity vector store for local runs and offline unit tests.
pub struct InMemoryVectorStore {
    dim: usize,
    documents: RwLock<HashMap<String, DocumentRecord>>,
}

impl InMemoryVectorStore {
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(TalonError::InvalidInput("vector dim must be > 0".into()));
        }
        Ok(Self {
            dim,
            documents: RwLock::new(HashMap::new()),
        })
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, HashMap<String, DocumentRecord>>> {
        self.documents
            .read()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, HashMap<String, DocumentRecord>>> {
        self.documents
            .write()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))
    }
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn replace_document(&self, record: &DocumentRecord) -> Result<()> {
        record.check_dim(self.dim)?;
        self.write()?
            .insert(record.document.id.clone(), record.clone());
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<bool> {
        Ok(self.write()?.remove(doc_id).is_some())
    }

    async fn list_versions(&self) -> Result<HashMap<String, Option<RecordVersion>>> {
        Ok(self
            .read()?
            .iter()
            .map(|(id, record)| (id.clone(), Some(record.version.clone())))
            .collect())
    }

    async fn load_document(&self, doc_id: &str) -> Result<Option<StoredDocument>> {
        Ok(self
            .read()?
            .get(doc_id)
            .cloned()
            .map(StoredDocument::Current))
    }

    async fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<(Chunk, f32)>> {
        if query_embedding.len() != self.dim {
            return Err(TalonError::DimensionMismatch {
                expected: self.dim,
                actual: query_embedding.len(),
            });
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let documents = self.read()?;
        let mut scored = Vec::new();
        for (chunk, vec) in documents.values().flat_map(|record| &record.chunks) {
            scored.push((chunk, cosine_similarity(query_embedding, vec)?));
        }
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.chunk_id.cmp(&b.0.chunk_id))
        });
        Ok(scored
            .into_iter()
            .take(top_k)
            .map(|(chunk, sim)| (chunk.clone(), sim))
            .collect())
    }

    async fn chunk_count(&self) -> Result<usize> {
        Ok(self.read()?.values().map(|r| r.chunks.len()).sum())
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn backend_name(&self) -> &'static str {
        "memory"
    }
}

/// Generate the PostgreSQL + `pgvector` HNSW migration DDL for a fixed embedding dimension.
pub fn build_schema_sql(dim: usize) -> Result<Vec<String>> {
    if dim == 0 || dim > MAX_PG_DIM {
        return Err(TalonError::InvalidInput(format!(
            "pgvector supports HNSW indexes for 1..={MAX_PG_DIM} dimensions, got {dim}; use a \
             smaller embedding or run without a database"
        )));
    }
    Ok(vec![
        "CREATE EXTENSION IF NOT EXISTS vector".to_string(),
        format!(
            "CREATE TABLE IF NOT EXISTS talon_chunks (\
                chunk_id TEXT PRIMARY KEY, \
                doc_id TEXT NOT NULL, \
                chunk_index INT NOT NULL, \
                title TEXT NOT NULL, \
                body TEXT NOT NULL, \
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, \
                embedding vector({dim}) NOT NULL\
            )"
        ),
        "CREATE INDEX IF NOT EXISTS idx_talon_chunks_doc_id ON talon_chunks (doc_id)".to_string(),
        "CREATE INDEX IF NOT EXISTS idx_talon_chunks_embedding_hnsw \
         ON talon_chunks USING hnsw (embedding vector_cosine_ops)"
            .to_string(),
        "CREATE TABLE IF NOT EXISTS talon_documents (\
            doc_id TEXT PRIMARY KEY, \
            title TEXT NOT NULL, \
            content TEXT NOT NULL, \
            metadata JSONB NOT NULL, \
            embedder TEXT NOT NULL, \
            revision TEXT NOT NULL, \
            updated_ms BIGINT NOT NULL, \
            chunk_count INT NOT NULL\
        )"
        .to_string(),
    ])
}

/// PostgreSQL + `pgvector` HNSW cosine-similarity vector store.
pub struct PgVectorStore {
    pool: sqlx::PgPool,
    dim: usize,
}

impl PgVectorStore {
    pub async fn connect_and_migrate(database_url: &str, dim: usize) -> Result<Self> {
        let statements = build_schema_sql(dim)?;
        let pool = PgPoolOptions::new()
            .max_connections(8)
            .connect(database_url)
            .await
            .map_err(|e| TalonError::Storage(format!("postgres connect failed: {e}")))?;

        // CREATE TABLE IF NOT EXISTS would keep a table made for another dimension, and every
        // insert would then fail.
        let existing: Option<String> = sqlx::query_scalar(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute \
             WHERE attrelid = to_regclass('talon_chunks') \
               AND attname = 'embedding' AND NOT attisdropped",
        )
        .fetch_optional(&pool)
        .await
        .map_err(|e| TalonError::Storage(format!("pgvector schema check failed: {e}")))?;
        if let Some(column) = existing
            && !column.ends_with(&format!("vector({dim})"))
        {
            return Err(TalonError::Storage(format!(
                "table talon_chunks stores {column} embeddings, but the configured embedder \
                 produces vector({dim}); use the original model options, another database, or drop \
                 talon_chunks and talon_documents and ingest again"
            )));
        }

        for stmt in statements {
            sqlx::query(sqlx::AssertSqlSafe(stmt))
                .execute(&pool)
                .await
                .map_err(|e| TalonError::Storage(format!("pgvector migration failed: {e}")))?;
        }
        Ok(Self { pool, dim })
    }
}

fn read_chunk(row: &PgRow) -> Chunk {
    let chunk_index: i32 = row.get("chunk_index");
    Chunk {
        chunk_id: row.get("chunk_id"),
        doc_id: row.get("doc_id"),
        chunk_index: chunk_index.max(0) as usize,
        title: row.get("title"),
        body: row.get("body"),
        metadata: row.get("metadata"),
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    async fn replace_document(&self, record: &DocumentRecord) -> Result<()> {
        record.check_dim(self.dim)?;
        let failed = |e: sqlx::Error| TalonError::Storage(format!("pgvector write failed: {e}"));
        let doc = &record.document;
        // Dropping the transaction on any error rolls it back.
        let mut tx = self.pool.begin().await.map_err(failed)?;
        // This statement comes first because its row lock serializes writers of the same id.
        sqlx::query(
            "INSERT INTO talon_documents \
             (doc_id, title, content, metadata, embedder, revision, updated_ms, chunk_count) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8) \
             ON CONFLICT (doc_id) DO UPDATE SET \
             title = EXCLUDED.title, \
             content = EXCLUDED.content, \
             metadata = EXCLUDED.metadata, \
             embedder = EXCLUDED.embedder, \
             revision = EXCLUDED.revision, \
             updated_ms = EXCLUDED.updated_ms, \
             chunk_count = EXCLUDED.chunk_count",
        )
        .bind(&doc.id)
        .bind(&doc.title)
        .bind(&doc.content)
        .bind(&doc.metadata)
        .bind(&record.embedder)
        .bind(&record.version.revision)
        .bind(record.version.updated_ms)
        .bind(record.chunks.len() as i32)
        .execute(&mut *tx)
        .await
        .map_err(failed)?;
        sqlx::query("DELETE FROM talon_chunks WHERE doc_id = $1")
            .bind(&doc.id)
            .execute(&mut *tx)
            .await
            .map_err(failed)?;
        for (chunk, vec) in &record.chunks {
            sqlx::query(
                "INSERT INTO talon_chunks \
                 (chunk_id, doc_id, chunk_index, title, body, metadata, embedding) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7)",
            )
            .bind(&chunk.chunk_id)
            .bind(&chunk.doc_id)
            .bind(chunk.chunk_index as i32)
            .bind(&chunk.title)
            .bind(&chunk.body)
            .bind(&chunk.metadata)
            .bind(Vector::from(vec.clone()))
            .execute(&mut *tx)
            .await
            .map_err(failed)?;
        }
        tx.commit().await.map_err(failed)
    }

    async fn delete_document(&self, doc_id: &str) -> Result<bool> {
        let failed = |e: sqlx::Error| TalonError::Storage(format!("pgvector delete failed: {e}"));
        let mut tx = self.pool.begin().await.map_err(failed)?;
        let mut removed = 0;
        for statement in [
            "DELETE FROM talon_documents WHERE doc_id = $1",
            "DELETE FROM talon_chunks WHERE doc_id = $1",
        ] {
            removed += sqlx::query(statement)
                .bind(doc_id)
                .execute(&mut *tx)
                .await
                .map_err(failed)?
                .rows_affected();
        }
        tx.commit().await.map_err(failed)?;
        Ok(removed > 0)
    }

    async fn list_versions(&self) -> Result<HashMap<String, Option<RecordVersion>>> {
        let rows = sqlx::query(
            "SELECT COALESCE(d.doc_id, c.doc_id) AS doc_id, d.revision, d.updated_ms, \
                    COALESCE(d.chunk_count = c.stored, FALSE) AS complete \
             FROM talon_documents d \
             FULL JOIN (SELECT doc_id, COUNT(*) AS stored FROM talon_chunks GROUP BY doc_id) c \
             ON d.doc_id = c.doc_id",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| TalonError::Storage(format!("pgvector read failed: {e}")))?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let complete: bool = row.get("complete");
                let version = complete.then(|| RecordVersion {
                    revision: row.get("revision"),
                    updated_ms: row.get("updated_ms"),
                });
                (row.get("doc_id"), version)
            })
            .collect())
    }

    async fn load_document(&self, doc_id: &str) -> Result<Option<StoredDocument>> {
        let failed = |e: sqlx::Error| TalonError::Storage(format!("pgvector read failed: {e}"));
        let header = sqlx::query(
            "SELECT title, content, metadata, embedder, revision, updated_ms, chunk_count \
             FROM talon_documents WHERE doc_id = $1",
        )
        .bind(doc_id)
        .fetch_optional(&self.pool)
        .await
        .map_err(failed)?;
        let chunks: Vec<(Chunk, Vec<f32>)> = sqlx::query(
            "SELECT chunk_id, doc_id, chunk_index, title, body, metadata, embedding \
             FROM talon_chunks WHERE doc_id = $1 ORDER BY chunk_index",
        )
        .bind(doc_id)
        .fetch_all(&self.pool)
        .await
        .map_err(failed)?
        .iter()
        .map(|row| {
            let embedding: Vector = row.get("embedding");
            (read_chunk(row), embedding.to_vec())
        })
        .collect();

        let Some(header) = header else {
            let chunks = chunks.into_iter().map(|(chunk, _)| chunk).collect();
            return Ok(rebuild_document(chunks).map(StoredDocument::Stale));
        };
        let document = Document {
            id: doc_id.to_string(),
            title: header.get("title"),
            content: header.get("content"),
            metadata: header.get("metadata"),
        };
        let chunk_count: i32 = header.get("chunk_count");
        if usize::try_from(chunk_count).ok() != Some(chunks.len()) {
            return Ok(Some(StoredDocument::Stale(document)));
        }
        Ok(Some(StoredDocument::Current(DocumentRecord {
            document,
            embedder: header.get("embedder"),
            version: RecordVersion {
                revision: header.get("revision"),
                updated_ms: header.get("updated_ms"),
            },
            chunks,
        })))
    }

    async fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<(Chunk, f32)>> {
        if query_embedding.len() != self.dim {
            return Err(TalonError::DimensionMismatch {
                expected: self.dim,
                actual: query_embedding.len(),
            });
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let failed = |e: sqlx::Error| TalonError::Storage(format!("pgvector search failed: {e}"));
        // Without iterative scans, an HNSW scan returns at most `ef_search` rows, 40 by default.
        // Scan more than `top_k`, as rows deleted since the last vacuum use up part of it.
        let ef_search = top_k.saturating_mul(2).clamp(MIN_EF_SEARCH, MAX_EF_SEARCH);
        let mut tx = self.pool.begin().await.map_err(failed)?;
        // `true` makes the setting local to this transaction, like SET LOCAL, which cannot bind.
        sqlx::query("SELECT set_config('hnsw.ef_search', $1, true)")
            .bind(ef_search.to_string())
            .execute(&mut *tx)
            .await
            .map_err(failed)?;
        let rows = sqlx::query(
            "SELECT chunk_id, doc_id, chunk_index, title, body, metadata, \
                    (1.0 - (embedding <=> $1))::float4 AS similarity \
             FROM talon_chunks \
             ORDER BY embedding <=> $1 \
             LIMIT $2",
        )
        .bind(Vector::from(query_embedding.to_vec()))
        .bind(top_k as i64)
        .fetch_all(&mut *tx)
        .await
        .map_err(failed)?;
        tx.commit().await.map_err(failed)?;

        Ok(rows
            .iter()
            .map(|row| (read_chunk(row), row.get::<f32, _>("similarity")))
            // The cosine distance to a zero vector is NaN, which fusion rejects.
            .filter(|(_, similarity)| similarity.is_finite())
            .collect())
    }

    async fn chunk_count(&self) -> Result<usize> {
        let row = sqlx::query("SELECT COUNT(*)::bigint AS cnt FROM talon_chunks")
            .fetch_one(&self.pool)
            .await
            .map_err(|e| TalonError::Storage(format!("pgvector count failed: {e}")))?;
        let count: i64 = row.get("cnt");
        Ok(count.max(0) as usize)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn backend_name(&self) -> &'static str {
        "pgvector"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_sql_validates_dim_and_uses_hnsw() {
        assert!(build_schema_sql(0).is_err());
        let stmts = build_schema_sql(64).unwrap_or_default();
        assert_eq!(stmts.len(), 5);
        assert!(stmts[0].contains("vector"));
        assert!(stmts[1].contains("vector(64)"));
        assert!(stmts[3].contains("hnsw"));
        assert!(stmts[4].contains("talon_documents"));
    }

    #[test]
    fn schema_sql_rejects_dimensions_hnsw_cannot_index() {
        assert!(build_schema_sql(2000).is_ok());
        let message = build_schema_sql(2001)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(message.contains("2000"), "{message}");
    }
}
