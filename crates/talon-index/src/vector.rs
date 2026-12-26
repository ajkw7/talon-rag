use std::collections::HashMap;
use std::sync::RwLock;

use async_trait::async_trait;
use pgvector::Vector;
use sqlx::Row;
use sqlx::postgres::PgPoolOptions;
use talon_core::{Chunk, Result, TalonError};
use talon_embed::cosine_similarity;

#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn upsert_chunks(&self, items: &[(Chunk, Vec<f32>)]) -> Result<()>;
    async fn delete_document(&self, doc_id: &str) -> Result<()>;
    async fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<(Chunk, f32)>>;
    async fn chunk_count(&self) -> Result<usize>;
    fn dim(&self) -> usize;
    fn backend_name(&self) -> &'static str;
}

/// Exact cosine-similarity vector store for local runs and offline unit tests.
pub struct InMemoryVectorStore {
    dim: usize,
    entries: RwLock<HashMap<String, (Chunk, Vec<f32>)>>,
}

impl InMemoryVectorStore {
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(TalonError::InvalidInput("vector dim must be > 0".into()));
        }
        Ok(Self {
            dim,
            entries: RwLock::new(HashMap::new()),
        })
    }
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn upsert_chunks(&self, items: &[(Chunk, Vec<f32>)]) -> Result<()> {
        for (_, vec) in items {
            if vec.len() != self.dim {
                return Err(TalonError::DimensionMismatch {
                    expected: self.dim,
                    actual: vec.len(),
                });
            }
        }
        let mut map = self
            .entries
            .write()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))?;
        for (chunk, vec) in items {
            map.insert(chunk.chunk_id.clone(), (chunk.clone(), vec.clone()));
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<()> {
        let mut map = self
            .entries
            .write()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))?;
        map.retain(|_, (chunk, _)| chunk.doc_id != doc_id);
        Ok(())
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
        let map = self
            .entries
            .read()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))?;
        let mut scored = Vec::with_capacity(map.len());
        for (chunk, vec) in map.values() {
            let sim = cosine_similarity(query_embedding, vec)?;
            scored.push((chunk.clone(), sim));
        }
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.chunk_id.cmp(&b.0.chunk_id))
        });
        scored.truncate(top_k);
        Ok(scored)
    }

    async fn chunk_count(&self) -> Result<usize> {
        let map = self
            .entries
            .read()
            .map_err(|_| TalonError::Storage("in-memory vector lock poisoned".into()))?;
        Ok(map.len())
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
    if dim == 0 || dim > 4096 {
        return Err(TalonError::InvalidInput(
            "pgvector dimension must be in 1..=4096".into(),
        ));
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

        for stmt in statements {
            sqlx::query(sqlx::AssertSqlSafe(stmt))
                .execute(&pool)
                .await
                .map_err(|e| TalonError::Storage(format!("pgvector migration failed: {e}")))?;
        }
        Ok(Self { pool, dim })
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    async fn upsert_chunks(&self, items: &[(Chunk, Vec<f32>)]) -> Result<()> {
        for (chunk, vec) in items {
            if vec.len() != self.dim {
                return Err(TalonError::DimensionMismatch {
                    expected: self.dim,
                    actual: vec.len(),
                });
            }
            let pg_vec = Vector::from(vec.clone());
            sqlx::query(
                "INSERT INTO talon_chunks (chunk_id, doc_id, chunk_index, title, body, metadata, embedding) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7) \
                 ON CONFLICT (chunk_id) DO UPDATE SET \
                 doc_id = EXCLUDED.doc_id, \
                 chunk_index = EXCLUDED.chunk_index, \
                 title = EXCLUDED.title, \
                 body = EXCLUDED.body, \
                 metadata = EXCLUDED.metadata, \
                 embedding = EXCLUDED.embedding",
            )
            .bind(&chunk.chunk_id)
            .bind(&chunk.doc_id)
            .bind(chunk.chunk_index as i32)
            .bind(&chunk.title)
            .bind(&chunk.body)
            .bind(&chunk.metadata)
            .bind(pg_vec)
            .execute(&self.pool)
            .await
            .map_err(|e| TalonError::Storage(format!("pgvector upsert failed: {e}")))?;
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM talon_chunks WHERE doc_id = $1")
            .bind(doc_id)
            .execute(&self.pool)
            .await
            .map_err(|e| TalonError::Storage(format!("pgvector delete failed: {e}")))?;
        Ok(())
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
        let pg_vec = Vector::from(query_embedding.to_vec());
        let rows = sqlx::query(
            "SELECT chunk_id, doc_id, chunk_index, title, body, metadata, \
                    (1.0 - (embedding <=> $1))::float4 AS similarity \
             FROM talon_chunks \
             ORDER BY embedding <=> $1 \
             LIMIT $2",
        )
        .bind(pg_vec)
        .bind(top_k as i64)
        .fetch_all(&self.pool)
        .await
        .map_err(|e| TalonError::Storage(format!("pgvector search failed: {e}")))?;

        let mut results = Vec::with_capacity(rows.len());
        for row in rows {
            let chunk_index: i32 = row.get("chunk_index");
            let similarity: f32 = row.get("similarity");
            results.push((
                Chunk {
                    chunk_id: row.get("chunk_id"),
                    doc_id: row.get("doc_id"),
                    chunk_index: chunk_index.max(0) as usize,
                    title: row.get("title"),
                    body: row.get("body"),
                    metadata: row.get("metadata"),
                },
                similarity,
            ));
        }
        Ok(results)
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
        assert_eq!(stmts.len(), 4);
        assert!(stmts[0].contains("vector"));
        assert!(stmts[1].contains("vector(64)"));
        assert!(stmts[3].contains("hnsw"));
    }

    #[tokio::test]
    #[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
    async fn pgvector_roundtrip() -> Result<()> {
        let url = std::env::var("DATABASE_URL")
            .map_err(|_| TalonError::InvalidInput("DATABASE_URL not set".into()))?;
        let store = PgVectorStore::connect_and_migrate(&url, 3).await?;
        let chunk = Chunk {
            chunk_id: "pgtest::0".into(),
            doc_id: "pgtest".into(),
            chunk_index: 0,
            title: "PG".into(),
            body: "hello pgvector".into(),
            metadata: serde_json::json!({}),
        };
        store.upsert_chunks(&[(chunk, vec![1.0, 0.0, 0.0])]).await?;
        let hits = store.search(&[1.0, 0.0, 0.0], 1).await?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.doc_id, "pgtest");
        store.delete_document("pgtest").await?;
        Ok(())
    }
}
