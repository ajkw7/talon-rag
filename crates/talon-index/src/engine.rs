use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use talon_core::{
    ChunkConfig, Document, FusionWeights, HybridMode, IndexStats, Result, SearchHit, SearchQuery,
    TalonError, chunk_document, fuse_linear, fuse_rrf,
};
use talon_embed::{Embedder, Reranker};

use crate::lexical::TantivyIndex;
use crate::vector::VectorStore;

/// Unified hybrid retrieval engine combining Tantivy BM25, a VectorStore (pgvector or in-memory),
/// configurable fusion (RRF or JAX-calibrated linear), and optional ONNX cross-encoder reranking.
pub struct HybridEngine {
    lexical: TantivyIndex,
    vectors: Arc<dyn VectorStore>,
    embedder: Arc<dyn Embedder>,
    reranker: Option<Arc<dyn Reranker>>,
    chunk_config: ChunkConfig,
    fusion_weights: FusionWeights,
    documents: RwLock<HashMap<String, Document>>,
}

impl HybridEngine {
    pub fn new(
        lexical: TantivyIndex,
        vectors: Arc<dyn VectorStore>,
        embedder: Arc<dyn Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
        chunk_config: ChunkConfig,
        fusion_weights: FusionWeights,
    ) -> Result<Self> {
        chunk_config.validate()?;
        fusion_weights.validate()?;
        if vectors.dim() != embedder.dim() {
            return Err(TalonError::DimensionMismatch {
                expected: vectors.dim(),
                actual: embedder.dim(),
            });
        }
        Ok(Self {
            lexical,
            vectors,
            embedder,
            reranker,
            chunk_config,
            fusion_weights,
            documents: RwLock::new(HashMap::new()),
        })
    }

    pub async fn ingest_document(&self, doc: Document) -> Result<usize> {
        let chunks = chunk_document(&doc, self.chunk_config)?;
        let texts: Vec<String> = chunks
            .iter()
            .map(|c| format!("{}\n{}", c.title, c.body))
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let embeddings = self.embedder.embed_batch(&refs)?;
        if embeddings.len() != chunks.len() {
            return Err(TalonError::DimensionMismatch {
                expected: chunks.len(),
                actual: embeddings.len(),
            });
        }

        // Remove stale chunks for the same document before writing new ones.
        self.lexical.delete_document(&doc.id)?;
        self.vectors.delete_document(&doc.id).await?;

        self.lexical.upsert_chunks(&chunks)?;
        let pairs: Vec<_> = chunks.into_iter().zip(embeddings).collect();
        let count = pairs.len();
        self.vectors.upsert_chunks(&pairs).await?;

        let mut docs = self
            .documents
            .write()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))?;
        docs.insert(doc.id.clone(), doc);
        Ok(count)
    }

    pub async fn delete_document(&self, doc_id: &str) -> Result<bool> {
        self.lexical.delete_document(doc_id)?;
        self.vectors.delete_document(doc_id).await?;
        let mut docs = self
            .documents
            .write()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))?;
        Ok(docs.remove(doc_id).is_some())
    }

    pub fn list_documents(&self) -> Result<Vec<Document>> {
        let docs = self
            .documents
            .read()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))?;
        let mut list: Vec<Document> = docs.values().cloned().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(list)
    }

    pub fn get_document(&self, doc_id: &str) -> Result<Option<Document>> {
        let docs = self
            .documents
            .read()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))?;
        Ok(docs.get(doc_id).cloned())
    }

    pub async fn hybrid_search(&self, query: &SearchQuery) -> Result<Vec<SearchHit>> {
        query.validate()?;
        let candidate_k = (query.top_k.saturating_mul(3)).clamp(query.top_k, 128);

        let lexical_hits = match query.mode {
            HybridMode::DenseOnly => Vec::new(),
            _ => self.lexical.search(&query.text, candidate_k)?,
        };

        let dense_hits = match query.mode {
            HybridMode::LexicalOnly => Vec::new(),
            _ => {
                let q_emb = self.embedder.embed_one(&query.text)?;
                self.vectors.search(&q_emb, candidate_k).await?
            }
        };

        let mut fused = match query.mode {
            HybridMode::Rrf => fuse_rrf(&lexical_hits, &dense_hits, query.rrf_k, candidate_k)?,
            HybridMode::LinearCalibrated => {
                fuse_linear(&lexical_hits, &dense_hits, self.fusion_weights, candidate_k)?
            }
            HybridMode::LexicalOnly => fuse_rrf(&lexical_hits, &[], query.rrf_k, candidate_k)?,
            HybridMode::DenseOnly => fuse_rrf(&[], &dense_hits, query.rrf_k, candidate_k)?,
        };

        if query.rerank
            && let Some(reranker) = &self.reranker
            && !fused.is_empty()
        {
            let passages: Vec<String> = fused
                .iter()
                .map(|h| format!("{}\n{}", h.title, h.body))
                .collect();
            let refs: Vec<&str> = passages.iter().map(String::as_str).collect();
            let scores = reranker.score_batch(&query.text, &refs)?;
            if scores.len() == fused.len() {
                for (hit, score) in fused.iter_mut().zip(scores) {
                    hit.scores.rerank_score = Some(score);
                }
                fused.sort_by(|a, b| {
                    let sa = a.scores.rerank_score.unwrap_or(f32::NEG_INFINITY);
                    let sb = b.scores.rerank_score.unwrap_or(f32::NEG_INFINITY);
                    sb.total_cmp(&sa).then_with(|| a.chunk_id.cmp(&b.chunk_id))
                });
            }
        }

        fused.truncate(query.top_k);
        Ok(fused)
    }

    pub async fn stats(&self) -> Result<IndexStats> {
        let doc_count = self
            .documents
            .read()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))?
            .len();
        let chunk_count = self.vectors.chunk_count().await?;
        Ok(IndexStats {
            document_count: doc_count,
            chunk_count,
            embedding_dim: self.embedder.dim(),
            vector_backend: self.vectors.backend_name().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::InMemoryVectorStore;
    use talon_embed::{HashEmbedder, OverlapReranker};

    #[tokio::test]
    async fn hybrid_engine_ingests_searches_and_deletes() -> Result<()> {
        let lexical = TantivyIndex::open_in_ram()?;
        let embedder = Arc::new(HashEmbedder::new(64)?);
        let vectors = Arc::new(InMemoryVectorStore::new(64)?);
        let reranker = Arc::new(OverlapReranker);
        let engine = HybridEngine::new(
            lexical,
            vectors,
            embedder,
            Some(reranker),
            ChunkConfig::default(),
            FusionWeights::default(),
        )?;

        engine
            .ingest_document(Document {
                id: "mcp".into(),
                title: "Model Context Protocol".into(),
                content: "JSON-RPC server and client over stdio and Streamable HTTP.".into(),
                metadata: serde_json::json!({"topic": "protocol"}),
            })
            .await?;
        engine
            .ingest_document(Document {
                id: "rag".into(),
                title: "Hybrid Retrieval".into(),
                content: "Combines Tantivy BM25 lexical search with pgvector HNSW embeddings."
                    .into(),
                metadata: serde_json::json!({"topic": "search"}),
            })
            .await?;

        let mut q = SearchQuery::new("pgvector BM25 hybrid", 2);
        q.rerank = true;
        let hits = engine.hybrid_search(&q).await?;
        assert!(!hits.is_empty());
        assert_eq!(hits[0].doc_id, "rag");
        assert!(hits[0].scores.rerank_score.is_some());

        let stats = engine.stats().await?;
        assert_eq!(stats.document_count, 2);
        assert_eq!(stats.vector_backend, "memory");

        assert!(engine.delete_document("mcp").await?);
        assert_eq!(engine.stats().await?.document_count, 1);
        Ok(())
    }
}
