use std::collections::HashMap;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use talon_core::{
    ChunkConfig, Document, FusionWeights, HybridMode, IndexStats, MAX_TOP_K, Result, SearchHit,
    SearchQuery, TalonError, chunk_document, fuse_linear, fuse_rrf,
};
use talon_embed::{Embedder, Reranker};
use tokio::sync::Mutex;
use tokio::task::JoinError;

use crate::lexical::TantivyIndex;
use crate::record::{DocumentRecord, StoredDocument};
use crate::vector::VectorStore;

/// Unified hybrid retrieval engine combining Tantivy BM25, a VectorStore (pgvector or in-memory),
/// configurable fusion (RRF or JAX-calibrated linear), and optional ONNX cross-encoder reranking.
///
/// Both stores hold complete documents, so either can restore the other. A write goes to the vector
/// store first and is undone there if the Tantivy commit then fails; `open` repairs what an
/// interrupted process left behind.
pub struct HybridEngine {
    inner: Arc<EngineInner>,
}

struct EngineInner {
    lexical: TantivyIndex,
    vectors: Arc<dyn VectorStore>,
    embedder: Arc<dyn Embedder>,
    reranker: Option<Arc<dyn Reranker>>,
    chunk_config: ChunkConfig,
    fusion_weights: FusionWeights,
    documents: RwLock<HashMap<String, Document>>,
    /// Held for a whole write, so that the two stores see writes in the same order.
    writes: Mutex<()>,
}

impl HybridEngine {
    /// Create an engine over empty stores. Use [`HybridEngine::open`] for stores with content.
    pub fn new(
        lexical: TantivyIndex,
        vectors: Arc<dyn VectorStore>,
        embedder: Arc<dyn Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
        chunk_config: ChunkConfig,
        fusion_weights: FusionWeights,
    ) -> Result<Self> {
        if lexical.chunk_count() > 0 {
            return Err(TalonError::InvalidInput(
                "the lexical index already has content; use HybridEngine::open".into(),
            ));
        }
        Self::build(
            lexical,
            vectors,
            embedder,
            reranker,
            chunk_config,
            fusion_weights,
        )
    }

    /// Create an engine over persistent stores, restoring the documents they hold and bringing the
    /// two stores in step.
    ///
    /// Documents found in only one store are copied to the other, and the newer of two different
    /// versions wins. Documents saved by releases that stored only chunks are rebuilt from those
    /// and embedded again. Vectors made by another model are an error unless `reembed` is set, in
    /// which case they are recomputed.
    pub async fn open(
        lexical: TantivyIndex,
        vectors: Arc<dyn VectorStore>,
        embedder: Arc<dyn Embedder>,
        reranker: Option<Arc<dyn Reranker>>,
        chunk_config: ChunkConfig,
        fusion_weights: FusionWeights,
        reembed: bool,
    ) -> Result<Self> {
        let engine = Self::build(
            lexical,
            vectors,
            embedder,
            reranker,
            chunk_config,
            fusion_weights,
        )?;
        engine.inner.restore(reembed).await?;
        Ok(engine)
    }

    fn build(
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
            inner: Arc::new(EngineInner {
                lexical,
                vectors,
                embedder,
                reranker,
                chunk_config,
                fusion_weights,
                documents: RwLock::new(HashMap::new()),
                writes: Mutex::new(()),
            }),
        })
    }

    /// Add a document, or replace the one with the same id. Returns its number of chunks.
    ///
    /// On failure the previous version stays in place. Once started, the write completes even if
    /// the returned future is dropped.
    pub async fn ingest_document(&self, doc: Document) -> Result<usize> {
        let inner = Arc::clone(&self.inner);
        tokio::spawn(async move { inner.ingest(doc).await })
            .await
            .map_err(task_failed)?
    }

    /// Delete a document. Returns whether it existed.
    pub async fn delete_document(&self, doc_id: &str) -> Result<bool> {
        let inner = Arc::clone(&self.inner);
        let doc_id = doc_id.to_string();
        tokio::spawn(async move { inner.delete(doc_id).await })
            .await
            .map_err(task_failed)?
    }

    pub fn list_documents(&self) -> Result<Vec<Document>> {
        let mut list: Vec<Document> = self.inner.read_documents()?.values().cloned().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(list)
    }

    pub fn get_document(&self, doc_id: &str) -> Result<Option<Document>> {
        Ok(self.inner.read_documents()?.get(doc_id).cloned())
    }

    pub async fn hybrid_search(&self, query: &SearchQuery) -> Result<Vec<SearchHit>> {
        query.validate()?;
        self.inner.search(query.clone()).await
    }

    pub async fn stats(&self) -> Result<IndexStats> {
        let document_count = self.inner.read_documents()?.len();
        let chunk_count = self.inner.vectors.chunk_count().await?;
        Ok(IndexStats {
            document_count,
            chunk_count,
            embedding_dim: self.inner.embedder.dim(),
            vector_backend: self.inner.vectors.backend_name().to_string(),
        })
    }
}

fn task_failed(err: JoinError) -> TalonError {
    TalonError::Storage(format!("engine task failed: {err}"))
}

impl EngineInner {
    fn read_documents(&self) -> Result<RwLockReadGuard<'_, HashMap<String, Document>>> {
        self.documents
            .read()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))
    }

    fn write_documents(&self) -> Result<RwLockWriteGuard<'_, HashMap<String, Document>>> {
        self.documents
            .write()
            .map_err(|_| TalonError::Storage("document registry lock poisoned".into()))
    }

    /// Run CPU- or disk-bound work off the async workers.
    async fn blocking<T: Send + 'static>(
        self: &Arc<Self>,
        work: impl FnOnce(&Self) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let inner = Arc::clone(self);
        tokio::task::spawn_blocking(move || work(&inner))
            .await
            .map_err(task_failed)?
    }

    /// Chunk and embed a document, without touching the stores.
    fn build_record(&self, document: Document) -> Result<DocumentRecord> {
        let chunks = chunk_document(&document, self.chunk_config)?;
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
        if embeddings.iter().flatten().any(|v| !v.is_finite()) {
            return Err(TalonError::Inference(
                "embedder returned a non-finite value".into(),
            ));
        }
        let record = DocumentRecord::new(
            document,
            self.embedder.fingerprint(),
            chunks.into_iter().zip(embeddings).collect(),
        )?;
        record.check_dim(self.vectors.dim())?;
        Ok(record)
    }

    async fn ingest(self: &Arc<Self>, document: Document) -> Result<usize> {
        let record = self.blocking(move |e| e.build_record(document)).await?;
        let _guard = self.writes.lock().await;
        self.vectors.replace_document(&record).await?;
        let (record, committed) = self
            .blocking(move |e| {
                let committed = e.lexical.replace_documents(std::slice::from_ref(&record));
                Ok((record, committed))
            })
            .await?;
        if let Err(err) = committed {
            self.undo_vector_write(record.document.id).await;
            return Err(err);
        }
        self.write_documents()?
            .insert(record.document.id.clone(), record.document);
        Ok(record.chunks.len())
    }

    async fn delete(self: &Arc<Self>, doc_id: String) -> Result<bool> {
        let _guard = self.writes.lock().await;
        let stored = self.vectors.delete_document(&doc_id).await?;
        let id = doc_id.clone();
        if let Err(err) = self.blocking(move |e| e.lexical.delete_document(&id)).await {
            self.undo_vector_write(doc_id).await;
            return Err(err);
        }
        let listed = self.write_documents()?.remove(&doc_id).is_some();
        Ok(stored || listed)
    }

    /// After a failed Tantivy commit, return the vector store to the version Tantivy still has.
    async fn undo_vector_write(self: &Arc<Self>, doc_id: String) {
        let id = doc_id.clone();
        let undone = match self.blocking(move |e| e.lexical.load_document(&id)).await {
            Ok(Some(StoredDocument::Current(previous))) => {
                self.vectors.replace_document(&previous).await
            }
            Ok(_) => self.vectors.delete_document(&doc_id).await.map(|_| ()),
            Err(e) => Err(e),
        };
        if let Err(e) = undone {
            tracing::error!(
                "stores differ for document '{doc_id}' until the index is reopened: {e}"
            );
        }
    }

    /// See [`HybridEngine::open`].
    async fn restore(self: &Arc<Self>, reembed: bool) -> Result<()> {
        let guard = self.writes.lock().await;
        let mut local = self.blocking(|e| e.lexical.load_documents()).await?;

        let mut in_step = Vec::new();
        let mut for_lexical = Vec::new();
        let mut for_vectors = Vec::new();
        let mut stale = Vec::new();
        for (id, version) in self.vectors.list_versions().await? {
            let mine = match (local.remove(&id), version) {
                (Some(StoredDocument::Current(mine)), Some(theirs)) if mine.version == theirs => {
                    in_step.push(mine);
                    continue;
                }
                (Some(StoredDocument::Current(mine)), theirs)
                    if theirs
                        .as_ref()
                        .is_none_or(|t| t.updated_ms < mine.version.updated_ms) =>
                {
                    for_vectors.push(mine);
                    continue;
                }
                (mine, _) => mine,
            };
            match self.vectors.load_document(&id).await?.or(mine) {
                Some(StoredDocument::Current(theirs)) => for_lexical.push(theirs),
                Some(StoredDocument::Stale(document)) => stale.push(document),
                None => {}
            }
        }
        for stored in local.into_values() {
            match stored {
                StoredDocument::Current(mine) => for_vectors.push(mine),
                StoredDocument::Stale(document) => stale.push(document),
            }
        }

        let fingerprint = self.embedder.fingerprint();
        let mut foreign = Vec::new();
        for records in [&mut in_step, &mut for_lexical, &mut for_vectors] {
            foreign.extend(records.extract_if(.., |r| r.embedder != fingerprint));
        }
        if let Some(first) = foreign.first()
            && !reembed
        {
            return Err(TalonError::InvalidInput(format!(
                "{} stored document(s) were embedded with '{}', but the configured embedder is \
                 '{fingerprint}'; use the original model options, or --reembed to recompute the \
                 stored vectors",
                foreign.len(),
                first.embedder
            )));
        }
        stale.extend(foreign.into_iter().map(|record| record.document));

        for record in &for_vectors {
            self.vectors.replace_document(record).await?;
        }
        let for_lexical = self
            .blocking(move |e| {
                e.lexical.replace_documents(&for_lexical)?;
                Ok(for_lexical)
            })
            .await?;
        {
            let mut documents = self.write_documents()?;
            for record in in_step.into_iter().chain(for_vectors).chain(for_lexical) {
                documents.insert(record.document.id.clone(), record.document);
            }
        }

        drop(guard);
        if !stale.is_empty() {
            tracing::info!("embedding {} stored document(s) again", stale.len());
        }
        for document in stale {
            self.ingest(document).await?;
        }
        Ok(())
    }

    async fn search(self: &Arc<Self>, query: SearchQuery) -> Result<Vec<SearchHit>> {
        // More candidates than results, so that fusion and reranking can promote lower ranks.
        let candidate_k = query.top_k.saturating_mul(3).min(MAX_TOP_K);
        let rrf_k = query.rrf_k.unwrap_or(self.fusion_weights.rrf_k);

        let (query, lexical_hits, embedding) = self
            .blocking(move |e| {
                let lexical_hits = match query.mode {
                    HybridMode::DenseOnly => Vec::new(),
                    _ => e.lexical.search(&query.text, candidate_k)?,
                };
                let embedding = match query.mode {
                    HybridMode::LexicalOnly => None,
                    _ => Some(e.embedder.embed_one(&query.text)?),
                };
                Ok((query, lexical_hits, embedding))
            })
            .await?;
        let dense_hits = match embedding {
            Some(embedding) => self.vectors.search(&embedding, candidate_k).await?,
            None => Vec::new(),
        };

        let fused = match query.mode {
            HybridMode::LinearCalibrated => {
                fuse_linear(&lexical_hits, &dense_hits, self.fusion_weights, candidate_k)?
            }
            // For the single-source modes the other list is empty.
            HybridMode::Rrf | HybridMode::LexicalOnly | HybridMode::DenseOnly => {
                fuse_rrf(&lexical_hits, &dense_hits, rrf_k, candidate_k)?
            }
        };

        let top_k = query.top_k;
        let mut hits = if query.rerank && !fused.is_empty() {
            self.blocking(move |e| e.rerank(&query.text, fused)).await?
        } else {
            fused
        };
        hits.truncate(top_k);
        Ok(hits)
    }

    fn rerank(&self, query_text: &str, mut hits: Vec<SearchHit>) -> Result<Vec<SearchHit>> {
        let Some(reranker) = &self.reranker else {
            return Ok(hits);
        };
        let passages: Vec<String> = hits
            .iter()
            .map(|h| format!("{}\n{}", h.title, h.body))
            .collect();
        let refs: Vec<&str> = passages.iter().map(String::as_str).collect();
        let scores = reranker.score_batch(query_text, &refs)?;
        if scores.len() == hits.len() {
            for (hit, score) in hits.iter_mut().zip(scores) {
                hit.scores.rerank_score = Some(score);
            }
            hits.sort_by(|a, b| {
                let sa = a.scores.rerank_score.unwrap_or(f32::NEG_INFINITY);
                let sb = b.scores.rerank_score.unwrap_or(f32::NEG_INFINITY);
                sb.total_cmp(&sa).then_with(|| a.chunk_id.cmp(&b.chunk_id))
            });
        }
        Ok(hits)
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

    async fn engine_with_documents(count: usize, weights: FusionWeights) -> Result<HybridEngine> {
        let engine = HybridEngine::new(
            TantivyIndex::open_in_ram()?,
            Arc::new(InMemoryVectorStore::new(16)?),
            Arc::new(HashEmbedder::new(16)?),
            Some(Arc::new(OverlapReranker)),
            ChunkConfig::default(),
            weights,
        )?;
        // One long document yields many chunks in a single commit.
        engine
            .ingest_document(Document {
                id: "long".into(),
                title: "Numbers".into(),
                content: (0..count * 100)
                    .map(|i| format!("shared n{i}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                metadata: serde_json::Value::Null,
            })
            .await?;
        Ok(engine)
    }

    #[tokio::test]
    async fn hybrid_search_supports_top_k_up_to_the_maximum() -> Result<()> {
        let engine = engine_with_documents(150, FusionWeights::default()).await?;
        for mode in [
            HybridMode::Rrf,
            HybridMode::LinearCalibrated,
            HybridMode::LexicalOnly,
            HybridMode::DenseOnly,
        ] {
            for top_k in [1, 129, 200, MAX_TOP_K] {
                let mut query = SearchQuery::new("shared", top_k);
                query.mode = mode;
                query.rerank = true;
                assert_eq!(engine.hybrid_search(&query).await?.len(), top_k);
            }
        }
        let too_many = SearchQuery::new("shared", MAX_TOP_K + 1);
        assert!(engine.hybrid_search(&too_many).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn configured_rrf_k_is_the_default_and_the_query_overrides_it() -> Result<()> {
        let weights = FusionWeights {
            rrf_k: 9.0,
            ..FusionWeights::default()
        };
        let engine = engine_with_documents(1, weights).await?;
        let mut query = SearchQuery::new("shared", 1);
        query.mode = HybridMode::LexicalOnly;
        let top_score = |hits: Vec<SearchHit>| hits.first().map(|h| h.scores.fused_score);

        assert_eq!(top_score(engine.hybrid_search(&query).await?), Some(0.1));
        query.rrf_k = Some(3.0);
        assert_eq!(top_score(engine.hybrid_search(&query).await?), Some(0.25));
        query.rrf_k = Some(0.0);
        assert!(engine.hybrid_search(&query).await.is_err());
        Ok(())
    }
}
