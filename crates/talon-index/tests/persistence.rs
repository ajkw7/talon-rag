use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use talon_core::{
    Chunk, ChunkConfig, Document, FusionWeights, HybridMode, Result, SearchQuery, TalonError,
    chunk_document,
};
use talon_embed::HashEmbedder;
use talon_index::{
    DocumentRecord, HybridEngine, InMemoryVectorStore, RecordVersion, StoredDocument, TantivyIndex,
    VectorStore,
};
use tantivy::schema::{STORED, STRING, Schema, TEXT};
use tantivy::{Index, TantivyDocument};

const DIM: usize = 32;

fn document(id: &str, content: &str) -> Document {
    Document {
        id: id.into(),
        title: format!("Title {id}"),
        content: content.into(),
        metadata: serde_json::json!({ "source": id }),
    }
}

async fn open_with(
    lexical: TantivyIndex,
    vectors: Arc<dyn VectorStore>,
    dim: usize,
    reembed: bool,
) -> Result<HybridEngine> {
    HybridEngine::open(
        lexical,
        vectors,
        Arc::new(HashEmbedder::new(dim)?),
        None,
        ChunkConfig::default(),
        FusionWeights::default(),
        reembed,
    )
    .await
}

/// Open `dir` like a new process would, with nothing in memory.
async fn open_dir(dir: &Path) -> Result<HybridEngine> {
    let vectors = Arc::new(InMemoryVectorStore::new(DIM)?);
    open_with(TantivyIndex::open_in_dir(dir)?, vectors, DIM, false).await
}

/// Ids and bodies found by one retrieval mode, sorted.
async fn found(engine: &HybridEngine, text: &str, mode: HybridMode) -> Result<Vec<String>> {
    let mut query = SearchQuery::new(text, 50);
    query.mode = mode;
    let mut hits: Vec<String> = engine
        .hybrid_search(&query)
        .await?
        .into_iter()
        .map(|h| format!("{} {}", h.chunk_id, h.body))
        .collect();
    hits.sort();
    Ok(hits)
}

/// Assert that the registry, Tantivy and the vector store all hold exactly `expected`.
async fn assert_holds(engine: &HybridEngine, expected: &[Document]) -> Result<()> {
    assert_eq!(engine.list_documents()?, expected);
    let mut chunks = Vec::new();
    for doc in expected {
        for chunk in chunk_document(doc, ChunkConfig::default())? {
            chunks.push(format!("{} {}", chunk.chunk_id, chunk.body));
        }
    }
    chunks.sort();
    // Every title contains the word "title", so this lexical query matches every chunk.
    let lexical = found(engine, "title", HybridMode::LexicalOnly).await?;
    assert_eq!(lexical, chunks);
    let dense = found(engine, "title", HybridMode::DenseOnly).await?;
    assert_eq!(dense, chunks);
    let stats = engine.stats().await?;
    assert_eq!(stats.document_count, expected.len());
    assert_eq!(stats.chunk_count, chunks.len());
    Ok(())
}

fn long_text(prefix: &str, words: usize) -> String {
    (0..words)
        .map(|i| format!("{prefix}{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[tokio::test]
async fn data_dir_restores_documents_and_vectors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // Line breaks show that the original is stored, not text put together from chunks.
    let a = document("a", &long_text("alpha\n\n", 300));
    let b = document("b", "second document");
    {
        let engine = open_dir(dir.path()).await?;
        engine.ingest_document(document("a", "old text")).await?;
        engine.ingest_document(a.clone()).await?;
        engine.ingest_document(b.clone()).await?;
        engine.ingest_document(document("c", "deleted")).await?;
        assert!(engine.delete_document("c").await?);
        assert_holds(&engine, &[a.clone(), b.clone()]).await?;
    }
    {
        let engine = open_dir(dir.path()).await?;
        assert_holds(&engine, &[a.clone(), b.clone()]).await?;
        assert!(engine.delete_document("a").await?);
        assert!(!engine.delete_document("a").await?);
    }
    assert_holds(&open_dir(dir.path()).await?, &[b]).await
}

/// Create an index holding only chunks, as the first release did.
fn write_legacy_dir(dir: &Path, documents: &[Document]) -> tantivy::Result<()> {
    let mut schema = Schema::builder();
    let chunk_id = schema.add_text_field("chunk_id", STRING | STORED);
    let doc_id = schema.add_text_field("doc_id", STRING | STORED);
    let chunk_index = schema.add_u64_field("chunk_index", STORED);
    let title = schema.add_text_field("title", TEXT | STORED);
    let body = schema.add_text_field("body", TEXT | STORED);
    let metadata_json = schema.add_text_field("metadata_json", STORED);
    let index = Index::create_in_dir(dir, schema.build())?;
    let mut writer = index.writer(50_000_000)?;
    for doc in documents {
        let chunks: Vec<Chunk> = chunk_document(doc, ChunkConfig::default()).unwrap_or_default();
        for chunk in chunks {
            let mut stored = TantivyDocument::default();
            stored.add_text(chunk_id, &chunk.chunk_id);
            stored.add_text(doc_id, &chunk.doc_id);
            stored.add_u64(chunk_index, chunk.chunk_index as u64);
            stored.add_text(title, &chunk.title);
            stored.add_text(body, &chunk.body);
            stored.add_text(metadata_json, chunk.metadata.to_string());
            writer.add_document(stored)?;
        }
    }
    writer.commit()?;
    Ok(())
}

#[tokio::test]
async fn data_dir_with_only_chunks_is_rebuilt() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let documents = [
        document("a", &long_text("alpha", 500)),
        document("b", "short"),
    ];
    write_legacy_dir(dir.path(), &documents).map_err(|e| TalonError::Storage(e.to_string()))?;
    assert_holds(&open_dir(dir.path()).await?, &documents).await?;
    // The second time everything is read back as stored.
    let index = TantivyIndex::open_in_dir(dir.path())?;
    for stored in index.load_documents()?.values() {
        assert!(matches!(stored, StoredDocument::Current(_)));
    }
    drop(index);
    assert_holds(&open_dir(dir.path()).await?, &documents).await
}

#[tokio::test]
async fn changed_embedder_is_an_error_until_reembedding() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let doc = document("a", "some text");
    open_dir(dir.path())
        .await?
        .ingest_document(doc.clone())
        .await?;

    let path = dir.path();
    let reopen = |reembed| async move {
        let vectors = Arc::new(InMemoryVectorStore::new(64)?);
        open_with(TantivyIndex::open_in_dir(path)?, vectors, 64, reembed).await
    };
    let message = reopen(false)
        .await
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(message.contains("hash-v1:dim32"), "{message}");
    assert!(message.contains("--reembed"), "{message}");

    assert_holds(&reopen(true).await?, std::slice::from_ref(&doc)).await?;
    assert_holds(&reopen(false).await?, &[doc]).await
}

#[tokio::test]
async fn new_refuses_an_index_with_content() -> Result<()> {
    let dir = tempfile::tempdir()?;
    open_dir(dir.path())
        .await?
        .ingest_document(document("a", "text"))
        .await?;
    let engine = HybridEngine::new(
        TantivyIndex::open_in_dir(dir.path())?,
        Arc::new(InMemoryVectorStore::new(DIM)?),
        Arc::new(HashEmbedder::new(DIM)?),
        None,
        ChunkConfig::default(),
        FusionWeights::default(),
    );
    assert!(engine.is_err());
    Ok(())
}

/// In-memory store that outlives an engine, can fail on demand, and is slow after each write.
struct TestStore {
    inner: InMemoryVectorStore,
    failing: AtomicBool,
    delay: Duration,
}

impl TestStore {
    fn new(delay_ms: u64) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            inner: InMemoryVectorStore::new(DIM)?,
            failing: AtomicBool::new(false),
            delay: Duration::from_millis(delay_ms),
        }))
    }

    fn check(&self) -> Result<()> {
        if self.failing.load(Ordering::SeqCst) {
            return Err(TalonError::Storage("simulated outage".into()));
        }
        Ok(())
    }
}

#[async_trait]
impl VectorStore for TestStore {
    async fn replace_document(&self, record: &DocumentRecord) -> Result<()> {
        self.check()?;
        self.inner.replace_document(record).await?;
        tokio::time::sleep(self.delay).await;
        Ok(())
    }
    async fn delete_document(&self, doc_id: &str) -> Result<bool> {
        self.check()?;
        self.inner.delete_document(doc_id).await
    }
    async fn list_versions(&self) -> Result<HashMap<String, Option<RecordVersion>>> {
        self.inner.list_versions().await
    }
    async fn load_document(&self, doc_id: &str) -> Result<Option<StoredDocument>> {
        self.inner.load_document(doc_id).await
    }
    async fn search(&self, query_embedding: &[f32], top_k: usize) -> Result<Vec<(Chunk, f32)>> {
        self.inner.search(query_embedding, top_k).await
    }
    async fn chunk_count(&self) -> Result<usize> {
        self.inner.chunk_count().await
    }
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn backend_name(&self) -> &'static str {
        "test"
    }
}

#[tokio::test]
async fn failed_vector_write_keeps_the_previous_version() -> Result<()> {
    let store = TestStore::new(0)?;
    let engine = open_with(TantivyIndex::open_in_ram()?, store.clone(), DIM, false).await?;
    let old = document("a", &long_text("old", 200));
    engine.ingest_document(old.clone()).await?;

    store.failing.store(true, Ordering::SeqCst);
    assert!(
        engine
            .ingest_document(document("a", "new text"))
            .await
            .is_err()
    );
    assert!(
        engine
            .ingest_document(document("b", "another"))
            .await
            .is_err()
    );
    assert!(engine.delete_document("a").await.is_err());
    assert_holds(&engine, &[old]).await?;

    store.failing.store(false, Ordering::SeqCst);
    let new = document("a", "new text");
    engine.ingest_document(new.clone()).await?;
    assert_holds(&engine, &[new]).await
}

#[tokio::test]
async fn failed_lexical_commit_restores_the_vector_store() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = TestStore::new(0)?;
    let engine = open_with(
        TantivyIndex::open_in_dir(dir.path())?,
        store.clone(),
        DIM,
        false,
    )
    .await?;
    let old = document("a", "old text");
    engine.ingest_document(old.clone()).await?;

    // Tantivy commits by replacing meta.json, which a directory of that name prevents.
    let meta = dir.path().join("meta.json");
    let saved = dir.path().join("meta.saved");
    std::fs::rename(&meta, &saved)?;
    std::fs::create_dir(&meta)?;
    let changed = engine.ingest_document(document("a", "new text")).await;
    let added = engine.ingest_document(document("b", "another")).await;
    let deleted = engine.delete_document("a").await;
    std::fs::remove_dir(&meta)?;
    std::fs::rename(&saved, &meta)?;

    assert!(changed.is_err() && added.is_err() && deleted.is_err());
    assert_holds(&engine, std::slice::from_ref(&old)).await?;

    // The engine works again, and nothing from the failed writes comes back with the next commit.
    let c = document("c", "third");
    engine.ingest_document(c.clone()).await?;
    assert_holds(&engine, &[old, c]).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_and_abandoned_writes_leave_the_stores_equal() -> Result<()> {
    let store = TestStore::new(5)?;
    let engine = open_with(TantivyIndex::open_in_ram()?, store, DIM, false).await?;
    let engine = Arc::new(engine);
    let tasks: Vec<_> = (0..12)
        .map(|i| {
            let engine = Arc::clone(&engine);
            tokio::spawn(async move {
                // Different lengths, so that a mix of two versions would leave extra chunks.
                let doc = document("a", &long_text(&format!("v{i}w"), 100 * i + 1));
                engine.ingest_document(doc).await
            })
        })
        .collect();
    for task in tasks {
        task.await
            .map_err(|e| TalonError::Storage(e.to_string()))??;
    }
    let winner = engine.list_documents()?;
    assert_eq!(winner.len(), 1);
    assert_holds(&engine, &winner).await?;

    // A caller that goes away, such as a closed HTTP request, does not stop a write half way.
    let last = document("a", "last");
    let abandoned = tokio::time::timeout(
        Duration::from_millis(1),
        engine.ingest_document(last.clone()),
    )
    .await;
    assert!(abandoned.is_err());
    let marker = document("b", "marker");
    engine.ingest_document(marker.clone()).await?;
    for _ in 0..100 {
        if engine.get_document("a")?.as_ref() == Some(&last) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_holds(&engine, &[last, marker]).await
}

#[tokio::test]
async fn open_brings_differing_stores_in_step() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let only_lexical = document("a", "only in tantivy");
    let old = document("b", "old version");
    {
        let engine = open_dir(dir.path()).await?;
        engine.ingest_document(only_lexical.clone()).await?;
        engine.ingest_document(old).await?;
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
    // As left behind by a process that stopped after the vector store write.
    let store = TestStore::new(0)?;
    let newer = document("b", "newer version");
    let only_vectors = document("c", "only in the vector store");
    {
        let other = open_with(TantivyIndex::open_in_ram()?, store.clone(), DIM, false).await?;
        other.ingest_document(newer.clone()).await?;
        other.ingest_document(only_vectors.clone()).await?;
    }
    let expected = [only_lexical, newer, only_vectors];
    let engine = open_with(
        TantivyIndex::open_in_dir(dir.path())?,
        store.clone(),
        DIM,
        false,
    )
    .await?;
    assert_holds(&engine, &expected).await?;
    drop(engine);
    // Tantivy alone now has everything too.
    assert_holds(&open_dir(dir.path()).await?, &expected).await?;

    // With no data directory, the lexical index is rebuilt from the vector store.
    let engine = open_with(TantivyIndex::open_in_ram()?, store, DIM, false).await?;
    assert_holds(&engine, &expected).await
}
