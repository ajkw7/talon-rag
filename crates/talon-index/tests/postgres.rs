//! Run with `DATABASE_URL` set to a server where databases can be created:
//! `cargo test -p talon-index --test postgres -- --ignored`

use std::sync::Arc;

use sqlx::postgres::PgConnectOptions;
use sqlx::{ConnectOptions, Connection, PgConnection};
use talon_core::{
    ChunkConfig, Document, FusionWeights, HybridMode, Result, SearchQuery, TalonError,
};
use talon_embed::HashEmbedder;
use talon_index::{DocumentRecord, HybridEngine, PgVectorStore, TantivyIndex, VectorStore};

const DIM: usize = 32;

fn sql_error(e: sqlx::Error) -> TalonError {
    TalonError::Storage(e.to_string())
}

async fn execute(connection: &mut PgConnection, sql: String) -> Result<()> {
    sqlx::query(sqlx::AssertSqlSafe(sql))
        .execute(connection)
        .await
        .map_err(sql_error)?;
    Ok(())
}

/// Create an empty database for one test and return its URL.
async fn fresh_database(name: &str) -> Result<String> {
    let url = std::env::var("DATABASE_URL")
        .map_err(|_| TalonError::InvalidInput("DATABASE_URL not set".into()))?;
    let options: PgConnectOptions = url.parse().map_err(sql_error)?;
    let mut admin = options.connect().await.map_err(sql_error)?;
    let database = format!("talon_test_{name}");
    execute(
        &mut admin,
        format!("DROP DATABASE IF EXISTS {database} WITH (FORCE)"),
    )
    .await?;
    execute(&mut admin, format!("CREATE DATABASE {database}")).await?;
    admin.close().await.map_err(sql_error)?;
    Ok(options.database(&database).to_url_lossy().to_string())
}

async fn connect(url: &str) -> Result<PgConnection> {
    PgConnection::connect(url).await.map_err(sql_error)
}

fn document(id: &str, content: &str) -> Document {
    Document {
        id: id.into(),
        title: format!("Title {id}"),
        content: content.into(),
        metadata: serde_json::json!({ "source": id }),
    }
}

async fn open(lexical: TantivyIndex, url: &str) -> Result<HybridEngine> {
    HybridEngine::open(
        lexical,
        Arc::new(PgVectorStore::connect_and_migrate(url, DIM).await?),
        Arc::new(HashEmbedder::new(DIM)?),
        None,
        ChunkConfig::default(),
        FusionWeights::default(),
        false,
    )
    .await
}

async fn hit_count(engine: &HybridEngine, mode: HybridMode) -> Result<usize> {
    let mut query = SearchQuery::new("title", 256);
    query.mode = mode;
    Ok(engine.hybrid_search(&query).await?.len())
}

fn message<T>(result: Result<T>) -> String {
    result.err().map(|e| e.to_string()).unwrap_or_default()
}

#[tokio::test]
#[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
async fn pgvector_roundtrip() -> Result<()> {
    let url = fresh_database("roundtrip").await?;
    let store = PgVectorStore::connect_and_migrate(&url, 3).await?;
    let doc = document("pgtest", "hello pgvector");
    let chunks = talon_core::chunk_document(&doc, ChunkConfig::default())?
        .into_iter()
        .map(|chunk| (chunk, vec![1.0, 0.0, 0.0]))
        .collect();
    let record = DocumentRecord::new(doc, "test".into(), chunks)?;
    store.replace_document(&record).await?;
    let hits = store.search(&[1.0, 0.0, 0.0], 1).await?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0.doc_id, "pgtest");
    // A zero vector has no cosine similarity: no hits, but no error either.
    assert!(store.search(&[0.0, 0.0, 0.0], 1).await?.is_empty());
    assert!(store.delete_document("pgtest").await?);
    assert!(!store.delete_document("pgtest").await?);
    assert_eq!(store.chunk_count().await?, 0);
    Ok(())
}

#[tokio::test]
#[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
async fn postgres_restores_documents_with_and_without_a_data_dir() -> Result<()> {
    let url = fresh_database("restore").await?;
    let dir = tempfile::tempdir()?;
    let words: Vec<String> = (0..300).map(|i| format!("w{i}")).collect();
    let documents = [
        document("a", &words.join("\n")),
        document("b", "second document"),
    ];
    {
        let engine = open(TantivyIndex::open_in_dir(dir.path())?, &url).await?;
        for doc in &documents {
            engine.ingest_document(doc.clone()).await?;
        }
    }
    for lexical in [
        TantivyIndex::open_in_dir(dir.path())?,
        TantivyIndex::open_in_ram()?,
    ] {
        let engine = open(lexical, &url).await?;
        assert_eq!(engine.list_documents()?, documents);
        assert_eq!(engine.stats().await?.chunk_count, 4);
        assert_eq!(hit_count(&engine, HybridMode::LexicalOnly).await?, 4);
        assert_eq!(hit_count(&engine, HybridMode::DenseOnly).await?, 4);
    }
    {
        let engine = open(TantivyIndex::open_in_ram()?, &url).await?;
        assert!(engine.delete_document("a").await?);
    }
    let engine = open(TantivyIndex::open_in_ram()?, &url).await?;
    assert_eq!(engine.list_documents()?, documents[1..]);

    // Tables from the first release have no talon_documents.
    execute(
        &mut connect(&url).await?,
        "DROP TABLE talon_documents".into(),
    )
    .await?;
    let engine = open(TantivyIndex::open_in_ram()?, &url).await?;
    assert_eq!(engine.list_documents()?, documents[1..]);
    assert_eq!(hit_count(&engine, HybridMode::DenseOnly).await?, 1);
    Ok(())
}

#[tokio::test]
#[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
async fn failed_replace_rolls_back() -> Result<()> {
    let url = fresh_database("rollback").await?;
    let engine = open(TantivyIndex::open_in_ram()?, &url).await?;
    let old = document("a", "old version");
    engine.ingest_document(old.clone()).await?;

    // The second chunk of the new version is refused, after the delete and the first insert.
    let mut connection = connect(&url).await?;
    execute(
        &mut connection,
        "ALTER TABLE talon_chunks ADD CONSTRAINT one_chunk CHECK (chunk_index < 1)".into(),
    )
    .await?;
    let long = document("a", &"new ".repeat(200));
    assert!(message(engine.ingest_document(long.clone()).await).contains("one_chunk"));
    assert_eq!(engine.list_documents()?, std::slice::from_ref(&old));
    assert_eq!(hit_count(&engine, HybridMode::LexicalOnly).await?, 1);
    assert_eq!(hit_count(&engine, HybridMode::DenseOnly).await?, 1);
    let reopened = open(TantivyIndex::open_in_ram()?, &url).await?;
    assert_eq!(reopened.list_documents()?, [old]);

    execute(
        &mut connection,
        "ALTER TABLE talon_chunks DROP CONSTRAINT one_chunk".into(),
    )
    .await?;
    assert_eq!(engine.ingest_document(long).await?, 2);
    Ok(())
}

#[tokio::test]
#[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
async fn search_returns_more_than_the_default_ef_search() -> Result<()> {
    let url = fresh_database("ef_search").await?;
    let engine = open(TantivyIndex::open_in_ram()?, &url).await?;
    let words: Vec<String> = (0..40_000).map(|i| format!("w{i}")).collect();
    let chunks = engine
        .ingest_document(document("a", &words.join(" ")))
        .await?;
    assert_eq!(chunks, 400);

    // Make the planner use the HNSW index, as it does by itself on a larger table, and turn off
    // iterative scans, which hide the limit but do not exist or are not the default before 1.0.
    let mut connection = connect(&url).await?;
    for setting in ["enable_seqscan", "enable_sort", "hnsw.iterative_scan"] {
        execute(
            &mut connection,
            format!("ALTER DATABASE talon_test_ef_search SET {setting} = off"),
        )
        .await?;
    }
    let store = PgVectorStore::connect_and_migrate(&url, DIM).await?;
    let query: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.7).sin()).collect();
    assert_eq!(store.search(&query, 256).await?.len(), 256);

    // The same scan without the setting shows that the index is used and that the limit is real.
    let mut plain = connect(&url).await?;
    let rows = sqlx::query("SELECT chunk_id FROM talon_chunks ORDER BY embedding <=> $1 LIMIT 256")
        .bind(pgvector::Vector::from(query))
        .fetch_all(&mut plain)
        .await
        .map_err(sql_error)?;
    assert_eq!(rows.len(), 40);
    Ok(())
}

#[tokio::test]
#[ignore = "requires live Postgres with pgvector via DATABASE_URL"]
async fn existing_table_with_another_dimension_is_an_error() -> Result<()> {
    let url = fresh_database("dimension").await?;
    PgVectorStore::connect_and_migrate(&url, 3).await?;
    let message = message(PgVectorStore::connect_and_migrate(&url, 4).await);
    assert!(message.contains("vector(3)"), "{message}");
    assert!(message.contains("vector(4)"), "{message}");
    PgVectorStore::connect_and_migrate(&url, 3).await?;
    Ok(())
}
