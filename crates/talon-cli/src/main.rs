use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;
use talon_core::{
    ChunkConfig, Document, EvalQuery, FusionWeights, HybridMode, MAX_TOP_K, Result, SearchQuery,
    TalonError, evaluate_retrieval,
};
use talon_embed::{
    Embedder, HashEmbedder, OnnxEmbedder, OnnxReranker, OverlapReranker, Reranker, VocabTokenizer,
};
use talon_index::{HybridEngine, InMemoryVectorStore, PgVectorStore, TantivyIndex, VectorStore};
use talon_mcp::{McpClient, McpServer, serve_http, serve_stdio};

#[derive(Parser)]
#[command(
    name = "talon",
    version,
    about = "Hybrid retrieval + ONNX (ort) + MCP server/client"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum Transport {
    Stdio,
    Http,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModeArg {
    Rrf,
    Linear,
    Lexical,
    Dense,
}

impl From<ModeArg> for HybridMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::Rrf => Self::Rrf,
            ModeArg::Linear => Self::LinearCalibrated,
            ModeArg::Lexical => Self::LexicalOnly,
            ModeArg::Dense => Self::DenseOnly,
        }
    }
}

#[derive(clap::Args, Clone)]
struct EngineArgs {
    /// Directory for a persistent index.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// PostgreSQL + pgvector database, which persists the index with or without --data-dir.
    #[arg(long, env = "DATABASE_URL")]
    database_url: Option<String>,
    #[arg(long)]
    embed_onnx: Option<PathBuf>,
    #[arg(long)]
    rerank_onnx: Option<PathBuf>,
    #[arg(long)]
    vocab: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    embed_dim: usize,
    #[arg(long, default_value_t = 32)]
    max_seq_len: usize,
    #[arg(long)]
    fusion_config: Option<PathBuf>,
    /// Recompute stored vectors that were made by a different embedding model.
    #[arg(long, default_value_t = false)]
    reembed: bool,
}

impl EngineArgs {
    fn is_persistent(&self) -> bool {
        self.data_dir.is_some() || self.database_url.is_some()
    }

    fn warn_if_empty(&self) {
        if !self.is_persistent() {
            eprintln!("warning: without --data-dir or --database-url the index is empty");
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Start the MCP server over stdio or Streamable HTTP.
    ServeMcp {
        #[arg(long, value_enum, default_value_t = Transport::Stdio)]
        transport: Transport,
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: SocketAddr,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Call a JSON-RPC method on an MCP server via HTTP or stdio subprocess.
    McpCall {
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        stdio_cmd: Option<String>,
        #[arg(long)]
        stdio_arg: Vec<String>,
        #[arg(long)]
        method: String,
        #[arg(long)]
        params: Option<String>,
    },
    /// Ingest a text or markdown file into the hybrid index.
    Ingest {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        id: String,
        #[arg(long)]
        title: String,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Run a hybrid search query against the index.
    Search {
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long, value_enum, default_value_t = ModeArg::Rrf)]
        mode: ModeArg,
        #[arg(long, default_value_t = false)]
        rerank: bool,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Evaluate retrieval quality (Recall@k, MRR@k, NDCG@k) on a JSONL dataset.
    Eval {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 5)]
        k: usize,
        #[arg(long, value_enum, default_value_t = ModeArg::Rrf)]
        mode: ModeArg,
        #[command(flatten)]
        engine: EngineArgs,
    },
}

fn load_fusion_weights(path: &Option<PathBuf>) -> Result<FusionWeights> {
    let Some(p) = path else {
        return Ok(FusionWeights::default());
    };
    let raw = std::fs::read_to_string(p)?;
    let weights: FusionWeights = serde_json::from_str(&raw)?;
    weights.validate()?;
    Ok(weights)
}

async fn build_engine(args: &EngineArgs) -> Result<Arc<HybridEngine>> {
    let lexical = match &args.data_dir {
        Some(dir) => TantivyIndex::open_in_dir(&dir.join("tantivy"))?,
        None => TantivyIndex::open_in_ram()?,
    };

    let embedder: Arc<dyn Embedder> = match (&args.embed_onnx, &args.vocab) {
        (Some(model_path), Some(vocab_path)) => {
            let tok = VocabTokenizer::from_json_file(vocab_path, args.max_seq_len)?;
            Arc::new(OnnxEmbedder::load(model_path, tok, args.embed_dim)?)
        }
        (Some(_), None) => {
            return Err(TalonError::InvalidInput(
                "--vocab is required when --embed-onnx is set".into(),
            ));
        }
        _ => Arc::new(HashEmbedder::new(args.embed_dim)?),
    };

    let reranker: Arc<dyn Reranker> = match (&args.rerank_onnx, &args.vocab) {
        (Some(model_path), Some(vocab_path)) => {
            let tok = VocabTokenizer::from_json_file(vocab_path, args.max_seq_len)?;
            Arc::new(OnnxReranker::load(model_path, tok)?)
        }
        (Some(_), None) => {
            return Err(TalonError::InvalidInput(
                "--vocab is required when --rerank-onnx is set".into(),
            ));
        }
        _ => Arc::new(OverlapReranker),
    };

    let vectors: Arc<dyn VectorStore> = match &args.database_url {
        Some(url) => Arc::new(PgVectorStore::connect_and_migrate(url, embedder.dim()).await?),
        None => Arc::new(InMemoryVectorStore::new(embedder.dim())?),
    };

    let weights = load_fusion_weights(&args.fusion_config)?;
    let engine = HybridEngine::open(
        lexical,
        vectors,
        embedder,
        Some(reranker),
        ChunkConfig::default(),
        weights,
        args.reembed,
    )
    .await?;
    Ok(Arc::new(engine))
}

async fn run_ingest(file: PathBuf, id: String, title: String, args: EngineArgs) -> Result<()> {
    if !args.is_persistent() {
        return Err(TalonError::InvalidInput(
            "ingest needs --data-dir or --database-url, otherwise nothing is saved".into(),
        ));
    }
    let content = std::fs::read_to_string(&file)?;
    let engine = build_engine(&args).await?;
    let chunks = engine
        .ingest_document(Document {
            id: id.clone(),
            title,
            content,
            metadata: serde_json::json!({ "source": file.to_string_lossy() }),
        })
        .await?;
    println!("{}", serde_json::json!({ "id": id, "chunks": chunks }));
    Ok(())
}

async fn run_mcp_call(
    url: Option<String>,
    stdio_cmd: Option<String>,
    stdio_args: Vec<String>,
    method: String,
    params: Option<String>,
) -> Result<()> {
    let client = match (url, stdio_cmd) {
        (Some(u), None) => McpClient::connect_http(u)?,
        (None, Some(cmd)) => {
            let refs: Vec<&str> = stdio_args.iter().map(String::as_str).collect();
            McpClient::connect_stdio(&cmd, &refs)?
        }
        _ => {
            return Err(TalonError::InvalidInput(
                "specify exactly one of --url or --stdio-cmd".into(),
            ));
        }
    };
    let parsed_params: Option<Value> = match params {
        Some(raw) => Some(serde_json::from_str(&raw)?),
        None => None,
    };
    let _ = client.initialize().await?;
    let result = client.request(&method, parsed_params).await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    client.close().await
}

/// Retrieve up to `k` distinct documents, ranked by their best chunk.
///
/// Several chunks of one document can be among the results, so more are fetched until `k` documents
/// are found, the index is exhausted, or the search limit is reached.
async fn retrieve_documents(
    engine: &HybridEngine,
    text: &str,
    k: usize,
    mode: HybridMode,
) -> Result<Vec<String>> {
    let mut query = SearchQuery::new(text, k);
    query.mode = mode;
    loop {
        let hits = engine.hybrid_search(&query).await?;
        let exhausted = hits.len() < query.top_k || query.top_k == MAX_TOP_K;
        let mut seen = HashSet::new();
        let mut documents: Vec<String> = hits
            .into_iter()
            .map(|h| h.doc_id)
            .filter(|id| seen.insert(id.clone()))
            .collect();
        if documents.len() >= k || exhausted {
            documents.truncate(k);
            return Ok(documents);
        }
        query.top_k = query.top_k.saturating_mul(2).min(MAX_TOP_K);
    }
}

async fn run_eval(dataset: PathBuf, k: usize, mode: ModeArg, args: EngineArgs) -> Result<()> {
    args.warn_if_empty();
    let engine = build_engine(&args).await?;
    let raw = std::fs::read_to_string(dataset)?;
    let mut rows = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let eq: EvalQuery = serde_json::from_str(trimmed)?;
        let retrieved = retrieve_documents(&engine, &eq.query, k, mode.into()).await?;
        rows.push((retrieved, eq.relevant_doc_ids));
    }
    let summary = evaluate_retrieval(&rows, k);
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    let res = match cli.command {
        Commands::ServeMcp {
            transport,
            bind,
            engine,
        } => match build_engine(&engine).await {
            Ok(eng) => {
                let server = McpServer::new(eng);
                match transport {
                    Transport::Stdio => serve_stdio(server).await,
                    Transport::Http => serve_http(server, bind).await,
                }
            }
            Err(e) => Err(e),
        },
        Commands::McpCall {
            url,
            stdio_cmd,
            stdio_arg,
            method,
            params,
        } => run_mcp_call(url, stdio_cmd, stdio_arg, method, params).await,
        Commands::Ingest {
            file,
            id,
            title,
            engine,
        } => run_ingest(file, id, title, engine).await,
        Commands::Search {
            query,
            top_k,
            mode,
            rerank,
            engine,
        } => {
            engine.warn_if_empty();
            match build_engine(&engine).await {
                Ok(eng) => {
                    let mut q = SearchQuery::new(query, top_k);
                    q.mode = mode.into();
                    q.rerank = rerank;
                    match eng.hybrid_search(&q).await {
                        Ok(hits) => serde_json::to_string_pretty(&hits)
                            .map(|s| println!("{s}"))
                            .map_err(TalonError::Serialization),
                        Err(e) => Err(e),
                    }
                }
                Err(e) => Err(e),
            }
        }
        Commands::Eval {
            dataset,
            k,
            mode,
            engine,
        } => run_eval(dataset, k, mode, engine).await,
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn eval_retrieval_counts_each_document_once() -> Result<()> {
        let engine = HybridEngine::new(
            TantivyIndex::open_in_ram()?,
            Arc::new(InMemoryVectorStore::new(32)?),
            Arc::new(HashEmbedder::new(32)?),
            None,
            ChunkConfig::default(),
            FusionWeights::default(),
        )?;
        // The long document has many chunks that all outrank the relevant short one.
        for (id, content) in [
            ("long", "pgvector ".repeat(2000)),
            ("short", format!("pgvector {}", "filler ".repeat(100))),
        ] {
            engine
                .ingest_document(Document {
                    id: id.into(),
                    title: "Doc".into(),
                    content,
                    metadata: Value::Null,
                })
                .await?;
        }

        let mode = HybridMode::LexicalOnly;
        let mut chunk_query = SearchQuery::new("pgvector", 2);
        chunk_query.mode = mode;
        let hits = engine.hybrid_search(&chunk_query).await?;
        assert!(hits.iter().all(|h| h.doc_id == "long"));

        let retrieved = retrieve_documents(&engine, "pgvector", 2, mode).await?;
        assert_eq!(retrieved, ["long", "short"]);
        let summary = evaluate_retrieval(&[(retrieved, vec!["short".into()])], 2);
        assert!((summary.recall_at_k - 1.0).abs() < 1e-9);

        // Fewer documents than k: every chunk is searched, and the result is just shorter.
        let all = retrieve_documents(&engine, "pgvector", 5, mode).await?;
        assert_eq!(all, ["long", "short"]);
        Ok(())
    }
}
