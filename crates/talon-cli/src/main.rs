use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;
use talon_core::{
    ChunkConfig, Document, EvalQuery, FusionWeights, HybridMode, Result, SearchQuery, TalonError,
    evaluate_retrieval,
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
    #[arg(long)]
    data_dir: Option<PathBuf>,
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
        _ => Arc::new(OverlapReranker),
    };

    let vectors: Arc<dyn VectorStore> = match &args.database_url {
        Some(url) => Arc::new(PgVectorStore::connect_and_migrate(url, embedder.dim()).await?),
        None => Arc::new(InMemoryVectorStore::new(embedder.dim())?),
    };

    let weights = load_fusion_weights(&args.fusion_config)?;
    Ok(Arc::new(HybridEngine::new(
        lexical,
        vectors,
        embedder,
        Some(reranker),
        ChunkConfig::default(),
        weights,
    )?))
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

async fn run_eval(dataset: PathBuf, k: usize, mode: ModeArg, args: EngineArgs) -> Result<()> {
    let engine = build_engine(&args).await?;
    let raw = std::fs::read_to_string(dataset)?;
    let mut rows = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let eq: EvalQuery = serde_json::from_str(trimmed)?;
        let mut q = SearchQuery::new(eq.query, k);
        q.mode = mode.into();
        let hits = engine.hybrid_search(&q).await?;
        let retrieved: Vec<String> = hits.into_iter().map(|h| h.doc_id).collect();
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
        } => match (std::fs::read_to_string(&file), build_engine(&engine).await) {
            (Ok(content), Ok(eng)) => eng
                .ingest_document(Document {
                    id: id.clone(),
                    title,
                    content,
                    metadata: serde_json::json!({ "source": file.to_string_lossy() }),
                })
                .await
                .map(|chunks| println!("{}", serde_json::json!({ "id": id, "chunks": chunks }))),
            (Err(e), _) => Err(TalonError::Io(e)),
            (_, Err(e)) => Err(e),
        },
        Commands::Search {
            query,
            top_k,
            mode,
            rerank,
            engine,
        } => match build_engine(&engine).await {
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
        },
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
