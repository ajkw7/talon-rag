use std::sync::Arc;

use serde_json::json;
use talon_core::{ChunkConfig, FusionWeights, Result};
use talon_embed::{HashEmbedder, OverlapReranker};
use talon_index::{HybridEngine, InMemoryVectorStore, TantivyIndex};
use talon_mcp::{McpClient, McpServer, build_router};

#[tokio::test]
async fn mcp_http_end_to_end() -> Result<()> {
    let lexical = TantivyIndex::open_in_ram()?;
    let embedder = Arc::new(HashEmbedder::new(64)?);
    let vectors = Arc::new(InMemoryVectorStore::new(64)?);
    let engine = Arc::new(HybridEngine::new(
        lexical,
        vectors,
        embedder,
        Some(Arc::new(OverlapReranker)),
        ChunkConfig::default(),
        FusionWeights::default(),
    )?);

    let router = build_router(McpServer::new(engine));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = McpClient::connect_http(format!("http://{addr}/mcp"))?;
    let init = client.initialize().await?;
    assert_eq!(init.server_info.name, "talon-rag");
    client.ping().await?;

    let tools = client.list_tools().await?;
    assert!(tools.iter().any(|t| t.name == "hybrid_search"));

    let ingest = client
        .call_tool(
            "ingest_document",
            json!({
                "id": "d1",
                "title": "JAX Fusion Calibration",
                "content": "Uses optax Adam and differentiable ListNet loss to tune hybrid weights."
            }),
        )
        .await?;
    assert!(!ingest.is_error);

    let search = client
        .call_tool(
            "hybrid_search",
            json!({ "query": "differentiable ListNet fusion", "top_k": 3, "rerank": true }),
        )
        .await?;
    assert!(!search.is_error);
    assert!(search.content[0].text.contains("JAX Fusion Calibration"));

    let resources = client.list_resources().await?;
    assert!(resources.iter().any(|r| r.uri == "corpus://stats"));
    let doc_res = client.read_resource("corpus://doc/d1").await?;
    assert!(doc_res.contents[0].text.contains("optax"));

    let prompts = client.list_prompts().await?;
    assert!(prompts.iter().any(|p| p.name == "grounded_qa"));
    let prompt = client
        .get_prompt(
            "grounded_qa",
            json!({ "question": "How is fusion calibrated?" }),
        )
        .await?;
    assert!(
        prompt.messages[0]
            .content
            .text
            .contains("JAX Fusion Calibration")
    );

    client.close().await?;
    server_task.abort();
    Ok(())
}
