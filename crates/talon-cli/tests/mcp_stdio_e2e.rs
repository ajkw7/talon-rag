use serde_json::json;
use talon_core::Result;
use talon_mcp::McpClient;

#[tokio::test]
async fn mcp_stdio_end_to_end() -> Result<()> {
    let bin = env!("CARGO_BIN_EXE_talon");
    let client = McpClient::connect_stdio(bin, &["serve-mcp", "--transport", "stdio"])?;

    let init = client.initialize().await?;
    assert_eq!(init.server_info.name, "talon-rag");

    let tools = client.list_tools().await?;
    assert!(tools.iter().any(|t| t.name == "ingest_document"));
    assert!(tools.iter().any(|t| t.name == "hybrid_search"));

    let ingest = client
        .call_tool(
            "ingest_document",
            json!({
                "id": "s1",
                "title": "Stdio Transport",
                "content": "JSON-RPC 2.0 over newline-delimited stdin and stdout."
            }),
        )
        .await?;
    assert!(!ingest.is_error);

    let search = client
        .call_tool(
            "hybrid_search",
            json!({ "query": "newline-delimited stdin stdout", "top_k": 2 }),
        )
        .await?;
    assert!(!search.is_error);
    assert!(search.content[0].text.contains("Stdio Transport"));

    client.close().await?;
    Ok(())
}
