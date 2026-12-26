use talon_core::{Result, TalonError};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::protocol::{ERR_PARSE, JsonRpcRequest, JsonRpcResponse, MAX_LINE_BYTES};
use crate::server::McpServer;

/// Run the MCP server over newline-delimited JSON-RPC on stdin/stdout.
/// Keep tracing logs directed to stderr so stdout remains pure protocol output.
pub async fn serve_stdio(server: McpServer) -> Result<()> {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin);
    let mut writer = stdout;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes = reader.read_line(&mut line).await?;
        if bytes == 0 {
            break;
        }
        if bytes > MAX_LINE_BYTES {
            return Err(TalonError::Protocol(format!(
                "stdio line exceeded {MAX_LINE_BYTES} bytes"
            )));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<JsonRpcRequest>(trimmed) {
            Ok(req) => server.handle_request(req).await,
            Err(e) => Some(JsonRpcResponse::err(
                serde_json::Value::Null,
                ERR_PARSE,
                format!("invalid JSON-RPC request: {e}"),
            )),
        };

        if let Some(resp) = response {
            let encoded = serde_json::to_string(&resp)?;
            writer.write_all(encoded.as_bytes()).await?;
            writer.write_all(b"\n").await?;
            writer.flush().await?;
        }
    }

    Ok(())
}
