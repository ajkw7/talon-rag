use serde_json::Value;
use talon_core::Result;
use tokio::io::{AsyncBufRead, AsyncWrite, AsyncWriteExt, BufReader};

use crate::framing::{Frame, LineReader};
use crate::message::{Payload, Reply};
use crate::protocol::{ERR_INVALID_REQUEST, JsonRpcResponse, MAX_LINE_BYTES};
use crate::server::McpServer;

/// Run the MCP server over newline-delimited JSON-RPC on stdin/stdout.
/// Keep tracing logs directed to stderr so stdout remains pure protocol output.
pub async fn serve_stdio(server: McpServer) -> Result<()> {
    serve_lines(
        server,
        BufReader::new(tokio::io::stdin()),
        tokio::io::stdout(),
    )
    .await
}

async fn serve_lines<R, W>(server: McpServer, reader: R, mut writer: W) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut lines = LineReader::new(reader, MAX_LINE_BYTES);
    loop {
        let reply = match lines.next_frame().await? {
            Frame::Eof => return Ok(()),
            Frame::TooLong => Some(Reply::Single(JsonRpcResponse::err(
                Value::Null,
                ERR_INVALID_REQUEST,
                format!("message exceeds {MAX_LINE_BYTES} bytes"),
            ))),
            Frame::Line(line) if line.trim_ascii().is_empty() => None,
            Frame::Line(line) => match Payload::parse(&line) {
                Ok(payload) => server.handle_payload(payload).await,
                Err(error) => Some(Reply::Single(*error)),
            },
        };
        if let Some(reply) = reply {
            let mut encoded = serde_json::to_vec(&reply)?;
            encoded.push(b'\n');
            writer.write_all(&encoded).await?;
            writer.flush().await?;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use talon_core::{ChunkConfig, FusionWeights};
    use talon_embed::{Embedder, HashEmbedder};
    use talon_index::{HybridEngine, InMemoryVectorStore, TantivyIndex};

    use super::*;
    use crate::protocol::{ERR_INVALID_PARAMS, ERR_PARSE, MAX_BATCH_MESSAGES};

    struct PanickingEmbedder;

    impl Embedder for PanickingEmbedder {
        fn dim(&self) -> usize {
            8
        }

        fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            let none: Vec<Vec<f32>> = Vec::new();
            Ok(vec![none[texts.len()].clone()])
        }
    }

    async fn run(embedder: Arc<dyn Embedder>, input: &[u8]) -> Result<Vec<Value>> {
        let engine = HybridEngine::new(
            TantivyIndex::open_in_ram()?,
            Arc::new(InMemoryVectorStore::new(8)?),
            embedder,
            None,
            ChunkConfig::default(),
            FusionWeights::default(),
        )?;
        let mut output = Vec::new();
        serve_lines(McpServer::new(Arc::new(engine)), input, &mut output).await?;
        output
            .split(|b| *b == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| Ok(serde_json::from_slice(line)?))
            .collect()
    }

    async fn run_hashed(input: &[u8]) -> Result<Vec<Value>> {
        run(Arc::new(HashEmbedder::new(8)?), input).await
    }

    const PING: &[u8] = b"{\"jsonrpc\":\"2.0\",\"id\":\"p\",\"method\":\"ping\"}\n";

    #[tokio::test]
    async fn bad_lines_get_an_error_and_the_server_continues() -> Result<()> {
        let mut input = vec![b'x'; MAX_LINE_BYTES + 1];
        input.push(b'\n');
        input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"\xff\xfe\"}\n");
        input.extend_from_slice(b"{not json\n\n");
        input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":7}\n");
        input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"ping\"}\n");
        input.extend_from_slice(b"{\"jsonrpc\":\"1.0\",\"id\":8,\"method\":\"ping\"}\n");
        input.extend_from_slice(PING);

        let replies = run_hashed(&input).await?;
        let summary: Vec<_> = replies
            .iter()
            .map(|r| (r["id"].clone(), r["error"]["code"].as_i64()))
            .collect();
        let (invalid, parse) = (
            Some(i64::from(ERR_INVALID_REQUEST)),
            Some(i64::from(ERR_PARSE)),
        );
        assert_eq!(
            summary,
            vec![
                (Value::Null, invalid),
                (Value::Null, parse),
                (Value::Null, parse),
                (json!(7), invalid),
                (Value::Null, invalid),
                (json!(8), invalid),
                (json!("p"), None),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn batches_are_answered_and_capped() -> Result<()> {
        let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
        let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        let init = json!({ "jsonrpc": "2.0", "id": 2, "method": "initialize" });
        let lines = [
            json!([ping, note, 5, init]),
            json!([note, note]),
            json!([]),
            json!(vec![ping.clone(); MAX_BATCH_MESSAGES + 1]),
            json!(vec![ping.clone(); MAX_BATCH_MESSAGES]),
        ];
        let input = lines.map(|line| format!("{line}\n")).concat();

        let replies = run_hashed(input.as_bytes()).await?;
        assert_eq!(replies.len(), 4);
        assert_eq!(replies[0].as_array().map(Vec::len), Some(3));
        assert_eq!(
            replies[0][0],
            json!({ "jsonrpc": "2.0", "id": 1, "result": {} })
        );
        assert_eq!(replies[0][1]["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(replies[0][2]["id"], 2);
        assert_eq!(replies[0][2]["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(replies[1]["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(replies[2]["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(
            replies[3].as_array().map(Vec::len),
            Some(MAX_BATCH_MESSAGES)
        );
        Ok(())
    }

    fn search_line(arguments: &Value) -> String {
        let request = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "hybrid_search", "arguments": arguments }
        });
        format!("{request}\n")
    }

    #[tokio::test]
    async fn search_rejects_unknown_mode_and_wrong_types() -> Result<()> {
        for bad in [
            json!({ "query": "q", "mode": "fuzzy" }),
            json!({ "query": "q", "mode": 3 }),
            json!({ "query": "q", "top_k": "5" }),
            json!({ "query": "q", "top_k": -1 }),
            json!({ "query": "q", "top_k": 1.5 }),
            json!({ "query": "q", "rerank": "yes" }),
        ] {
            let replies = run_hashed(search_line(&bad).as_bytes()).await?;
            assert_eq!(replies[0]["error"]["code"], ERR_INVALID_PARAMS, "{bad}");
        }
        for mode in ["rrf", "linear_calibrated", "lexical_only", "dense_only"] {
            let good = json!({ "query": "q", "top_k": 2, "mode": mode, "rerank": false });
            let replies = run_hashed(search_line(&good).as_bytes()).await?;
            assert_eq!(replies[0]["result"]["isError"], false, "{mode}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn grounded_qa_rejects_an_invalid_top_k() -> Result<()> {
        for (top_k, valid) in [
            (json!("2"), true),
            (json!(2), true),
            (json!("many"), false),
            (json!(-1), false),
            (json!(true), false),
        ] {
            let request = json!({
                "jsonrpc": "2.0", "id": 1, "method": "prompts/get",
                "params": { "name": "grounded_qa", "arguments": { "question": "q", "top_k": top_k } }
            });
            let replies = run_hashed(format!("{request}\n").as_bytes()).await?;
            if valid {
                assert!(replies[0]["result"].is_object(), "{top_k}");
            } else {
                assert_eq!(replies[0]["error"]["code"], ERR_INVALID_PARAMS, "{top_k}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_panicking_request_does_not_stop_the_server() -> Result<()> {
        let mut input = search_line(&json!({ "query": "q", "mode": "dense_only" })).into_bytes();
        input.extend_from_slice(PING);
        let replies = run(Arc::new(PanickingEmbedder), &input).await?;
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0]["id"], 1);
        // The engine may also contain the panic itself and report a failed tool call.
        assert!(replies[0]["error"].is_object() || replies[0]["result"]["isError"] == true);
        assert_eq!(replies[1]["id"], "p");
        Ok(())
    }
}
