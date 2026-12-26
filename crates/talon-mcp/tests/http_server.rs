//! Tests the HTTP server with raw requests.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use axum::Router;
use reqwest::{RequestBuilder, Response, StatusCode};
use serde_json::{Value, json};
use talon_core::{ChunkConfig, FusionWeights, Result, TalonError};
use talon_embed::HashEmbedder;
use talon_index::{HybridEngine, InMemoryVectorStore, TantivyIndex};
use talon_mcp::{McpServer, build_router, build_router_for};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const SESSION: &str = "mcp-session-id";
const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#;

fn server() -> Result<McpServer> {
    Ok(McpServer::new(Arc::new(HybridEngine::new(
        TantivyIndex::open_in_ram()?,
        Arc::new(InMemoryVectorStore::new(8)?),
        Arc::new(HashEmbedder::new(8)?),
        None,
        ChunkConfig::default(),
        FusionWeights::default(),
    )?)))
}

async fn start(router: Router) -> Result<String> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    tokio::spawn(async move { axum::serve(listener, router).await });
    Ok(base)
}

async fn send(request: RequestBuilder) -> Result<Response> {
    request
        .send()
        .await
        .map_err(|e| TalonError::Protocol(e.to_string()))
}

fn post(base: &str, body: impl Into<String>) -> RequestBuilder {
    reqwest::Client::new()
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .body(body.into())
}

async fn json_body(response: Response) -> Result<Value> {
    response
        .json()
        .await
        .map_err(|e| TalonError::Protocol(e.to_string()))
}

async fn new_session(base: &str) -> Result<String> {
    let response = send(post(base, INIT)).await?;
    assert_eq!(response.status(), StatusCode::OK);
    response
        .headers()
        .get(SESSION)
        .and_then(|v| v.to_str().ok())
        .map(String::from)
        .ok_or_else(|| TalonError::Protocol("no session issued".into()))
}

#[tokio::test]
async fn foreign_origins_and_hosts_are_forbidden() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    for origin in ["http://localhost:5173", "http://127.0.0.1", "http://[::1]"] {
        let status = send(post(&base, INIT).header("origin", origin)).await?;
        assert_eq!(status.status(), StatusCode::OK, "{origin}");
    }
    for origin in [
        "http://evil.example",
        "null",
        "http://localhost.evil.example",
    ] {
        let status = send(post(&base, INIT).header("origin", origin)).await?;
        assert_eq!(status.status(), StatusCode::FORBIDDEN, "{origin}");
    }
    for (host, expected) in [
        ("localhost:1", StatusCode::OK),
        ("[::1]:8787", StatusCode::OK),
        ("evil.example:8787", StatusCode::FORBIDDEN),
        ("192.168.1.2", StatusCode::FORBIDDEN),
    ] {
        let response = send(post(&base, INIT).header("host", host)).await?;
        assert_eq!(response.status(), expected, "{host}");
    }
    Ok(())
}

#[tokio::test]
async fn non_loopback_binds_accept_any_host_but_not_any_origin() -> Result<()> {
    let bound = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
    let base = start(build_router_for(server()?, bound)).await?;
    let request = || post(&base, INIT).header("host", "rag.internal:8787");
    assert_eq!(send(request()).await?.status(), StatusCode::OK);
    let foreign = send(request().header("origin", "http://rag.internal:8787")).await?;
    assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
    Ok(())
}

#[tokio::test]
async fn sessions_are_required_checked_and_ended() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    let ping = |session: &str| send(post(&base, PING).header(SESSION, session));

    assert_eq!(
        send(post(&base, PING)).await?.status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(ping("made-up").await?.status(), StatusCode::NOT_FOUND);

    let session = new_session(&base).await?;
    assert_eq!(ping(&session).await?.status(), StatusCode::OK);
    let note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let accepted = send(post(&base, note).header(SESSION, &session)).await?;
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    assert_eq!(accepted.content_length(), Some(0));

    let http = reqwest::Client::new();
    let delete = || http.delete(format!("{base}/mcp"));
    assert_eq!(send(delete()).await?.status(), StatusCode::BAD_REQUEST);
    let ended = send(delete().header(SESSION, &session)).await?;
    assert_eq!(ended.status(), StatusCode::NO_CONTENT);
    assert_eq!(ping(&session).await?.status(), StatusCode::NOT_FOUND);
    let again = send(delete().header(SESSION, &session)).await?;
    assert_eq!(again.status(), StatusCode::NOT_FOUND);

    let health = send(http.get(format!("{base}/healthz"))).await?;
    assert_eq!(health.status(), StatusCode::OK);
    let stream = send(http.get(format!("{base}/mcp"))).await?;
    assert_eq!(stream.status(), StatusCode::METHOD_NOT_ALLOWED);
    Ok(())
}

#[tokio::test]
async fn failed_initialize_issues_no_session() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    for body in [
        r#"{"jsonrpc":"1.0","id":1,"method":"initialize"}"#,
        r#"{"jsonrpc":"2.0","id":null,"method":"initialize"}"#,
        r#"{"jsonrpc":"2.0","method":"initialize"}"#,
    ] {
        let response = send(post(&base, body)).await?;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        assert!(!response.headers().contains_key(SESSION), "{body}");
    }
    Ok(())
}

#[tokio::test]
async fn malformed_bodies_get_json_rpc_errors() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    for (body, code) in [
        ("{nope", -32700),
        (r#"{"jsonrpc":"2.0","id":1}"#, -32600),
        ("7", -32600),
        ("[]", -32600),
    ] {
        let response = send(post(&base, body)).await?;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(json_body(response).await?["error"]["code"], code, "{body}");
    }
    // Browsers may post text/plain across origins without asking first.
    let plain = reqwest::Client::new().post(format!("{base}/mcp"));
    let plain = send(plain.header("content-type", "text/plain").body(PING)).await?;
    assert_eq!(plain.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    Ok(())
}

#[tokio::test]
async fn oversized_body_is_refused_with_a_json_rpc_error() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    // Stop one byte over the 2 MiB limit, so that the server has read everything it was sent.
    let mut connection = TcpStream::connect(base.replace("http://", "")).await?;
    let head = "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
        Content-Length: 99999999\r\n\r\n";
    connection.write_all(head.as_bytes()).await?;
    connection
        .write_all(&vec![b' '; 2 * 1024 * 1024 + 1])
        .await?;
    let mut response = Vec::new();
    while !response.ends_with(b"}}") && connection.read_buf(&mut response).await? > 0 {}
    let response = String::from_utf8_lossy(&response);
    assert!(response.starts_with("HTTP/1.1 413"), "{response}");
    assert!(response.contains("-32600"), "{response}");
    Ok(())
}

#[tokio::test]
async fn batches_are_supported_and_capped() -> Result<()> {
    let base = start(build_router(server()?)).await?;
    let session = new_session(&base).await?;
    let send_batch = |batch: Value| send(post(&base, batch.to_string()).header(SESSION, &session));
    let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
    let tools = json!({ "jsonrpc": "2.0", "id": "t", "method": "tools/list" });
    let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
    let answer = json!({ "jsonrpc": "2.0", "id": 5, "result": {} });

    let replies = json_body(send_batch(json!([ping, note, tools])).await?).await?;
    assert_eq!(replies.as_array().map(Vec::len), Some(2));
    assert_eq!(replies[0]["id"], 1);
    assert!(replies[1]["result"]["tools"].is_array());

    for silent in [json!([note, note]), json!([answer])] {
        assert_eq!(send_batch(silent).await?.status(), StatusCode::ACCEPTED);
    }
    let too_many = send_batch(json!(vec![ping; 65])).await?;
    assert_eq!(too_many.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(too_many).await?["error"]["code"], -32600);
    Ok(())
}
