//! Tests the HTTP client against a fake server that replies with SSE.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use talon_core::Result;
use talon_mcp::McpClient;

#[derive(Default)]
struct Fake {
    version: &'static str,
    /// Counts expired sessions; only `s<epoch>` is valid.
    epoch: AtomicU64,
    log: Mutex<Vec<String>>,
}

impl Fake {
    fn record(&self, entry: impl Into<String>) {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(entry.into());
    }

    fn log(&self) -> Vec<String> {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn sse(body: String) -> Response {
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

async fn handle(
    State(fake): State<Arc<Fake>>,
    headers: HeaderMap,
    Json(message): Json<Value>,
) -> Response {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
    };
    let accept = header("accept");
    if !accept.contains("application/json") || !accept.contains("text/event-stream") {
        return StatusCode::NOT_ACCEPTABLE.into_response();
    }
    let id = &message["id"];
    let reply = |result: Value| json!({ "jsonrpc": "2.0", "id": id, "result": result });
    let Some(method) = message["method"].as_str() else {
        fake.record(format!("reply {id} {}", message["result"]));
        return StatusCode::ACCEPTED.into_response();
    };
    let session = format!("s{}", fake.epoch.load(Ordering::SeqCst));
    if method == "initialize" {
        if !header("mcp-session-id").is_empty() {
            return StatusCode::BAD_REQUEST.into_response();
        }
        let result = reply(json!({
            "protocolVersion": fake.version,
            "capabilities": {},
            "serverInfo": { "name": "fake", "version": "0" }
        }));
        let event = format!("event: message\ndata: {result}\n\n");
        return ([("mcp-session-id", session)], sse(event)).into_response();
    }
    if header("mcp-session-id") != session {
        return StatusCode::NOT_FOUND.into_response();
    }
    fake.record(method);
    if id.is_null() {
        return StatusCode::ACCEPTED.into_response();
    }
    if !fake.log().iter().any(|m| m == "notifications/initialized") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    match method {
        "events" => sse(format!(
            ": hello\n\n\
             data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}}\n\n\
             data: {{\"jsonrpc\":\"2.0\",\"id\":\"s-ping\",\"method\":\"ping\"}}\n\n\
             data: {{\"jsonrpc\":\"2.0\",\"id\":999,\"result\":\"someone else's\"}}\n\n\
             id: 4\r\ndata: [{}]\r\n\r\n",
            reply(json!("mine"))
        )),
        "endless" => sse(": padding\n".repeat(2 * 1024 * 1024)),
        "expire" => {
            fake.epoch.fetch_add(1, Ordering::SeqCst);
            Json(reply(json!("expired"))).into_response()
        }
        "unanswered" => sse(": bye\n\n".into()),
        "wrong-id" => Json(json!({ "jsonrpc": "2.0", "id": 999, "result": 1 })).into_response(),
        "accepted" => StatusCode::ACCEPTED.into_response(),
        "slow" => {
            tokio::time::sleep(Duration::from_secs(30)).await;
            StatusCode::OK.into_response()
        }
        _ => Json(reply(json!("plain"))).into_response(),
    }
}

async fn end(State(fake): State<Arc<Fake>>) -> StatusCode {
    fake.record("DELETE");
    StatusCode::NO_CONTENT
}

async fn start(version: &'static str) -> Result<(Arc<Fake>, McpClient)> {
    let fake = Arc::new(Fake {
        version,
        ..Fake::default()
    });
    let router = Router::new()
        .route("/mcp", post(handle).delete(end))
        .with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/mcp", listener.local_addr()?);
    tokio::spawn(async move { axum::serve(listener, router).await });
    Ok((fake, McpClient::connect_http(url)?))
}

#[tokio::test]
async fn speaks_sse_with_accept_header_and_initialized_notification() -> Result<()> {
    let (fake, client) = start("2025-03-26").await?;
    assert_eq!(client.initialize().await?.server_info.name, "fake");
    assert_eq!(client.request("events", None).await?, "mine");
    assert_eq!(client.request("json", None).await?, "plain");
    client.close().await?;
    assert_eq!(
        fake.log(),
        [
            "notifications/initialized",
            "events",
            "reply \"s-ping\" {}",
            "json",
            "DELETE"
        ]
    );
    Ok(())
}

#[tokio::test]
async fn bad_http_replies_are_errors() -> Result<()> {
    let (_fake, client) = start("2025-03-26").await?;
    client.initialize().await?;
    for (method, expected) in [
        ("endless", "too large"),
        ("unanswered", "ended without a response"),
        ("wrong-id", "ID does not match"),
        ("accepted", "without answering"),
    ] {
        let error = client
            .request(method, None)
            .await
            .map_err(|e| e.to_string());
        assert!(
            error.as_ref().is_err_and(|e| e.contains(expected)),
            "{method}: {error:?}"
        );
    }
    let client = client.with_timeout(Duration::from_millis(200));
    let error = client
        .request("slow", None)
        .await
        .map_err(|e| e.to_string());
    assert!(error.is_err_and(|e| e.contains("timed out")));
    Ok(())
}

#[tokio::test]
async fn unsupported_protocol_version_ends_the_session() -> Result<()> {
    let (fake, client) = start("1999-01-01").await?;
    let error = client.initialize().await.map_err(|e| e.to_string());
    assert!(error.is_err_and(|e| e.contains("1999-01-01")));
    assert_eq!(fake.log(), ["DELETE"]);
    Ok(())
}

#[tokio::test]
async fn expired_session_is_replaced_once_and_the_request_retried() -> Result<()> {
    let (fake, client) = start("2025-03-26").await?;
    client.initialize().await?;
    client.request("expire", None).await?;
    let (first, second) = tokio::join!(client.request("a", None), client.request("a", None));
    assert_eq!((first?, second?), (json!("plain"), json!("plain")));
    assert_eq!(
        fake.log(),
        [
            "notifications/initialized",
            "expire",
            "notifications/initialized",
            "a",
            "a"
        ]
    );
    Ok(())
}
