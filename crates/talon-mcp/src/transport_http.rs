use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock};

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use talon_core::{Result, TalonError};
use uuid::Uuid;

use crate::protocol::JsonRpcRequest;
use crate::server::McpServer;

const SESSION_HEADER: &str = "mcp-session-id";

#[derive(Clone)]
struct HttpState {
    server: McpServer,
    sessions: Arc<RwLock<HashSet<String>>>,
}

pub fn build_router(server: McpServer) -> Router {
    let state = HttpState {
        server,
        sessions: Arc::new(RwLock::new(HashSet::new())),
    };
    Router::new()
        .route("/healthz", get(healthz))
        .route("/mcp", post(post_mcp).delete(delete_mcp))
        .with_state(state)
}

async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn post_mcp(
    State(state): State<HttpState>,
    headers: HeaderMap,
    Json(req): Json<JsonRpcRequest>,
) -> Response {
    let is_init = req.method == "initialize";
    let session_id = headers
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    let assigned_session = if is_init {
        let sid = Uuid::new_v4().to_string();
        if let Ok(mut guard) = state.sessions.write() {
            guard.insert(sid.clone());
        }
        Some(sid)
    } else {
        session_id
    };

    let Some(resp) = state.server.handle_request(req).await else {
        return StatusCode::ACCEPTED.into_response();
    };

    let mut response = (StatusCode::OK, Json(resp)).into_response();
    if let Some(sid) = assigned_session
        && let Ok(val) = HeaderValue::from_str(&sid)
    {
        response.headers_mut().insert(SESSION_HEADER, val);
    }
    response
}

async fn delete_mcp(State(state): State<HttpState>, headers: HeaderMap) -> StatusCode {
    if let Some(sid) = headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok())
        && let Ok(mut guard) = state.sessions.write()
    {
        guard.remove(sid);
    }
    StatusCode::NO_CONTENT
}

/// Bind and serve the MCP Streamable HTTP endpoint (`POST /mcp`, `DELETE /mcp`, `GET /healthz`).
pub async fn serve_http(server: McpServer, addr: SocketAddr) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let app = build_router(server);
    axum::serve(listener, app)
        .await
        .map_err(|e| TalonError::Protocol(format!("http server failed: {e}")))
}
