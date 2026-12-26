use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{Request, State};
use axum::http::uri::Authority;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use talon_core::{Result, TalonError};
use uuid::Uuid;

use crate::message::{Payload, Reply};
use crate::protocol::{ERR_INVALID_REQUEST, JsonRpcResponse, SESSION_HEADER};
use crate::server::McpServer;

const MAX_SESSIONS: usize = 1024;
const SESSION_IDLE_LIMIT: Duration = Duration::from_secs(60 * 60);

/// Issued session IDs with the time each was last used.
struct Sessions {
    last_used: Mutex<HashMap<String, Instant>>,
    max: usize,
    idle_limit: Duration,
}

impl Sessions {
    fn new(max: usize, idle_limit: Duration) -> Self {
        Self {
            last_used: Mutex::new(HashMap::new()),
            max,
            idle_limit,
        }
    }

    /// Lock the map after dropping sessions that have been idle for too long.
    fn live(&self) -> MutexGuard<'_, HashMap<String, Instant>> {
        let mut sessions = self
            .last_used
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        sessions.retain(|_, used| used.elapsed() < self.idle_limit);
        sessions
    }

    /// Issue a session, evicting the least recently used one when full.
    fn create(&self) -> String {
        let id = Uuid::new_v4().to_string();
        let mut sessions = self.live();
        while sessions.len() >= self.max {
            let oldest = sessions
                .iter()
                .min_by_key(|(_, used)| **used)
                .map(|(id, _)| id.clone());
            let Some(oldest) = oldest else { break };
            sessions.remove(&oldest);
        }
        sessions.insert(id.clone(), Instant::now());
        id
    }

    fn touch(&self, id: &str) -> bool {
        match self.live().get_mut(id) {
            Some(used) => {
                *used = Instant::now();
                true
            }
            None => false,
        }
    }

    fn end(&self, id: &str) -> bool {
        self.live().remove(id).is_some()
    }
}

#[derive(Clone)]
struct HttpState {
    server: McpServer,
    sessions: Arc<Sessions>,
}

/// Build the router for a listener bound to a loopback address (any port).
///
/// Requests to `/mcp` must name a loopback host, which stops DNS rebinding.
/// Use [`build_router_for`] to serve on any other address.
pub fn build_router(server: McpServer) -> Router {
    build_router_for(server, IpAddr::V4(Ipv4Addr::LOCALHOST))
}

/// Build the router for a listener bound to `bound`.
///
/// `Host` is checked only when `bound` is a loopback address, because the names
/// of other hosts are not known here. `Origin` is always checked: browsers may
/// only connect from pages served by a loopback host.
pub fn build_router_for(server: McpServer, bound: IpAddr) -> Router {
    let state = HttpState {
        server,
        sessions: Arc::new(Sessions::new(MAX_SESSIONS, SESSION_IDLE_LIMIT)),
    };
    let check_host = bound.to_canonical().is_loopback();
    let mcp = post(post_mcp)
        .delete(delete_mcp)
        .layer(middleware::from_fn_with_state(check_host, guard_request));
    Router::new()
        .route("/healthz", get(healthz))
        .route("/mcp", mcp)
        .with_state(state)
}

/// Whether `authority` (`host[:port]`) names this machine's loopback interface.
fn is_loopback_authority(authority: &str) -> bool {
    if authority.contains('@') {
        return false;
    }
    let Ok(authority) = authority.parse::<Authority>() else {
        return false;
    };
    let host = authority.host();
    let ip = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    host.eq_ignore_ascii_case("localhost")
        || ip
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.to_canonical().is_loopback())
}

fn is_loopback_origin(origin: &str) -> bool {
    origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
        .is_some_and(is_loopback_authority)
}

/// Return what is wrong with the request's `Origin` or `Host`, if anything.
fn foreign_caller(req: &Request, check_host: bool) -> Option<&'static str> {
    let all_pass = |name: header::HeaderName, check: fn(&str) -> bool| {
        req.headers()
            .get_all(name)
            .iter()
            .all(|value| value.to_str().is_ok_and(check))
    };
    if !all_pass(header::ORIGIN, is_loopback_origin) {
        return Some("origin not allowed");
    }
    if check_host {
        // HTTP/2 names the host in the URI instead of a header.
        let authority = req.uri().authority().map(Authority::as_str);
        let has_host = authority.is_some() || req.headers().contains_key(header::HOST);
        if !has_host
            || !authority.is_none_or(is_loopback_authority)
            || !all_pass(header::HOST, is_loopback_authority)
        {
            return Some("host not allowed");
        }
    }
    None
}

async fn guard_request(State(check_host): State<bool>, req: Request, next: Next) -> Response {
    if let Some(problem) = foreign_caller(&req, check_host) {
        return reject(StatusCode::FORBIDDEN, problem);
    }
    next.run(req).await
}

fn reject(status: StatusCode, message: impl Into<String>) -> Response {
    let error = JsonRpcResponse::err(Value::Null, ERR_INVALID_REQUEST, message);
    (status, Json(error)).into_response()
}

async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

/// Look up the session named by the request, or return the error to respond with.
fn require_session(
    headers: &HeaderMap,
    lookup: impl FnOnce(&str) -> bool,
) -> std::result::Result<(), Response> {
    let Some(id) = headers.get(SESSION_HEADER) else {
        return Err(reject(
            StatusCode::BAD_REQUEST,
            "missing Mcp-Session-Id header",
        ));
    };
    if id.to_str().is_ok_and(lookup) {
        Ok(())
    } else {
        Err(reject(
            StatusCode::NOT_FOUND,
            "unknown or expired MCP session",
        ))
    }
}

fn is_json(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"))
}

async fn post_mcp(
    State(state): State<HttpState>,
    headers: HeaderMap,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    if !is_json(&headers) {
        return reject(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    let body = match body {
        Ok(body) => body,
        Err(e) => return reject(e.status(), e.body_text()),
    };
    let payload = match Payload::parse(&body) {
        Ok(payload) => payload,
        Err(error) => return (StatusCode::BAD_REQUEST, Json(error)).into_response(),
    };

    let is_init = payload.is_initialize();
    if !is_init && let Err(response) = require_session(&headers, |id| state.sessions.touch(id)) {
        return response;
    }

    let Some(reply) = state.server.handle_payload(payload).await else {
        return StatusCode::ACCEPTED.into_response();
    };
    let initialized = is_init && matches!(&reply, Reply::Single(r) if r.error.is_none());
    let mut response = (StatusCode::OK, Json(reply)).into_response();
    if initialized && let Ok(id) = HeaderValue::from_str(&state.sessions.create()) {
        response.headers_mut().insert(SESSION_HEADER, id);
    }
    response
}

async fn delete_mcp(State(state): State<HttpState>, headers: HeaderMap) -> Response {
    match require_session(&headers, |id| state.sessions.end(id)) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(response) => response,
    }
}

/// Bind and serve the MCP Streamable HTTP endpoint (`POST /mcp`, `DELETE /mcp`, `GET /healthz`).
pub async fn serve_http(server: McpServer, addr: SocketAddr) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let app = build_router_for(server, listener.local_addr()?.ip());
    axum::serve(listener, app)
        .await
        .map_err(|e| TalonError::Protocol(format!("http server failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_are_bounded_and_evict_the_least_recently_used() {
        let sessions = Sessions::new(2, Duration::from_secs(60));
        let first = sessions.create();
        std::thread::sleep(Duration::from_millis(20));
        let second = sessions.create();
        std::thread::sleep(Duration::from_millis(20));
        assert!(sessions.touch(&first));
        let third = sessions.create();
        assert_eq!(sessions.live().len(), 2);
        assert!(!sessions.touch(&second));
        assert!(sessions.touch(&first) && sessions.touch(&third));
        assert!(sessions.end(&first));
        assert!(!sessions.end(&first));
    }

    #[test]
    fn idle_sessions_expire() {
        let sessions = Sessions::new(8, Duration::from_millis(20));
        let id = sessions.create();
        std::thread::sleep(Duration::from_millis(40));
        assert!(!sessions.touch(&id));
        assert!(sessions.live().is_empty());
    }

    #[test]
    fn only_loopback_origins_and_hosts_match() {
        for good in [
            "http://localhost",
            "http://LOCALHOST:3000",
            "https://127.0.0.1:8443",
            "http://[::1]:80",
        ] {
            assert!(is_loopback_origin(good), "{good}");
        }
        for bad in [
            "null",
            "",
            "http://evil.example",
            "http://localhost.evil.example",
            "http://localhost@evil.example",
            "http://evil.example@localhost",
            "http://127.0.0.1.evil.example",
            "http://192.168.1.2",
            "ftp://localhost",
            "localhost",
        ] {
            assert!(!is_loopback_origin(bad), "{bad}");
        }
    }
}
