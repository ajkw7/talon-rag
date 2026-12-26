use std::sync::{Mutex, MutexGuard, PoisonError};

use reqwest::header::{ACCEPT, CONTENT_TYPE};
use reqwest::{Response, StatusCode};
use serde::Serialize;
use serde_json::Value;
use talon_core::{Result, TalonError};

use crate::message::{FromServer, answer_server_request, from_server};
use crate::protocol::{JsonRpcRequest, JsonRpcResponse, MAX_HTTP_RESPONSE_BYTES, SESSION_HEADER};
use crate::sse::SseDecoder;

const ACCEPTED_TYPES: &str = "application/json, text/event-stream";

pub(crate) enum Outcome {
    Reply(JsonRpcResponse),
    /// The server no longer knows the session this request was sent with.
    SessionExpired(String),
}

pub(crate) struct HttpTransport {
    client: reqwest::Client,
    url: String,
    session: Mutex<Option<String>>,
    /// Held while an expired session is being replaced.
    pub(crate) renewal: tokio::sync::Mutex<()>,
}

impl HttpTransport {
    pub(crate) fn new(url: String) -> Result<Self> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| TalonError::Protocol(format!("http client build error: {e}")))?;
        Ok(Self {
            client,
            url,
            session: Mutex::new(None),
            renewal: tokio::sync::Mutex::new(()),
        })
    }

    fn session_slot(&self) -> MutexGuard<'_, Option<String>> {
        self.session.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn session(&self) -> Option<String> {
        self.session_slot().clone()
    }

    pub(crate) async fn request(&self, id: u64, req: &JsonRpcRequest) -> Result<Outcome> {
        let is_init = req.method == "initialize";
        let sent_session = if is_init { None } else { self.session() };
        let resp = self.post(req, sent_session.as_deref()).await?;
        if resp.status() == StatusCode::NOT_FOUND
            && let Some(expired) = sent_session
        {
            return Ok(Outcome::SessionExpired(expired));
        }
        let resp = require_success(resp).await?;
        let session = if is_init {
            resp.headers()
                .get(SESSION_HEADER)
                .and_then(|v| v.to_str().ok())
                .map(String::from)
        } else {
            sent_session
        };
        let reply = self.read_reply(resp, id, session.as_deref()).await?;
        if is_init && reply.error.is_none() {
            *self.session_slot() = session;
        }
        Ok(Outcome::Reply(reply))
    }

    pub(crate) async fn notify(&self, notification: &JsonRpcRequest) -> Result<()> {
        let session = self.session();
        let resp = self.post(notification, session.as_deref()).await?;
        require_success(resp).await.map(drop)
    }

    pub(crate) async fn close(&self) {
        let session = self.session_slot().take();
        if let Some(sid) = session {
            let _ = self
                .client
                .delete(&self.url)
                .header(SESSION_HEADER, sid)
                .send()
                .await;
        }
    }

    async fn post(&self, body: &impl Serialize, session: Option<&str>) -> Result<Response> {
        let mut builder = self
            .client
            .post(&self.url)
            .header(ACCEPT, ACCEPTED_TYPES)
            .json(body);
        if let Some(sid) = session {
            builder = builder.header(SESSION_HEADER, sid);
        }
        builder
            .send()
            .await
            .map_err(|e| TalonError::Protocol(format!("http MCP request failed: {e}")))
    }

    async fn read_reply(
        &self,
        mut resp: Response,
        id: u64,
        session: Option<&str>,
    ) -> Result<JsonRpcResponse> {
        if matches!(resp.status(), StatusCode::ACCEPTED | StatusCode::NO_CONTENT) {
            return Err(TalonError::Protocol(
                "http MCP server accepted the request without answering it".into(),
            ));
        }
        let is_sse = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("text/event-stream"));
        if !is_sse {
            let body = read_body(&mut resp).await?;
            return self
                .find_reply(from_server(&body)?, id, session)
                .await
                .unwrap_or_else(|| {
                    Err(TalonError::Protocol(
                        "http MCP response ID does not match the request".into(),
                    ))
                });
        }

        let mut decoder = SseDecoder::default();
        let mut received = 0;
        while let Some(chunk) = next_chunk(&mut resp, &mut received).await? {
            for event in decoder.feed(&chunk) {
                let messages = match from_server(&event) {
                    Ok(messages) => messages,
                    Err(e) => {
                        tracing::warn!("ignoring SSE event that is not JSON: {e}");
                        continue;
                    }
                };
                if let Some(reply) = self.find_reply(messages, id, session).await {
                    return reply;
                }
            }
        }
        Err(TalonError::Protocol(
            "http MCP event stream ended without a response".into(),
        ))
    }

    /// Return the reply to `id`, answering any server requests that come before it.
    async fn find_reply(
        &self,
        messages: Vec<FromServer>,
        id: u64,
        session: Option<&str>,
    ) -> Option<Result<JsonRpcResponse>> {
        for message in messages {
            match message {
                FromServer::Reply {
                    id: reply_id,
                    response,
                } => {
                    // The exchange ties an error without an ID to this request.
                    let unattributed_error =
                        reply_id.is_null() && response.as_ref().is_ok_and(|r| r.error.is_some());
                    if reply_id.as_u64() == Some(id) || unattributed_error {
                        return Some(response.map_err(|e| {
                            TalonError::Protocol(format!("malformed http MCP response: {e}"))
                        }));
                    }
                    tracing::debug!("ignoring http MCP reply with unexpected ID {reply_id}");
                }
                FromServer::Request { id, method } => {
                    if let Err(e) = self
                        .post(&answer_server_request(id, &method), session)
                        .await
                    {
                        tracing::warn!("could not answer server request {method}: {e}");
                    }
                }
                FromServer::Ignored => {}
            }
        }
        None
    }
}

async fn next_chunk(resp: &mut Response, received: &mut usize) -> Result<Option<Vec<u8>>> {
    let chunk = resp
        .chunk()
        .await
        .map_err(|e| TalonError::Protocol(format!("http MCP body read error: {e}")))?;
    *received += chunk.as_ref().map_or(0, |c| c.len());
    if *received > MAX_HTTP_RESPONSE_BYTES {
        return Err(TalonError::Protocol("http MCP response too large".into()));
    }
    Ok(chunk.map(|c| c.to_vec()))
}

async fn read_body(resp: &mut Response) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut received = 0;
    while let Some(chunk) = next_chunk(resp, &mut received).await? {
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

async fn require_success(mut resp: Response) -> Result<Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let detail = read_body(&mut resp)
        .await
        .ok()
        .and_then(|body| serde_json::from_slice::<Value>(&body).ok())
        .and_then(|body| {
            body.pointer("/error/message")
                .and_then(Value::as_str)
                .map(|message| format!(": {message}"))
        })
        .unwrap_or_default();
    Err(TalonError::Protocol(format!(
        "http MCP returned status {status}{detail}"
    )))
}
