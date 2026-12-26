use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::{Value, json};
use talon_core::{Result, TalonError};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::framing::{Frame, LineReader};
use crate::message::{FromServer, answer_server_request, from_server};
use crate::protocol::{JsonRpcRequest, JsonRpcResponse, MAX_LINE_BYTES};

const OUTGOING_QUEUE: usize = 16;
const EXIT_GRACE: Duration = Duration::from_secs(2);

type ReplySender = oneshot::Sender<Result<JsonRpcResponse>>;

/// Requests waiting for a reply, keyed by request ID.
#[derive(Default)]
struct Pending {
    waiting: HashMap<u64, ReplySender>,
    closed: bool,
}

type SharedPending = Arc<Mutex<Pending>>;

fn lock(pending: &SharedPending) -> MutexGuard<'_, Pending> {
    pending.lock().unwrap_or_else(PoisonError::into_inner)
}

fn fail_all(pending: &SharedPending, reason: &str) {
    for (_, sender) in lock(pending).waiting.drain() {
        let _ = sender.send(Err(TalonError::Protocol(reason.into())));
    }
}

/// Forgets a request when its future completes or is dropped, so that a late
/// reply is recognised as stale.
struct Registration {
    pending: SharedPending,
    id: u64,
}

impl Drop for Registration {
    fn drop(&mut self) {
        lock(&self.pending).waiting.remove(&self.id);
    }
}

/// The pipes are owned by background tasks. A caller that times out therefore
/// never leaves a half-read or half-written line behind.
pub(crate) struct StdioTransport {
    outgoing: mpsc::Sender<Vec<u8>>,
    pending: SharedPending,
    child: tokio::sync::Mutex<Option<Child>>,
    reader: JoinHandle<()>,
    writer: JoinHandle<()>,
}

impl StdioTransport {
    pub(crate) fn spawn(program: &str, args: &[&str]) -> Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| TalonError::Protocol("failed to capture child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TalonError::Protocol("failed to capture child stdout".into()))?;
        Ok(Self::from_io(stdout, stdin, Some(child)))
    }

    pub(crate) fn from_io<R, W>(stdout: R, stdin: W, child: Option<Child>) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let (outgoing, queue) = mpsc::channel(OUTGOING_QUEUE);
        let pending = SharedPending::default();
        Self {
            reader: tokio::spawn(read_loop(stdout, outgoing.clone(), pending.clone())),
            writer: tokio::spawn(write_loop(stdin, queue, pending.clone())),
            outgoing,
            pending,
            child: tokio::sync::Mutex::new(child),
        }
    }

    pub(crate) async fn request(&self, id: u64, req: &JsonRpcRequest) -> Result<JsonRpcResponse> {
        let (sender, reply) = oneshot::channel();
        {
            let mut pending = lock(&self.pending);
            if pending.closed {
                return Err(stream_closed());
            }
            pending.waiting.insert(id, sender);
        }
        let _registration = Registration {
            pending: self.pending.clone(),
            id,
        };
        self.send(req).await?;
        reply.await.map_err(|_| stream_closed())?
    }

    pub(crate) async fn send(&self, req: &JsonRpcRequest) -> Result<()> {
        self.outgoing
            .send(encode_line(req)?)
            .await
            .map_err(|_| stream_closed())
    }

    /// Tell the server, without waiting, that nobody wants this reply any more.
    pub(crate) fn cancel(&self, id: u64) {
        let notice = JsonRpcRequest::notification(
            "notifications/cancelled",
            Some(json!({ "requestId": id, "reason": "request timed out" })),
        );
        if let Ok(line) = encode_line(&notice) {
            let _ = self.outgoing.try_send(line);
        }
    }

    /// Close the server's stdin, give it a moment to exit, then kill it.
    pub(crate) async fn close(&self) {
        self.writer.abort();
        if let Some(mut child) = self.child.lock().await.take()
            && tokio::time::timeout(EXIT_GRACE, child.wait())
                .await
                .is_err()
        {
            let _ = child.kill().await;
        }
        self.reader.abort();
        lock(&self.pending).closed = true;
        fail_all(&self.pending, "stdio MCP client closed");
    }
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        self.reader.abort();
        self.writer.abort();
    }
}

fn stream_closed() -> TalonError {
    TalonError::Protocol("stdio MCP server closed stream".into())
}

fn encode_line(message: &impl serde::Serialize) -> Result<Vec<u8>> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    Ok(line)
}

async fn write_loop<W: AsyncWrite + Unpin>(
    mut stdin: W,
    mut queue: mpsc::Receiver<Vec<u8>>,
    pending: SharedPending,
) {
    while let Some(line) = queue.recv().await {
        let written = async {
            stdin.write_all(&line).await?;
            stdin.flush().await
        };
        if let Err(e) = written.await {
            fail_all(&pending, &format!("stdio MCP write failed: {e}"));
            return;
        }
    }
}

async fn read_loop<R: AsyncRead + Unpin>(
    stdout: R,
    outgoing: mpsc::Sender<Vec<u8>>,
    pending: SharedPending,
) {
    let mut lines = LineReader::new(BufReader::new(stdout), MAX_LINE_BYTES);
    let reason = loop {
        match lines.next_frame().await {
            Ok(Frame::Line(line)) => dispatch_line(&line, &outgoing, &pending),
            // Its ID is unknown, so any waiting request may be the one it answers.
            Ok(Frame::TooLong) => fail_all(&pending, "stdio MCP response too large"),
            Ok(Frame::Eof) => break "stdio MCP server closed stream".to_string(),
            Err(e) => break format!("stdio MCP read failed: {e}"),
        }
    };
    lock(&pending).closed = true;
    fail_all(&pending, &reason);
}

fn dispatch_line(line: &[u8], outgoing: &mpsc::Sender<Vec<u8>>, pending: &SharedPending) {
    if line.trim_ascii().is_empty() {
        return;
    }
    let messages = match from_server(line) {
        Ok(messages) => messages,
        Err(e) => {
            tracing::warn!("ignoring stdio MCP output that is not JSON: {e}");
            return;
        }
    };
    for message in messages {
        match message {
            FromServer::Reply { id, response } => deliver(&id, response, pending),
            FromServer::Request { id, method } => {
                // Never block here: replies must keep flowing while stdin is full.
                if let Ok(line) = encode_line(&answer_server_request(id, &method)) {
                    let _ = outgoing.try_send(line);
                }
            }
            FromServer::Ignored => {}
        }
    }
}

fn deliver(
    id: &Value,
    response: std::result::Result<JsonRpcResponse, String>,
    pending: &SharedPending,
) {
    let mut pending = lock(pending);
    let is_error = response.as_ref().is_ok_and(|r| r.error.is_some());
    let key = if id.is_null() && is_error && pending.waiting.len() == 1 {
        // An error without an ID can only be attributed when one request is waiting.
        pending.waiting.keys().next().copied()
    } else {
        id.as_u64()
    };
    let Some(sender) = key.and_then(|key| pending.waiting.remove(&key)) else {
        tracing::debug!("ignoring stdio MCP reply with unknown or stale ID {id}");
        return;
    };
    let _ = sender.send(
        response.map_err(|e| TalonError::Protocol(format!("malformed stdio MCP response: {e}"))),
    );
}
