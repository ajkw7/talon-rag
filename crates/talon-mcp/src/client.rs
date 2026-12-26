use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use talon_core::{Result, TalonError};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::protocol::{
    CallToolResult, GetPromptResult, InitializeResult, JsonRpcRequest, JsonRpcResponse,
    MAX_LINE_BYTES, MCP_PROTOCOL_VERSION, PromptDefinition, ReadResourceResult, ResourceDefinition,
    ToolDefinition,
};

const SESSION_HEADER: &str = "mcp-session-id";
const DEFAULT_TIMEOUT_SECS: u64 = 30;

struct StdioTransport {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

enum ClientTransport {
    Stdio(Box<Mutex<StdioTransport>>),
    Http {
        client: reqwest::Client,
        url: String,
        session_id: Mutex<Option<String>>,
    },
}

/// MCP client supporting both stdio subprocess and Streamable HTTP transports.
pub struct McpClient {
    transport: ClientTransport,
    next_id: AtomicU64,
    timeout: Duration,
}

impl McpClient {
    pub fn connect_stdio(program: &str, args: &[&str]) -> Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| TalonError::Protocol("failed to capture child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TalonError::Protocol("failed to capture child stdout".into()))?;

        Ok(Self {
            transport: ClientTransport::Stdio(Box::new(Mutex::new(StdioTransport {
                child,
                stdin,
                stdout: BufReader::new(stdout),
            }))),
            next_id: AtomicU64::new(1),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        })
    }

    pub fn connect_http(url: impl Into<String>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(DEFAULT_TIMEOUT_SECS))
            .build()
            .map_err(|e| TalonError::Protocol(format!("http client build error: {e}")))?;
        Ok(Self {
            transport: ClientTransport::Http {
                client,
                url: url.into(),
                session_id: Mutex::new(None),
            },
            next_id: AtomicU64::new(1),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        })
    }

    pub async fn request(&self, method: &str, params: Option<Value>) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = JsonRpcRequest::new(json!(id), method, params);
        let resp = match &self.transport {
            ClientTransport::Stdio(stdio) => self.send_stdio(stdio, &req).await?,
            ClientTransport::Http {
                client,
                url,
                session_id,
            } => self.send_http(client, url, session_id, &req).await?,
        };
        if let Some(err) = resp.error {
            return Err(TalonError::Protocol(format!(
                "MCP error {}: {}",
                err.code, err.message
            )));
        }
        resp.result
            .ok_or_else(|| TalonError::Protocol("MCP response missing result".into()))
    }

    async fn send_stdio(
        &self,
        stdio: &Mutex<StdioTransport>,
        req: &JsonRpcRequest,
    ) -> Result<JsonRpcResponse> {
        let encoded = serde_json::to_string(req)?;
        let mut guard = stdio.lock().await;
        guard.stdin.write_all(encoded.as_bytes()).await?;
        guard.stdin.write_all(b"\n").await?;
        guard.stdin.flush().await?;

        let mut line = String::new();
        let read_res = tokio::time::timeout(self.timeout, guard.stdout.read_line(&mut line))
            .await
            .map_err(|_| TalonError::Protocol("stdio MCP request timed out".into()))?;
        let n = read_res?;
        if n == 0 {
            return Err(TalonError::Protocol(
                "stdio MCP server closed stream".into(),
            ));
        }
        if n > MAX_LINE_BYTES {
            return Err(TalonError::Protocol("stdio MCP response too large".into()));
        }
        Ok(serde_json::from_str(line.trim())?)
    }

    async fn send_http(
        &self,
        client: &reqwest::Client,
        url: &str,
        session_id: &Mutex<Option<String>>,
        req: &JsonRpcRequest,
    ) -> Result<JsonRpcResponse> {
        let mut builder = client.post(url).json(req);
        if let Some(sid) = session_id.lock().await.clone() {
            builder = builder.header(SESSION_HEADER, sid);
        }
        let resp = builder
            .send()
            .await
            .map_err(|e| TalonError::Protocol(format!("http MCP request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(TalonError::Protocol(format!(
                "http MCP returned status {}",
                resp.status()
            )));
        }
        if let Some(sid) = resp
            .headers()
            .get(SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(String::from)
        {
            *session_id.lock().await = Some(sid);
        }
        let body = resp
            .text()
            .await
            .map_err(|e| TalonError::Protocol(format!("http MCP body read error: {e}")))?;
        Ok(serde_json::from_str(&body)?)
    }

    pub async fn initialize(&self) -> Result<InitializeResult> {
        let params = json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "talon-mcp-client", "version": env!("CARGO_PKG_VERSION") }
        });
        let val = self.request("initialize", Some(params)).await?;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn ping(&self) -> Result<()> {
        let _ = self.request("ping", None).await?;
        Ok(())
    }

    pub async fn list_tools(&self) -> Result<Vec<ToolDefinition>> {
        let val = self.request("tools/list", None).await?;
        let raw = val
            .get("tools")
            .cloned()
            .ok_or_else(|| TalonError::Protocol("missing 'tools' field".into()))?;
        Ok(serde_json::from_value(raw)?)
    }

    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<CallToolResult> {
        let val = self
            .request(
                "tools/call",
                Some(json!({ "name": name, "arguments": arguments })),
            )
            .await?;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn list_resources(&self) -> Result<Vec<ResourceDefinition>> {
        let val = self.request("resources/list", None).await?;
        let raw = val
            .get("resources")
            .cloned()
            .ok_or_else(|| TalonError::Protocol("missing 'resources' field".into()))?;
        Ok(serde_json::from_value(raw)?)
    }

    pub async fn read_resource(&self, uri: &str) -> Result<ReadResourceResult> {
        let val = self
            .request("resources/read", Some(json!({ "uri": uri })))
            .await?;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn list_prompts(&self) -> Result<Vec<PromptDefinition>> {
        let val = self.request("prompts/list", None).await?;
        let raw = val
            .get("prompts")
            .cloned()
            .ok_or_else(|| TalonError::Protocol("missing 'prompts' field".into()))?;
        Ok(serde_json::from_value(raw)?)
    }

    pub async fn get_prompt(&self, name: &str, arguments: Value) -> Result<GetPromptResult> {
        let val = self
            .request(
                "prompts/get",
                Some(json!({ "name": name, "arguments": arguments })),
            )
            .await?;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn close(&self) -> Result<()> {
        match &self.transport {
            ClientTransport::Stdio(stdio) => {
                let mut guard = stdio.lock().await;
                let _ = guard.child.kill().await;
                Ok(())
            }
            ClientTransport::Http {
                client,
                url,
                session_id,
            } => {
                if let Some(sid) = session_id.lock().await.take() {
                    let _ = client.delete(url).header(SESSION_HEADER, sid).send().await;
                }
                Ok(())
            }
        }
    }
}
