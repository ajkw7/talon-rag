use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use talon_core::{Result, TalonError};

use crate::client_http::{HttpTransport, Outcome};
use crate::client_stdio::StdioTransport;
use crate::protocol::{
    CallToolResult, GetPromptResult, InitializeResult, JsonRpcRequest, JsonRpcResponse,
    MCP_PROTOCOL_VERSION, PromptDefinition, ReadResourceResult, ResourceDefinition, ToolDefinition,
};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

enum ClientTransport {
    Stdio(Box<StdioTransport>),
    Http(HttpTransport),
}

/// MCP client supporting both stdio subprocess and Streamable HTTP transports.
pub struct McpClient {
    transport: ClientTransport,
    next_id: AtomicU64,
    timeout: Duration,
}

impl McpClient {
    /// Start `program` as an MCP server. The process is killed if the client is dropped.
    pub fn connect_stdio(program: &str, args: &[&str]) -> Result<Self> {
        let transport = StdioTransport::spawn(program, args)?;
        Ok(Self::new(ClientTransport::Stdio(Box::new(transport))))
    }

    pub fn connect_http(url: impl Into<String>) -> Result<Self> {
        let transport = HttpTransport::new(url.into())?;
        Ok(Self::new(ClientTransport::Http(transport)))
    }

    fn new(transport: ClientTransport) -> Self {
        Self {
            transport,
            next_id: AtomicU64::new(1),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Set the overall time limit for each request (30 seconds by default).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn new_request(&self, method: &str, params: Option<Value>) -> (u64, JsonRpcRequest) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        (id, JsonRpcRequest::new(json!(id), method, params))
    }

    pub async fn request(&self, method: &str, params: Option<Value>) -> Result<Value> {
        let (id, req) = self.new_request(method, params);
        match tokio::time::timeout(self.timeout, self.exchange(id, &req)).await {
            Ok(response) => into_result(response?),
            Err(_) => {
                // `initialize` is the one request that must not be cancelled.
                if let ClientTransport::Stdio(stdio) = &self.transport
                    && method != "initialize"
                {
                    stdio.cancel(id);
                }
                Err(timed_out())
            }
        }
    }

    /// Send a request, starting a new HTTP session if the server has ended the current one.
    async fn exchange(&self, id: u64, req: &JsonRpcRequest) -> Result<JsonRpcResponse> {
        let http = match &self.transport {
            ClientTransport::Stdio(stdio) => return stdio.request(id, req).await,
            ClientTransport::Http(http) => http,
        };
        let expired = match http.request(id, req).await? {
            Outcome::Reply(reply) => return Ok(reply),
            Outcome::SessionExpired(expired) => expired,
        };
        {
            let _renewing = http.renewal.lock().await;
            // Another request may have replaced the session in the meantime.
            if http.session().is_none_or(|current| current == expired) {
                self.handshake().await?;
            }
        }
        match http.request(id, req).await? {
            Outcome::Reply(reply) => Ok(reply),
            Outcome::SessionExpired(_) => Err(session_rejected()),
        }
    }

    /// Initialize the session and send `notifications/initialized`.
    ///
    /// Disconnects if the server picks a protocol version this client does not support.
    pub async fn initialize(&self) -> Result<InitializeResult> {
        tokio::time::timeout(self.timeout, self.handshake())
            .await
            .map_err(|_| timed_out())?
    }

    async fn handshake(&self) -> Result<InitializeResult> {
        let params = json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "talon-mcp-client", "version": env!("CARGO_PKG_VERSION") }
        });
        let (id, req) = self.new_request("initialize", Some(params));
        let reply = match &self.transport {
            ClientTransport::Stdio(stdio) => stdio.request(id, &req).await?,
            ClientTransport::Http(http) => match http.request(id, &req).await? {
                Outcome::Reply(reply) => reply,
                Outcome::SessionExpired(_) => return Err(session_rejected()),
            },
        };
        let result: InitializeResult = serde_json::from_value(into_result(reply)?)?;
        if result.protocol_version != MCP_PROTOCOL_VERSION {
            self.close().await?;
            return Err(TalonError::Protocol(format!(
                "server selected unsupported MCP protocol version '{}' (supported: {MCP_PROTOCOL_VERSION})",
                result.protocol_version
            )));
        }

        let initialized = JsonRpcRequest::notification("notifications/initialized", None);
        match &self.transport {
            ClientTransport::Stdio(stdio) => stdio.send(&initialized).await?,
            ClientTransport::Http(http) => http.notify(&initialized).await?,
        }
        Ok(result)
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

    /// End the HTTP session, or shut down the stdio server process.
    pub async fn close(&self) -> Result<()> {
        match &self.transport {
            ClientTransport::Stdio(stdio) => stdio.close().await,
            ClientTransport::Http(http) => {
                let _ = tokio::time::timeout(self.timeout, http.close()).await;
            }
        }
        Ok(())
    }
}

fn timed_out() -> TalonError {
    TalonError::Protocol("MCP request timed out".into())
}

fn session_rejected() -> TalonError {
    TalonError::Protocol("http MCP server rejected a newly created session".into())
}

fn into_result(resp: JsonRpcResponse) -> Result<Value> {
    if let Some(err) = resp.error {
        return Err(TalonError::Protocol(format!(
            "MCP error {}: {}",
            err.code, err.message
        )));
    }
    resp.result
        .ok_or_else(|| TalonError::Protocol("MCP response missing result".into()))
}
