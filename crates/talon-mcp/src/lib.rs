pub mod client;
mod client_http;
mod client_stdio;
mod framing;
mod message;
pub mod protocol;
pub mod server;
mod sse;
pub mod transport_http;
pub mod transport_stdio;

pub use client::McpClient;
pub use protocol::{
    CallToolParams, CallToolResult, GetPromptResult, InitializeResult, JsonRpcError,
    JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION, PromptDefinition, ReadResourceResult,
    ResourceDefinition, ToolDefinition,
};
pub use server::McpServer;
pub use transport_http::{build_router, build_router_for, serve_http};
pub use transport_stdio::serve_stdio;
