pub mod client;
pub mod protocol;
pub mod server;
pub mod transport_http;
pub mod transport_stdio;

pub use client::McpClient;
pub use protocol::{
    CallToolParams, CallToolResult, GetPromptResult, InitializeResult, JsonRpcError,
    JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION, PromptDefinition, ReadResourceResult,
    ResourceDefinition, ToolDefinition,
};
pub use server::McpServer;
pub use transport_http::{build_router, serve_http};
pub use transport_stdio::serve_stdio;
