use std::future::Future;
use std::sync::Arc;

use serde_json::{Value, json};
use talon_core::{Document, HybridMode, SearchQuery};
use talon_index::HybridEngine;

use crate::message::{Incoming, Payload, Reply};
use crate::protocol::{
    CallToolParams, CallToolResult, ContentBlock, ERR_INTERNAL, ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, GetPromptResult, ImplementationInfo,
    InitializeResult, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION,
    PromptArgument, PromptDefinition, PromptMessage, ReadResourceResult, ResourceContent,
    ResourceDefinition, ToolDefinition,
};

/// MCP server exposing `HybridEngine` tools, resources, and prompts over JSON-RPC 2.0.
#[derive(Clone)]
pub struct McpServer {
    engine: Arc<HybridEngine>,
}

impl McpServer {
    pub fn new(engine: Arc<HybridEngine>) -> Self {
        Self { engine }
    }

    pub fn tool_definitions() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "ingest_document".into(),
                description: "Chunk, embed, and index a document into Tantivy BM25 and the vector store.".into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["id", "title", "content"],
                    "properties": {
                        "id": { "type": "string" },
                        "title": { "type": "string" },
                        "content": { "type": "string" },
                        "metadata": { "type": "object" }
                    }
                }),
            },
            ToolDefinition {
                name: "hybrid_search".into(),
                description: "Run hybrid BM25 + dense vector retrieval with RRF or calibrated linear fusion and optional reranking.".into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string" },
                        "top_k": { "type": "integer", "minimum": 1, "maximum": 256, "default": 5 },
                        "mode": { "type": "string", "enum": ["rrf", "linear_calibrated", "lexical_only", "dense_only"], "default": "rrf" },
                        "rerank": { "type": "boolean", "default": false }
                    }
                }),
            },
            ToolDefinition {
                name: "delete_document".into(),
                description: "Delete a document and its chunks from both lexical and vector indexes.".into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string" }
                    }
                }),
            },
            ToolDefinition {
                name: "index_stats".into(),
                description: "Return document count, chunk count, embedding dimension, and vector backend.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
        ]
    }

    pub fn resource_definitions() -> Vec<ResourceDefinition> {
        vec![
            ResourceDefinition {
                uri: "corpus://stats".into(),
                name: "Index Statistics".into(),
                description: "Current hybrid index statistics as JSON.".into(),
                mime_type: "application/json".into(),
            },
            ResourceDefinition {
                uri: "corpus://documents".into(),
                name: "Document Catalog".into(),
                description: "List of indexed documents with IDs and titles.".into(),
                mime_type: "application/json".into(),
            },
        ]
    }

    pub fn prompt_definitions() -> Vec<PromptDefinition> {
        vec![PromptDefinition {
            name: "grounded_qa".into(),
            description: "Retrieve hybrid search context and build a grounded QA prompt.".into(),
            arguments: vec![
                PromptArgument {
                    name: "question".into(),
                    description: "Question to answer using indexed documents.".into(),
                    required: true,
                },
                PromptArgument {
                    name: "top_k".into(),
                    description: "Number of retrieved chunks to include (default 4).".into(),
                    required: false,
                },
            ],
        }]
    }

    /// Handle a single JSON-RPC request. Returns `None` for notifications without an `id`.
    pub async fn handle_request(&self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
        let id = req.id.clone()?;
        if req.jsonrpc != JSONRPC_VERSION {
            return Some(JsonRpcResponse::err(
                id,
                ERR_INVALID_REQUEST,
                "jsonrpc must be '2.0'",
            ));
        }

        let result = match req.method.as_str() {
            "initialize" => self.handle_initialize(),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": Self::tool_definitions() })),
            "tools/call" => self.handle_tool_call(req.params).await,
            "resources/list" => Ok(json!({ "resources": Self::resource_definitions() })),
            "resources/read" => self.handle_resource_read(req.params).await,
            "prompts/list" => Ok(json!({ "prompts": Self::prompt_definitions() })),
            "prompts/get" => self.handle_prompt_get(req.params).await,
            other => {
                return Some(JsonRpcResponse::err(
                    id,
                    ERR_METHOD_NOT_FOUND,
                    format!("method not found: {other}"),
                ));
            }
        };

        Some(match result {
            Ok(val) => JsonRpcResponse::ok(id, val),
            Err((code, msg)) => JsonRpcResponse::err(id, code, msg),
        })
    }

    /// Handle a decoded payload. Returns `None` if it contains nothing to answer.
    pub(crate) async fn handle_payload(&self, payload: Payload) -> Option<Reply> {
        match payload {
            Payload::Single(message) => self.handle_incoming(message).await.map(Reply::Single),
            Payload::Batch(messages) => {
                let mut responses = Vec::new();
                for message in messages {
                    responses.extend(self.handle_incoming(message).await);
                }
                (!responses.is_empty()).then_some(Reply::Batch(responses))
            }
        }
    }

    async fn handle_incoming(&self, message: Incoming) -> Option<JsonRpcResponse> {
        match message {
            Incoming::Request { id, request } => {
                let server = self.clone();
                contain_panic(id, async move { server.handle_request(request).await }).await
            }
            Incoming::Notification | Incoming::Response => None,
            Incoming::Invalid(error) => Some(error),
        }
    }

    fn handle_initialize(&self) -> std::result::Result<Value, (i32, String)> {
        let res = InitializeResult {
            protocol_version: MCP_PROTOCOL_VERSION.into(),
            capabilities: json!({
                "tools": {},
                "resources": {},
                "prompts": {}
            }),
            server_info: ImplementationInfo {
                name: "talon-rag".into(),
                version: env!("CARGO_PKG_VERSION").into(),
            },
        };
        serde_json::to_value(res).map_err(|e| (ERR_INTERNAL, e.to_string()))
    }

    async fn handle_tool_call(
        &self,
        params: Option<Value>,
    ) -> std::result::Result<Value, (i32, String)> {
        let raw = params.ok_or_else(|| (ERR_INVALID_PARAMS, "missing params".into()))?;
        let parsed: CallToolParams =
            serde_json::from_value(raw).map_err(|e| (ERR_INVALID_PARAMS, e.to_string()))?;

        let call_result = match parsed.name.as_str() {
            "ingest_document" => self.tool_ingest(parsed.arguments).await,
            "hybrid_search" => self.tool_search(parsed.arguments).await,
            "delete_document" => self.tool_delete(parsed.arguments).await,
            "index_stats" => self.tool_stats().await,
            unknown => Ok(CallToolResult {
                content: vec![ContentBlock::text(format!("unknown tool: {unknown}"))],
                is_error: true,
            }),
        }?;

        serde_json::to_value(call_result).map_err(|e| (ERR_INTERNAL, e.to_string()))
    }

    async fn tool_ingest(&self, args: Value) -> std::result::Result<CallToolResult, (i32, String)> {
        let doc: Document =
            serde_json::from_value(args).map_err(|e| (ERR_INVALID_PARAMS, e.to_string()))?;
        match self.engine.ingest_document(doc.clone()).await {
            Ok(chunks) => Ok(CallToolResult {
                content: vec![ContentBlock::text(
                    json!({ "id": doc.id, "chunks_indexed": chunks }).to_string(),
                )],
                is_error: false,
            }),
            Err(e) => Ok(CallToolResult {
                content: vec![ContentBlock::text(e.to_string())],
                is_error: true,
            }),
        }
    }

    async fn tool_search(&self, args: Value) -> std::result::Result<CallToolResult, (i32, String)> {
        let query_text = args
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "missing 'query' string".into()))?;
        let top_k = match args.get("top_k") {
            None => 5,
            Some(raw) => raw
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    (
                        ERR_INVALID_PARAMS,
                        "'top_k' must be a positive integer".into(),
                    )
                })?,
        };
        let mode = match args.get("mode") {
            None => HybridMode::Rrf,
            Some(raw) => match raw.as_str() {
                Some("rrf") => HybridMode::Rrf,
                Some("linear_calibrated") => HybridMode::LinearCalibrated,
                Some("lexical_only") => HybridMode::LexicalOnly,
                Some("dense_only") => HybridMode::DenseOnly,
                _ => return Err((ERR_INVALID_PARAMS, format!("unknown 'mode': {raw}"))),
            },
        };
        let rerank = match args.get("rerank") {
            None => false,
            Some(raw) => raw
                .as_bool()
                .ok_or_else(|| (ERR_INVALID_PARAMS, "'rerank' must be a boolean".into()))?,
        };

        let mut query = SearchQuery::new(query_text, top_k);
        query.mode = mode;
        query.rerank = rerank;

        match self.engine.hybrid_search(&query).await {
            Ok(hits) => Ok(CallToolResult {
                content: vec![ContentBlock::text(
                    serde_json::to_string(&json!({ "hits": hits }))
                        .map_err(|e| (ERR_INTERNAL, e.to_string()))?,
                )],
                is_error: false,
            }),
            Err(e) => Ok(CallToolResult {
                content: vec![ContentBlock::text(e.to_string())],
                is_error: true,
            }),
        }
    }

    async fn tool_delete(&self, args: Value) -> std::result::Result<CallToolResult, (i32, String)> {
        let id = args
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "missing 'id' string".into()))?;
        match self.engine.delete_document(id).await {
            Ok(deleted) => Ok(CallToolResult {
                content: vec![ContentBlock::text(
                    json!({ "id": id, "deleted": deleted }).to_string(),
                )],
                is_error: false,
            }),
            Err(e) => Ok(CallToolResult {
                content: vec![ContentBlock::text(e.to_string())],
                is_error: true,
            }),
        }
    }

    async fn tool_stats(&self) -> std::result::Result<CallToolResult, (i32, String)> {
        let stats = self
            .engine
            .stats()
            .await
            .map_err(|e| (ERR_INTERNAL, e.to_string()))?;
        Ok(CallToolResult {
            content: vec![ContentBlock::text(
                serde_json::to_string(&stats).map_err(|e| (ERR_INTERNAL, e.to_string()))?,
            )],
            is_error: false,
        })
    }

    async fn handle_resource_read(
        &self,
        params: Option<Value>,
    ) -> std::result::Result<Value, (i32, String)> {
        let uri = params
            .as_ref()
            .and_then(|v| v.get("uri"))
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "missing resource 'uri'".into()))?;

        let text = if uri == "corpus://stats" {
            let stats = self
                .engine
                .stats()
                .await
                .map_err(|e| (ERR_INTERNAL, e.to_string()))?;
            serde_json::to_string(&stats).map_err(|e| (ERR_INTERNAL, e.to_string()))?
        } else if uri == "corpus://documents" {
            let docs = self
                .engine
                .list_documents()
                .map_err(|e| (ERR_INTERNAL, e.to_string()))?;
            let catalog: Vec<Value> = docs
                .into_iter()
                .map(|d| json!({ "id": d.id, "title": d.title, "metadata": d.metadata }))
                .collect();
            serde_json::to_string(&catalog).map_err(|e| (ERR_INTERNAL, e.to_string()))?
        } else if let Some(doc_id) = uri.strip_prefix("corpus://doc/") {
            let doc = self
                .engine
                .get_document(doc_id)
                .map_err(|e| (ERR_INTERNAL, e.to_string()))?
                .ok_or_else(|| (ERR_INVALID_PARAMS, format!("document not found: {doc_id}")))?;
            serde_json::to_string(&doc).map_err(|e| (ERR_INTERNAL, e.to_string()))?
        } else {
            return Err((ERR_INVALID_PARAMS, format!("unknown resource uri: {uri}")));
        };

        let result = ReadResourceResult {
            contents: vec![ResourceContent {
                uri: uri.to_string(),
                mime_type: "application/json".into(),
                text,
            }],
        };
        serde_json::to_value(result).map_err(|e| (ERR_INTERNAL, e.to_string()))
    }

    async fn handle_prompt_get(
        &self,
        params: Option<Value>,
    ) -> std::result::Result<Value, (i32, String)> {
        let name = params
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "missing prompt 'name'".into()))?;
        if name != "grounded_qa" {
            return Err((ERR_INVALID_PARAMS, format!("unknown prompt: {name}")));
        }
        let args = params.as_ref().and_then(|v| v.get("arguments"));
        let question = args
            .and_then(|a| a.get("question"))
            .and_then(Value::as_str)
            .ok_or_else(|| (ERR_INVALID_PARAMS, "missing 'question' argument".into()))?;
        // Prompt arguments are strings in MCP; numbers are accepted too.
        let top_k = match args.and_then(|a| a.get("top_k")) {
            None => 4,
            Some(raw) => raw
                .as_str()
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| raw.as_u64().and_then(|n| usize::try_from(n).ok()))
                .ok_or_else(|| {
                    (
                        ERR_INVALID_PARAMS,
                        "'top_k' must be a positive integer".into(),
                    )
                })?,
        };

        let query = SearchQuery::new(question, top_k);
        let hits = self
            .engine
            .hybrid_search(&query)
            .await
            .map_err(|e| (ERR_INTERNAL, e.to_string()))?;

        let mut context = String::new();
        for (i, hit) in hits.iter().enumerate() {
            context.push_str(&format!(
                "[{}] {} ({}): {}\n",
                i + 1,
                hit.title,
                hit.doc_id,
                hit.body
            ));
        }

        let prompt = GetPromptResult {
            description: "Grounded QA prompt populated via hybrid retrieval.".into(),
            messages: vec![PromptMessage {
                role: "user".into(),
                content: ContentBlock::text(format!(
                    "Answer the question strictly using the retrieved context.\n\nContext:\n{context}\nQuestion: {question}"
                )),
            }],
        };
        serde_json::to_value(prompt).map_err(|e| (ERR_INTERNAL, e.to_string()))
    }
}

/// Run a handler in its own task so that a panic becomes an error response.
async fn contain_panic<F>(id: Value, handler: F) -> Option<JsonRpcResponse>
where
    F: Future<Output = Option<JsonRpcResponse>> + Send + 'static,
{
    match tokio::spawn(handler).await {
        Ok(response) => response,
        Err(e) => {
            tracing::error!("MCP request handler failed: {e}");
            Some(JsonRpcResponse::err(
                id,
                ERR_INTERNAL,
                "internal error while handling the request",
            ))
        }
    }
}
