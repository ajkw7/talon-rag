use serde::Serialize;
use serde_json::{Value, json};

use crate::protocol::{
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE, JSONRPC_VERSION, JsonRpcRequest,
    JsonRpcResponse, MAX_BATCH_MESSAGES,
};

/// One message received by the server.
#[derive(Debug)]
pub(crate) enum Incoming {
    Request { id: Value, request: JsonRpcRequest },
    Notification,
    Response,
    Invalid(JsonRpcResponse),
}

/// One decoded transport payload received by the server.
#[derive(Debug)]
pub(crate) enum Payload {
    Single(Incoming),
    Batch(Vec<Incoming>),
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum Reply {
    Single(JsonRpcResponse),
    Batch(Vec<JsonRpcResponse>),
}

fn is_valid_id(id: &Value) -> bool {
    id.is_string() || id.is_i64() || id.is_u64()
}

fn classify(value: Value) -> Incoming {
    let invalid = |id: Option<&Value>, message: &str| {
        let id = id.filter(|id| is_valid_id(id)).cloned();
        Incoming::Invalid(JsonRpcResponse::err(
            id.unwrap_or(Value::Null),
            ERR_INVALID_REQUEST,
            format!("invalid JSON-RPC request: {message}"),
        ))
    };

    let Some(object) = value.as_object() else {
        return invalid(None, "message must be an object");
    };
    let id = object.get("id");
    if object.get("jsonrpc").and_then(Value::as_str) != Some(JSONRPC_VERSION) {
        return invalid(id, "jsonrpc must be '2.0'");
    }
    let Some(method) = object.get("method") else {
        if object.contains_key("result") || object.contains_key("error") {
            return Incoming::Response;
        }
        return invalid(id, "missing 'method'");
    };
    let Some(method) = method.as_str() else {
        return invalid(id, "'method' must be a string");
    };
    match id {
        None => Incoming::Notification,
        Some(id) if is_valid_id(id) => Incoming::Request {
            id: id.clone(),
            request: JsonRpcRequest::new(id.clone(), method, object.get("params").cloned()),
        },
        Some(_) => invalid(None, "'id' must be a string or an integer"),
    }
}

impl Payload {
    /// Decode a single message or a batch. An error applies to the payload as a whole.
    pub(crate) fn parse(raw: &[u8]) -> std::result::Result<Self, Box<JsonRpcResponse>> {
        let value: Value = serde_json::from_slice(raw).map_err(|e| {
            Box::new(JsonRpcResponse::err(
                Value::Null,
                ERR_PARSE,
                format!("invalid JSON: {e}"),
            ))
        })?;
        let Value::Array(items) = value else {
            return match classify(value) {
                Incoming::Invalid(error) => Err(Box::new(error)),
                message => Ok(Self::Single(message)),
            };
        };
        if items.is_empty() {
            return Err(Box::new(JsonRpcResponse::err(
                Value::Null,
                ERR_INVALID_REQUEST,
                "batch must not be empty",
            )));
        }
        if items.len() > MAX_BATCH_MESSAGES {
            return Err(Box::new(JsonRpcResponse::err(
                Value::Null,
                ERR_INVALID_REQUEST,
                format!("batch exceeds {MAX_BATCH_MESSAGES} messages"),
            )));
        }
        let messages = items.into_iter().map(|item| match classify(item) {
            // The 2025-03-26 lifecycle forbids `initialize` inside a batch.
            Incoming::Request { id, request } if request.method == "initialize" => {
                Incoming::Invalid(JsonRpcResponse::err(
                    id,
                    ERR_INVALID_REQUEST,
                    "initialize must not be part of a batch",
                ))
            }
            message => message,
        });
        Ok(Self::Batch(messages.collect()))
    }

    pub(crate) fn is_initialize(&self) -> bool {
        matches!(self, Self::Single(Incoming::Request { request, .. }) if request.method == "initialize")
    }
}

/// One message received by the client.
#[derive(Debug)]
pub(crate) enum FromServer {
    /// `Err` holds the reason a reply with this ID could not be decoded.
    Reply {
        id: Value,
        response: std::result::Result<JsonRpcResponse, String>,
    },
    Request {
        id: Value,
        method: String,
    },
    /// Notifications and anything that needs no action.
    Ignored,
}

/// Decode a payload sent by a server into its messages, expanding batches.
pub(crate) fn from_server(raw: &[u8]) -> serde_json::Result<Vec<FromServer>> {
    let items = match serde_json::from_slice(raw)? {
        Value::Array(items) => items,
        single => vec![single],
    };
    Ok(items.into_iter().map(classify_from_server).collect())
}

fn classify_from_server(value: Value) -> FromServer {
    let Some(id) = value.get("id").cloned() else {
        return FromServer::Ignored;
    };
    if let Some(method) = value.get("method") {
        return match method.as_str() {
            Some(method) if is_valid_id(&id) => FromServer::Request {
                id,
                method: method.to_string(),
            },
            _ => FromServer::Ignored,
        };
    }
    FromServer::Reply {
        id,
        response: serde_json::from_value(value).map_err(|e| e.to_string()),
    }
}

/// The client offers no capabilities, so `ping` is the only request it serves.
pub(crate) fn answer_server_request(id: Value, method: &str) -> JsonRpcResponse {
    if method == "ping" {
        JsonRpcResponse::ok(id, json!({}))
    } else {
        JsonRpcResponse::err(
            id,
            ERR_METHOD_NOT_FOUND,
            format!("method not supported by client: {method}"),
        )
    }
}
