//! Tests the stdio client against a misbehaving server process.
//!
//! The test binary starts itself with `fake-server` as its argument to act as that server.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use talon_core::{Result, TalonError};
use talon_mcp::McpClient;
use tokio::io::AsyncReadExt;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "fake-server") {
        let version = args.get(1).map_or("2025-03-26", String::as_str);
        return fake_server(version);
    }
    tokio::runtime::Runtime::new()?.block_on(async {
        late_replies_and_server_messages_do_not_break_matching().await?;
        println!("late_replies_and_server_messages_do_not_break_matching ... ok");
        oversized_reply_fails_only_the_current_request().await?;
        println!("oversized_reply_fails_only_the_current_request ... ok");
        server_exit_fails_the_request_at_once().await?;
        println!("server_exit_fails_the_request_at_once ... ok");
        unsupported_protocol_version_disconnects().await?;
        println!("unsupported_protocol_version_disconnects ... ok");
        dropping_the_client_kills_the_server().await?;
        println!("dropping_the_client_kills_the_server ... ok");
        Ok(())
    })
}

fn connect(server_args: &[&str]) -> Result<McpClient> {
    let program = std::env::current_exe()?;
    let args = [&["fake-server"], server_args].concat();
    McpClient::connect_stdio(&program.to_string_lossy(), &args)
}

async fn error_text(client: &McpClient, method: &str) -> String {
    match client.request(method, None).await {
        Ok(value) => format!("unexpected success: {value}"),
        Err(e) => e.to_string(),
    }
}

async fn late_replies_and_server_messages_do_not_break_matching() -> Result<()> {
    let client = connect(&[])?;
    client.initialize().await?;
    let client = client.with_timeout(Duration::from_secs(2));
    let error = error_text(&client, "stall-mid-line").await;
    assert!(error.contains("timed out"), "{error}");
    let result = client
        .with_timeout(Duration::from_secs(20))
        .request("after-stall", None)
        .await?;
    assert_eq!(
        result,
        json!({ "initialized": true, "cancelled": 2, "pong": {} })
    );
    Ok(())
}

async fn oversized_reply_fails_only_the_current_request() -> Result<()> {
    let client = connect(&[])?;
    client.initialize().await?;
    let error = error_text(&client, "oversized").await;
    assert!(error.contains("too large"), "{error}");
    client.ping().await?;
    client.close().await
}

async fn server_exit_fails_the_request_at_once() -> Result<()> {
    let client = connect(&[])?;
    client.initialize().await?;
    let started = Instant::now();
    let error = error_text(&client, "exit").await;
    assert!(error.contains("closed stream"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(20));
    Ok(())
}

async fn unsupported_protocol_version_disconnects() -> Result<()> {
    let client = connect(&["1999-01-01"])?;
    let Err(e) = client.initialize().await else {
        return Err(TalonError::Protocol("version was accepted".into()));
    };
    assert!(e.to_string().contains("1999-01-01"), "{e}");
    let error = error_text(&client, "ping").await;
    assert!(error.contains("closed stream"), "{error}");
    Ok(())
}

async fn dropping_the_client_kills_the_server() -> Result<()> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let client = connect(&[])?;
    client.initialize().await?;
    client
        .request("connect-and-hang", Some(json!({ "port": port })))
        .await?;
    let (mut connection, _) = listener.accept().await?;
    drop(client);
    // The hung server ignores the end of stdin, so only its death closes the connection.
    let mut buf = [0u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(10), connection.read(&mut buf))
        .await
        .map_err(|_| TalonError::Protocol("server outlived the client".into()))?;
    assert!(matches!(read, Ok(0) | Err(_)));
    Ok(())
}

fn send(text: &str) -> Result<()> {
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(text.as_bytes())?;
    Ok(stdout.flush()?)
}

fn fake_server(version: &str) -> Result<()> {
    let mut lines = std::io::stdin().lock().lines();
    let mut initialized = false;
    let mut cancelled = Value::Null;
    let mut unsent = String::new();
    while let Some(line) = lines.next() {
        let message: Value = serde_json::from_str(&line?)?;
        let id = &message["id"];
        let reply = |result: Value| {
            send(&format!(
                "{}\n",
                json!({ "jsonrpc": "2.0", "id": id, "result": result })
            ))
        };
        match message["method"].as_str().unwrap_or_default() {
            "initialize" => reply(json!({
                "protocolVersion": version,
                "capabilities": {},
                "serverInfo": { "name": "fake", "version": "0" }
            }))?,
            "notifications/initialized" => initialized = true,
            "notifications/cancelled" => cancelled = message["params"]["requestId"].clone(),
            "ping" => reply(json!({}))?,
            "stall-mid-line" => {
                let late = json!({ "jsonrpc": "2.0", "id": id, "result": "stale" }).to_string();
                let (now, later) = late.split_at(20);
                send(now)?;
                unsent = format!("{later}\n");
            }
            "after-stall" => {
                send(&unsent)?;
                send("a log line that does not belong on stdout\n")?;
                send("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\"}\n")?;
                send("{\"jsonrpc\":\"2.0\",\"id\":\"s1\",\"method\":\"ping\"}\n")?;
                let pong: Value = match lines.next() {
                    Some(line) => serde_json::from_str(&line?)?,
                    None => Value::Null,
                };
                let pong = if pong["id"] == "s1" {
                    pong["result"].clone()
                } else {
                    Value::Null
                };
                reply(json!({
                    "initialized": initialized,
                    "cancelled": cancelled,
                    "pong": pong
                }))?;
            }
            "oversized" => {
                let padding = "x".repeat(talon_mcp::protocol::MAX_LINE_BYTES);
                reply(json!(padding))?;
            }
            "exit" => return Ok(()),
            "connect-and-hang" => {
                let port = message["params"]["port"].as_u64().unwrap_or_default();
                let _connection = std::net::TcpStream::connect(format!("127.0.0.1:{port}"))?;
                reply(json!({}))?;
                std::thread::sleep(Duration::from_secs(60));
                return Ok(());
            }
            _ => {}
        }
    }
    Ok(())
}
