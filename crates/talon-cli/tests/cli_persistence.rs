use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};
use talon_core::Result;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../talon-embed/tests/fixtures")
        .join(name)
}

fn talon(args: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_talon"))
        .args(args)
        .env_remove("DATABASE_URL")
        .output()?)
}

fn stdout_json(output: &Output) -> Result<Value> {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn assert_fails(output: &Output, expected: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains(expected), "{stderr}");
}

/// Call an MCP method on a new server process that uses `data_dir`.
fn mcp_call(data_dir: &str, method: &str, params: Value) -> Result<Value> {
    let data_dir_arg = format!("--stdio-arg={data_dir}");
    stdout_json(&talon(&[
        "mcp-call",
        "--stdio-cmd",
        env!("CARGO_BIN_EXE_talon"),
        "--stdio-arg=serve-mcp",
        "--stdio-arg=--data-dir",
        &data_dir_arg,
        "--method",
        method,
        "--params",
        &params.to_string(),
    ])?)
}

fn write_file(dir: &Path, content: &str) -> Result<String> {
    let path = dir.join("doc.txt");
    std::fs::write(&path, content)?;
    Ok(path.to_string_lossy().into_owned())
}

#[test]
fn documents_survive_between_processes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = write_file(dir.path(), "Reciprocal rank fusion merges candidate lists.")?;
    let data_dir = dir.path().join("data").to_string_lossy().into_owned();

    let ingest = talon(&[
        "ingest",
        "--file",
        &file,
        "--id",
        "rrf",
        "--title",
        "Fusion",
        "--data-dir",
        &data_dir,
    ])?;
    assert_eq!(stdout_json(&ingest)?, json!({ "id": "rrf", "chunks": 1 }));

    for mode in ["lexical", "dense", "rrf"] {
        let hits = stdout_json(&talon(&[
            "search",
            "--query",
            "rank fusion",
            "--mode",
            mode,
            "--data-dir",
            &data_dir,
        ])?)?;
        assert_eq!(hits[0]["doc_id"], "rrf", "{mode}");
    }

    let listed = mcp_call(
        &data_dir,
        "resources/read",
        json!({ "uri": "corpus://documents" }),
    )?;
    assert!(listed.to_string().contains("rrf"), "{listed}");
    let delete = json!({ "name": "delete_document", "arguments": { "id": "rrf" } });
    let deleted = mcp_call(&data_dir, "tools/call", delete)?;
    assert!(deleted.to_string().contains("true"), "{deleted}");

    let hits = talon(&["search", "--query", "fusion", "--data-dir", &data_dir])?;
    assert_eq!(stdout_json(&hits)?, json!([]));
    Ok(())
}

#[test]
fn text_at_the_end_of_a_chunk_affects_onnx_results() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let data_dir = dir.path().join("data").to_string_lossy().into_owned();
    let [bi, cross, vocab] = ["bi_encoder.onnx", "cross_encoder.onnx", "vocab.json"]
        .map(|name| fixture(name).to_string_lossy().into_owned());
    let models = [
        "--data-dir",
        &data_dir,
        "--embed-onnx",
        &bi,
        "--rerank-onnx",
        &cross,
        "--vocab",
        &vocab,
    ];

    // The same 60 words, more than the models' 32 tokens, then the only difference. The unrelated
    // document has the smaller id, which decides ties.
    let head =
        "baking sourdough bread with high hydration flour gardening tomatoes in raised beds "
            .repeat(5);
    for (id, tail) in [
        (
            "a-unrelated",
            "astronomy telescope alignment for lunar craters",
        ),
        (
            "b-relevant",
            "tantivy bm25 lexical search combined with pgvector hnsw",
        ),
    ] {
        let file = write_file(dir.path(), &format!("{head} {tail}"))?;
        let mut args = vec!["ingest", "--file", &file, "--id", id, "--title", "Notes"];
        args.extend(models);
        assert_eq!(stdout_json(&talon(&args)?)?["chunks"], 1);
    }
    for rerank in [false, true] {
        let mut args = vec![
            "search",
            "--query",
            "hybrid retrieval bm25 vector",
            "--mode",
            "dense",
        ];
        if rerank {
            args.push("--rerank");
        }
        args.extend(models);
        let hits = stdout_json(&talon(&args)?)?;
        assert_eq!(hits[0]["doc_id"], "b-relevant", "{hits}");
    }

    // Without the models, the stored vectors would be compared with hashed ones.
    let mixed = talon(&["search", "--query", "bm25", "--data-dir", &data_dir])?;
    assert_fails(&mixed, "--reembed");
    Ok(())
}

#[test]
fn unusable_options_are_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = write_file(dir.path(), "text")?;
    let ingest = ["ingest", "--file", &file, "--id", "x", "--title", "X"];
    assert_fails(&talon(&ingest)?, "--data-dir or --database-url");

    let model = fixture("cross_encoder.onnx").to_string_lossy().into_owned();
    let search = ["search", "--query", "x", "--rerank-onnx", &model];
    assert_fails(&talon(&search)?, "--vocab is required");
    Ok(())
}
