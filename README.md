# talon-rag

Unified hybrid retrieval, ONNX Runtime (`ort`) inference, Model Context Protocol (MCP) server/client, and PyTorch + JAX training/export pipeline.

## Architecture

- **`crates/talon-core`** — Document/chunk models, overlapping iterative word chunker, Reciprocal Rank Fusion (`fuse_rrf`), JAX-calibrated linear fusion (`fuse_linear`), and retrieval metrics (`Recall@k`, `MRR@k`, `NDCG@k`).
- **`crates/talon-embed`** — Embedding and reranking traits, `VocabTokenizer`, deterministic `HashEmbedder`/`OverlapReranker` fallbacks, and real ONNX Runtime (`ort`) wrappers:
  - `OnnxEmbedder` (PyTorch-exported bi-encoder)
  - `OnnxReranker` (PyTorch-exported cross-encoder)
  - `OnnxProjection` (JAX-exported Matryoshka linear projection)
- **`crates/talon-index`** — Hybrid retrieval engine combining **Tantivy** BM25 lexical search with **`pgvector`** HNSW cosine search (`PgVectorStore`, plus `InMemoryVectorStore` for local/offline runs).
- **`crates/talon-mcp`** — JSON-RPC 2.0 **MCP server and client** over both **stdio** and **Streamable HTTP** (`axum` / `reqwest`):
  - Tools: `ingest_document`, `hybrid_search`, `delete_document`, `index_stats`
  - Resources: `corpus://stats`, `corpus://documents`, `corpus://doc/{id}`
  - Prompts: `grounded_qa`
- **`crates/talon-cli`** — `talon` CLI (`serve-mcp`, `mcp-call`, `ingest`, `search`, `eval`).
- **`ml/`** — Python ML pipeline (`uv`):
  - `ml/pytorch/train_and_export.py` — Trains `BiEncoder` (InfoNCE) and `CrossEncoder` (BCE), exports `vocab.json`, `bi_encoder.onnx`, and `cross_encoder.onnx`, and verifies numerical parity against `onnxruntime`.
  - `ml/jax/train_fusion.py` — Uses `jax.jit`, `jax.vmap`, `jax.value_and_grad`, and `optax.adam` with differentiable ListNet loss to export `fusion_config.json` and `projection.onnx`, verified against `onnxruntime`.

## Quick Start

### 1. Train & Export PyTorch + JAX ONNX Artifacts

```bash
uv sync --directory ml
uv run --directory ml python pytorch/train_and_export.py --out-dir ../crates/talon-embed/tests/fixtures
uv run --directory ml python jax/train_fusion.py --out-dir ../crates/talon-embed/tests/fixtures
uv run --directory ml pytest
uv run --directory ml ruff check .
```

### 2. Optional: Start PostgreSQL + `pgvector`

```bash
docker compose up -d
export DATABASE_URL=postgres://talon:talon_dev_password@127.0.0.1:5432/talon_rag
```

### 3. Run the MCP Server & Client

```bash
# Streamable HTTP MCP server backed by ONNX (ort) + Tantivy + pgvector
cargo run --bin talon -- serve-mcp --transport http --bind 127.0.0.1:8787 \
  --data-dir ./data \
  --database-url "$DATABASE_URL" \
  --embed-onnx crates/talon-embed/tests/fixtures/bi_encoder.onnx \
  --rerank-onnx crates/talon-embed/tests/fixtures/cross_encoder.onnx \
  --vocab crates/talon-embed/tests/fixtures/vocab.json \
  --fusion-config crates/talon-embed/tests/fixtures/fusion_config.json

# Query via the built-in MCP HTTP client
cargo run --bin talon -- mcp-call --url http://127.0.0.1:8787/mcp --method tools/list

# Or run over stdio
cargo run --bin talon -- serve-mcp --transport stdio
```

### 4. Build, Lint & Test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo test --workspace --doc
```
