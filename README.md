# talon-rag

Unified hybrid retrieval, ONNX Runtime (`ort`) inference, Model Context Protocol (MCP) server/client, and PyTorch + JAX training/export pipeline.

## Architecture

- **`crates/talon-core`** — Document/chunk models, overlapping iterative word chunker, Reciprocal Rank Fusion (`fuse_rrf`), JAX-calibrated linear fusion (`fuse_linear`), and retrieval metrics (`Recall@k`, `MRR@k`, `NDCG@k`).
- **`crates/talon-embed`** — Embedding and reranking traits, `VocabTokenizer`, deterministic `HashEmbedder`/`OverlapReranker` fallbacks, and real ONNX Runtime (`ort`) wrappers:
  - `OnnxEmbedder` (PyTorch-exported bi-encoder)
  - `OnnxReranker` (PyTorch-exported cross-encoder)
  - Both read text longer than the model's sequence in windows, so all of a chunk counts (see [Long text](#long-text-and-onnx-models))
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

### 4. Ingest & Search from the CLI

```bash
cargo run --bin talon -- ingest --file notes.md --id notes --title "Notes" --data-dir ./data
cargo run --bin talon -- search --query "reciprocal rank fusion" --data-dir ./data
```

`ingest` needs `--data-dir` or `--database-url`; without either there is nowhere to save the index, and it is an error.

### 5. Build, Lint & Test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo test --workspace --doc
```

The Postgres tests are ignored by default. They create their own `talon_test_*` databases on the server in `DATABASE_URL`:

```bash
cargo test -p talon-index --test postgres -- --ignored
```

## Behaviour

### Persistence

| Options | Survives a restart |
| --- | --- |
| neither | nothing (in memory) |
| `--data-dir` | everything: the Tantivy index also stores the original documents and their vectors, each document in one commit |
| `--database-url` | everything: the lexical index is rebuilt in memory from Postgres at startup |
| both | everything, in both places |

- With both, startup copies documents that only one side has to the other, and the newer of two different versions wins. A delete that was interrupted between the two stores can therefore come back; repeat it.
- An ingest replaces a document completely or, if it fails, leaves the previous version in place.
- Stored vectors record which embedder made them. Opening an index with a different model, vocabulary, dimension or sequence length is an error; pass the original options, or `--reembed` to recompute the vectors. A Postgres table with another vector dimension cannot be converted and must be dropped.
- Indexes from releases that stored only chunks are upgraded when first opened: documents are rebuilt from their chunks (whitespace is not preserved) and embedded with the configured model, so pass the right model options.
- The document list is loaded at startup. Only one process can open a data directory at a time, and a running server does not see documents that another process writes to the same database.
- Postgres supports up to 2000 dimensions, the limit of pgvector's HNSW index.

### Long text and ONNX models

Documents are split into chunks of 120 words with 20 words of overlap, while the bundled models read 32 tokens, title included. Instead of shrinking chunks to fit, the ONNX wrappers read each chunk in windows:

- The embedder averages the window vectors, weighted by token count. A chunk still has one vector, but it is less specific than one per window would be.
- The reranker scores overlapping windows, each with its share of the sequence, and takes the best. A query is limited to half of the sequence (15 tokens for the bundled models).

The cost is several model rows per chunk. `--max-seq-len` must match the length the model was exported with, which is checked when it loads.

### MCP transports

The server and client speak MCP `2025-03-26`. The client disconnects from servers that select another version.

- **Browser access:** `/mcp` only accepts browser requests from loopback origins (`localhost`, `127.0.0.1`, `[::1]`, any port); others get 403. When bound to a loopback address it also requires a loopback `Host`, which stops DNS rebinding. There is no authentication, so put a proxy that adds it in front before binding to another address. A proxy that connects over loopback must send a loopback `Host`.
- **Sessions:** `initialize` returns an `Mcp-Session-Id` header that every later request must send. A missing ID gets 400; an unknown, ended or expired one gets 404, and the client must initialize again. Sessions expire after an hour without use, and at most 1024 are kept, dropping the least recently used.
- **Limits:** 4 MiB per stdio message, 2 MiB per HTTP request, 64 messages per JSON-RPC batch. The client reads at most 16 MiB per HTTP response.
- `GET /healthz` needs no session.

### Limits

- A document can have up to 1024 chunks (102,420 words). Longer ones are rejected; split them first.
- `top_k` can be up to 256.
- `rrf_k` comes from `--fusion-config` unless a query sets it.
- `eval` ranks distinct documents by their best chunk. It searches at most 256 chunks per query, so it can find fewer than `k` documents when a few long ones dominate.
