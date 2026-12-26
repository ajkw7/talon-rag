use std::path::PathBuf;

use talon_core::Result;
use talon_embed::{Embedder, OnnxEmbedder, OnnxProjection, OnnxReranker, Reranker, VocabTokenizer};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn ort_loads_pytorch_and_jax_exported_models() -> Result<()> {
    let dir = fixtures_dir();
    let vocab_path = dir.join("vocab.json");
    let bi_path = dir.join("bi_encoder.onnx");
    let ce_path = dir.join("cross_encoder.onnx");
    let proj_path = dir.join("projection.onnx");

    let tok = VocabTokenizer::from_json_file(&vocab_path, 32)?;

    let embedder = OnnxEmbedder::load(&bi_path, tok.clone(), 32)?;
    let embs =
        embedder.embed_batch(&["hybrid retrieval bm25 pgvector", "baking sourdough bread"])?;
    assert_eq!(embs.len(), 2);
    assert_eq!(embs[0].len(), 32);
    let norm_sq: f32 = embs[0].iter().map(|v| v * v).sum();
    assert!((norm_sq - 1.0).abs() < 1e-4);

    let reranker = OnnxReranker::load(&ce_path, tok)?;
    let scores = reranker.score_batch(
        "hybrid retrieval bm25 vector",
        &[
            "tantivy bm25 lexical search combined with pgvector hnsw",
            "baking sourdough bread with high hydration flour",
        ],
    )?;
    assert_eq!(scores.len(), 2);
    assert!(scores[0] > scores[1]);

    let projection = OnnxProjection::load(&proj_path, 32, 16)?;
    let projected = projection.project_batch(&embs)?;
    assert_eq!(projected.len(), 2);
    assert_eq!(projected[0].len(), 16);
    Ok(())
}
