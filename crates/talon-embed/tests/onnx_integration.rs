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

#[test]
fn text_beyond_the_sequence_length_affects_embeddings_and_rerank_scores() -> Result<()> {
    let dir = fixtures_dir();
    let tok = VocabTokenizer::from_json_file(&dir.join("vocab.json"), 32)?;
    let embedder = OnnxEmbedder::load(&dir.join("bi_encoder.onnx"), tok.clone(), 32)?;
    let reranker = OnnxReranker::load(&dir.join("cross_encoder.onnx"), tok)?;

    // Both passages share their first 60 tokens, almost twice the model's whole sequence.
    let head =
        "baking sourdough bread with high hydration flour gardening tomatoes in raised beds "
            .repeat(5);
    let relevant = format!("{head} tantivy bm25 lexical search combined with pgvector hnsw");
    let unrelated = format!("{head} astronomy telescope alignment for lunar craters");
    let query = "hybrid retrieval bm25 vector";

    let vectors = embedder.embed_batch(&[query, &relevant, &unrelated])?;
    let similarity = |i: usize| talon_embed::cosine_similarity(&vectors[0], &vectors[i]);
    assert!(similarity(1)? > similarity(2)? + 0.01);

    let scores = reranker.score_batch(query, &[&relevant, &unrelated])?;
    assert!(scores[0] > scores[1] + 0.01, "{scores:?}");
    Ok(())
}

#[test]
fn fixed_sequence_length_mismatch_is_rejected_at_load() -> Result<()> {
    let dir = fixtures_dir();
    let tok = VocabTokenizer::from_json_file(&dir.join("vocab.json"), 64)?;
    for message in [
        OnnxEmbedder::load(&dir.join("bi_encoder.onnx"), tok.clone(), 32).err(),
        OnnxReranker::load(&dir.join("cross_encoder.onnx"), tok).err(),
    ]
    .map(|e| e.map(|e| e.to_string()).unwrap_or_default())
    {
        assert!(message.contains("sequence length of 32"), "{message}");
    }
    Ok(())
}
