use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, TalonError};
use crate::types::{Chunk, DEFAULT_RRF_K, MAX_TOP_K, ScoreBreakdown, SearchHit};

/// Parameters for calibrated hybrid score fusion.
/// Directly matches the JSON schema exported by `ml/jax/train_fusion.py`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FusionWeights {
    pub bm25_weight: f32,
    pub dense_weight: f32,
    #[serde(default)]
    pub bias: f32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: f32,
}

fn default_temperature() -> f32 {
    1.0
}

fn default_rrf_k() -> f32 {
    DEFAULT_RRF_K
}

impl Default for FusionWeights {
    fn default() -> Self {
        Self {
            bm25_weight: 0.45,
            dense_weight: 0.55,
            bias: 0.0,
            temperature: 1.0,
            rrf_k: DEFAULT_RRF_K,
        }
    }
}

impl FusionWeights {
    pub fn validate(self) -> Result<()> {
        let all_finite = self.bm25_weight.is_finite()
            && self.dense_weight.is_finite()
            && self.bias.is_finite()
            && self.temperature.is_finite()
            && self.rrf_k.is_finite();
        if !all_finite {
            return Err(TalonError::InvalidInput(
                "fusion weights must all be finite".into(),
            ));
        }
        if self.temperature <= 0.0 {
            return Err(TalonError::InvalidInput(
                "fusion temperature must be > 0".into(),
            ));
        }
        if self.rrf_k <= 0.0 {
            return Err(TalonError::InvalidInput("fusion rrf_k must be > 0".into()));
        }
        Ok(())
    }
}

struct MergedCandidate {
    chunk: Chunk,
    bm25_score: Option<f32>,
    dense_score: Option<f32>,
    fused_score: f32,
}

fn validate_scores(items: &[(Chunk, f32)], label: &str) -> Result<()> {
    for (_, score) in items {
        if !score.is_finite() {
            return Err(TalonError::InvalidInput(format!(
                "{label} score must be finite, got {score}"
            )));
        }
    }
    Ok(())
}

fn validate_top_k(top_k: usize) -> Result<()> {
    if top_k == 0 || top_k > MAX_TOP_K {
        return Err(TalonError::InvalidInput(format!(
            "top_k must be in 1..={MAX_TOP_K}"
        )));
    }
    Ok(())
}

fn finalize_hits(mut merged: Vec<MergedCandidate>, top_k: usize) -> Vec<SearchHit> {
    merged.sort_by(|a, b| {
        b.fused_score
            .total_cmp(&a.fused_score)
            .then_with(|| a.chunk.chunk_id.cmp(&b.chunk.chunk_id))
    });
    merged.truncate(top_k);
    merged
        .into_iter()
        .map(|item| SearchHit {
            chunk_id: item.chunk.chunk_id,
            doc_id: item.chunk.doc_id,
            title: item.chunk.title,
            body: item.chunk.body,
            metadata: item.chunk.metadata,
            scores: ScoreBreakdown {
                bm25_score: item.bm25_score,
                dense_score: item.dense_score,
                fused_score: item.fused_score,
                rerank_score: None,
            },
        })
        .collect()
}

/// Reciprocal Rank Fusion over ranked lexical (BM25) and dense vector hits.
pub fn fuse_rrf(
    lexical: &[(Chunk, f32)],
    dense: &[(Chunk, f32)],
    k: f32,
    top_k: usize,
) -> Result<Vec<SearchHit>> {
    validate_top_k(top_k)?;
    if !k.is_finite() || k <= 0.0 {
        return Err(TalonError::InvalidInput(
            "rrf k must be finite and > 0".into(),
        ));
    }
    validate_scores(lexical, "lexical")?;
    validate_scores(dense, "dense")?;

    let mut by_id: HashMap<String, MergedCandidate> =
        HashMap::with_capacity(lexical.len() + dense.len());

    for (rank, (chunk, score)) in lexical.iter().enumerate() {
        let contrib = 1.0 / (k + (rank as f32) + 1.0);
        let entry = by_id
            .entry(chunk.chunk_id.clone())
            .or_insert_with(|| MergedCandidate {
                chunk: chunk.clone(),
                bm25_score: None,
                dense_score: None,
                fused_score: 0.0,
            });
        entry.bm25_score = Some(*score);
        entry.fused_score += contrib;
    }

    for (rank, (chunk, score)) in dense.iter().enumerate() {
        let contrib = 1.0 / (k + (rank as f32) + 1.0);
        let entry = by_id
            .entry(chunk.chunk_id.clone())
            .or_insert_with(|| MergedCandidate {
                chunk: chunk.clone(),
                bm25_score: None,
                dense_score: None,
                fused_score: 0.0,
            });
        entry.dense_score = Some(*score);
        entry.fused_score += contrib;
    }

    Ok(finalize_hits(by_id.into_values().collect(), top_k))
}

fn min_max_bounds(items: &[(Chunk, f32)]) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for (_, s) in items {
        if *s < min_v {
            min_v = *s;
        }
        if *s > max_v {
            max_v = *s;
        }
    }
    if min_v.is_finite() && max_v.is_finite() {
        (min_v, max_v)
    } else {
        (0.0, 0.0)
    }
}

fn normalize_score(score: f32, bounds: (f32, f32)) -> f32 {
    let span = bounds.1 - bounds.0;
    if span <= f32::EPSILON {
        1.0
    } else {
        ((score - bounds.0) / span).clamp(0.0, 1.0)
    }
}

/// Calibrated linear fusion over min-max normalized lexical and dense scores.
pub fn fuse_linear(
    lexical: &[(Chunk, f32)],
    dense: &[(Chunk, f32)],
    weights: FusionWeights,
    top_k: usize,
) -> Result<Vec<SearchHit>> {
    validate_top_k(top_k)?;
    weights.validate()?;
    validate_scores(lexical, "lexical")?;
    validate_scores(dense, "dense")?;

    let lex_bounds = min_max_bounds(lexical);
    let dense_bounds = min_max_bounds(dense);

    let mut by_id: HashMap<String, MergedCandidate> =
        HashMap::with_capacity(lexical.len() + dense.len());

    for (chunk, score) in lexical {
        let entry = by_id
            .entry(chunk.chunk_id.clone())
            .or_insert_with(|| MergedCandidate {
                chunk: chunk.clone(),
                bm25_score: None,
                dense_score: None,
                fused_score: 0.0,
            });
        entry.bm25_score = Some(*score);
    }

    for (chunk, score) in dense {
        let entry = by_id
            .entry(chunk.chunk_id.clone())
            .or_insert_with(|| MergedCandidate {
                chunk: chunk.clone(),
                bm25_score: None,
                dense_score: None,
                fused_score: 0.0,
            });
        entry.dense_score = Some(*score);
    }

    for candidate in by_id.values_mut() {
        let bm25_norm = candidate
            .bm25_score
            .map_or(0.0, |s| normalize_score(s, lex_bounds));
        let dense_norm = candidate
            .dense_score
            .map_or(0.0, |s| normalize_score(s, dense_bounds));
        let raw =
            weights.bm25_weight * bm25_norm + weights.dense_weight * dense_norm + weights.bias;
        candidate.fused_score = raw / weights.temperature;
    }

    Ok(finalize_hits(by_id.into_values().collect(), top_k))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_chunk(id: &str) -> Chunk {
        Chunk {
            chunk_id: id.into(),
            doc_id: id.into(),
            chunk_index: 0,
            title: id.into(),
            body: format!("body {id}"),
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn rrf_prefers_document_in_both_lists() {
        let lexical = vec![(mk_chunk("a"), 4.2), (mk_chunk("b"), 2.1)];
        let dense = vec![(mk_chunk("b"), 0.91), (mk_chunk("c"), 0.80)];
        let hits = fuse_rrf(&lexical, &dense, 60.0, 3).unwrap_or_default();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].chunk_id, "b");
        assert!(hits[0].scores.bm25_score.is_some());
        assert!(hits[0].scores.dense_score.is_some());
    }

    #[test]
    fn linear_fusion_respects_weights() {
        let lexical = vec![(mk_chunk("lex"), 10.0), (mk_chunk("den"), 1.0)];
        let dense = vec![(mk_chunk("den"), 0.95), (mk_chunk("lex"), 0.1)];
        let w_dense = FusionWeights {
            bm25_weight: 0.1,
            dense_weight: 0.9,
            bias: 0.0,
            temperature: 1.0,
            rrf_k: 60.0,
        };
        let hits = fuse_linear(&lexical, &dense, w_dense, 2).unwrap_or_default();
        assert_eq!(hits[0].chunk_id, "den");
    }

    #[test]
    fn fusion_rejects_nan_scores() {
        let lexical = vec![(mk_chunk("a"), f32::NAN)];
        assert!(fuse_rrf(&lexical, &[], 60.0, 5).is_err());
        assert!(fuse_linear(&lexical, &[], FusionWeights::default(), 5).is_err());
    }
}
