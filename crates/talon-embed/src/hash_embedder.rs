use std::collections::HashSet;

use talon_core::{Result, TalonError};

use crate::math::l2_normalize;
use crate::traits::{Embedder, Reranker};

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// 64-bit FNV-1a hash, stable across platforms and releases.
pub fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn tokenize_lower(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Deterministic hashed bag-of-features embedder for offline testing and fallback mode.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 || dim > 4096 {
            return Err(TalonError::InvalidInput(
                "HashEmbedder dim must be in 1..=4096".into(),
            ));
        }
        Ok(Self { dim })
    }

    fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let mut vec = vec![0.0f32; self.dim];
        let tokens = tokenize_lower(text);
        for (i, token) in tokens.iter().enumerate() {
            let h = fnv1a_hash(token.as_bytes());
            let idx = (h as usize) % self.dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign;

            if i + 1 < tokens.len() {
                let bigram = format!("{} {}", token, tokens[i + 1]);
                let bh = fnv1a_hash(bigram.as_bytes());
                let bidx = (bh as usize) % self.dim;
                let bsign = if (bh >> 63) == 0 { 0.5 } else { -0.5 };
                vec[bidx] += bsign;
            }
        }
        l2_normalize(&mut vec)?;
        Ok(vec)
    }
}

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.embed_single(text)?);
        }
        Ok(out)
    }

    fn fingerprint(&self) -> String {
        format!("hash-v1:dim{}", self.dim)
    }
}

/// Lightweight lexical overlap reranker used when no cross-encoder ONNX model is configured.
#[derive(Debug, Default, Clone, Copy)]
pub struct OverlapReranker;

impl Reranker for OverlapReranker {
    fn score_batch(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
        let q_tokens: HashSet<String> = tokenize_lower(query).into_iter().collect();
        let q_lower = query.to_lowercase();
        let mut scores = Vec::with_capacity(passages.len());
        for passage in passages {
            if q_tokens.is_empty() {
                scores.push(0.0);
                continue;
            }
            let p_tokens: HashSet<String> = tokenize_lower(passage).into_iter().collect();
            let overlap = q_tokens.intersection(&p_tokens).count() as f32;
            let coverage = overlap / (q_tokens.len() as f32);
            let phrase_boost = if passage.to_lowercase().contains(&q_lower) {
                0.25
            } else {
                0.0
            };
            scores.push(coverage + phrase_boost);
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::cosine_similarity;

    #[test]
    fn hash_embedder_ranks_related_text_closer() {
        let embedder = HashEmbedder::new(128).unwrap_or(HashEmbedder { dim: 128 });
        let q = embedder
            .embed_one("rust hybrid search tantivy")
            .unwrap_or_default();
        let rel = embedder
            .embed_one("hybrid search engine built with tantivy and pgvector")
            .unwrap_or_default();
        let unrl = embedder
            .embed_one("chocolate cake baking oven temperature")
            .unwrap_or_default();
        let s_rel = cosine_similarity(&q, &rel).unwrap_or(0.0);
        let s_unrl = cosine_similarity(&q, &unrl).unwrap_or(0.0);
        assert!(s_rel > s_unrl);
    }

    #[test]
    fn overlap_reranker_scores_matching_passage_higher() {
        let rr = OverlapReranker;
        let scores = rr
            .score_batch(
                "model context protocol",
                &[
                    "baking bread at home",
                    "model context protocol server and client",
                ],
            )
            .unwrap_or_default();
        assert_eq!(scores.len(), 2);
        assert!(scores[1] > scores[0]);
    }
}
