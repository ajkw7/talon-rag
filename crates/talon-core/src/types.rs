use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, TalonError};

pub const MAX_TOP_K: usize = 256;
pub const MAX_CHUNKS_PER_DOC: usize = 1024;
pub const DEFAULT_RRF_K: f32 = 60.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    #[serde(default = "default_metadata")]
    pub metadata: Value,
}

fn default_metadata() -> Value {
    Value::Object(serde_json::Map::new())
}

impl Document {
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(TalonError::InvalidInput(
                "document id cannot be empty".into(),
            ));
        }
        if self.content.trim().is_empty() && self.title.trim().is_empty() {
            return Err(TalonError::InvalidInput(
                "document must have non-empty title or content".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub chunk_index: usize,
    pub title: String,
    pub body: String,
    #[serde(default = "default_metadata")]
    pub metadata: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkConfig {
    pub max_words: usize,
    pub overlap_words: usize,
    pub max_chunks_per_doc: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_words: 120,
            overlap_words: 20,
            max_chunks_per_doc: MAX_CHUNKS_PER_DOC,
        }
    }
}

impl ChunkConfig {
    pub fn validate(self) -> Result<()> {
        if self.max_words == 0 {
            return Err(TalonError::InvalidInput("max_words must be > 0".into()));
        }
        if self.overlap_words >= self.max_words {
            return Err(TalonError::InvalidInput(
                "overlap_words must be < max_words".into(),
            ));
        }
        if self.max_chunks_per_doc == 0 || self.max_chunks_per_doc > MAX_CHUNKS_PER_DOC {
            return Err(TalonError::InvalidInput(format!(
                "max_chunks_per_doc must be in 1..={MAX_CHUNKS_PER_DOC}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridMode {
    #[default]
    Rrf,
    LinearCalibrated,
    LexicalOnly,
    DenseOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchQuery {
    pub text: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub mode: HybridMode,
    #[serde(default)]
    pub rerank: bool,
    /// RRF constant for this query; `None` uses the engine's configured `FusionWeights::rrf_k`.
    #[serde(default)]
    pub rrf_k: Option<f32>,
}

fn default_top_k() -> usize {
    5
}

impl SearchQuery {
    pub fn new(text: impl Into<String>, top_k: usize) -> Self {
        Self {
            text: text.into(),
            top_k,
            mode: HybridMode::Rrf,
            rerank: false,
            rrf_k: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(TalonError::InvalidInput(
                "search query cannot be empty".into(),
            ));
        }
        if self.top_k == 0 || self.top_k > MAX_TOP_K {
            return Err(TalonError::InvalidInput(format!(
                "top_k must be in 1..={MAX_TOP_K}"
            )));
        }
        if self.rrf_k.is_some_and(|k| !k.is_finite() || k <= 0.0) {
            return Err(TalonError::InvalidInput(
                "rrf_k must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub bm25_score: Option<f32>,
    pub dense_score: Option<f32>,
    pub fused_score: f32,
    pub rerank_score: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub chunk_id: String,
    pub doc_id: String,
    pub title: String,
    pub body: String,
    pub metadata: Value,
    pub scores: ScoreBreakdown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStats {
    pub document_count: usize,
    pub chunk_count: usize,
    pub embedding_dim: usize,
    pub vector_backend: String,
}
