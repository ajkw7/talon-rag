pub mod chunker;
pub mod error;
pub mod fusion;
pub mod metrics;
pub mod types;

pub use chunker::chunk_document;
pub use error::{Result, TalonError};
pub use fusion::{FusionWeights, fuse_linear, fuse_rrf};
pub use metrics::{EvalQuery, EvalSummary, evaluate_retrieval, mrr_at_k, ndcg_at_k, recall_at_k};
pub use types::{
    Chunk, ChunkConfig, Document, HybridMode, IndexStats, MAX_CHUNKS_PER_DOC, MAX_TOP_K,
    ScoreBreakdown, SearchHit, SearchQuery,
};
