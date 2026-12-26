use talon_core::Result;

pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Identifies the vector space. Vectors are only comparable when their fingerprints match, so
    /// stores persist it to detect a changed model.
    fn fingerprint(&self) -> String {
        format!("unnamed:dim{}", self.dim())
    }

    fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[text])?;
        batch.pop().ok_or_else(|| {
            talon_core::TalonError::Inference("embedder returned empty batch".into())
        })
    }
}

pub trait Reranker: Send + Sync {
    fn score_batch(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>>;
}
