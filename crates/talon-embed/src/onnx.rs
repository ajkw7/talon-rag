use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ndarray::Array2;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use talon_core::{Result, TalonError};

use crate::hash_embedder::fnv1a_hash;
use crate::math::l2_normalize;
use crate::tokenizer::{EncodedPair, EncodedText, VocabTokenizer};
use crate::traits::{Embedder, Reranker};

const MAX_BATCH_SIZE: usize = 256;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn ort_environment() -> Result<&'static Environment> {
    let entry = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("talon-rag")
            .build()
            .map_err(|e| format!("ort environment init failed: {e}"))
    });
    entry.as_ref().map_err(|e| TalonError::Inference(e.clone()))
}

fn load_session(model_path: &Path) -> Result<Session> {
    let env = ort_environment()?;
    let mut builder = Session::builder(env)
        .map_err(|e| TalonError::Inference(format!("ort builder failed: {e}")))?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| TalonError::Inference(format!("failed to load onnx model: {e}")))
}

/// Reject a sequence length the model was not exported for, instead of failing on first use.
fn check_seq_len(session: &Session, tokenizer: &VocabTokenizer) -> Result<()> {
    let configured = tokenizer.max_seq_len();
    for input in session.inputs() {
        let fixed = input
            .dtype()
            .tensor_shape()
            .and_then(|shape| shape.get(1).copied())
            .and_then(|len| usize::try_from(len).ok())
            .filter(|len| *len > 0);
        if let Some(len) = fixed
            && len != configured
        {
            return Err(TalonError::InvalidInput(format!(
                "onnx model input '{}' has a fixed sequence length of {len}, but max_seq_len is \
                 {configured}",
                input.name()
            )));
        }
    }
    Ok(())
}

fn lock_session(session: &Mutex<Session>) -> Result<std::sync::MutexGuard<'_, Session>> {
    session
        .lock()
        .map_err(|_| TalonError::Inference("onnx session lock poisoned".into()))
}

fn pack_batch_i64(rows: &[Vec<i64>], seq_len: usize) -> Result<Array2<i64>> {
    let batch = rows.len();
    let mut flat = Vec::with_capacity(batch * seq_len);
    for row in rows {
        if row.len() != seq_len {
            return Err(TalonError::DimensionMismatch {
                expected: seq_len,
                actual: row.len(),
            });
        }
        flat.extend_from_slice(row);
    }
    Array2::from_shape_vec((batch, seq_len), flat)
        .map_err(|e| TalonError::Inference(format!("ndarray shape error: {e}")))
}

/// ONNX Runtime (`ort`) bi-encoder embedding model.
///
/// Text longer than the model's sequence length is embedded in consecutive windows, whose vectors
/// are averaged by token count and normalized again, so every token contributes.
pub struct OnnxEmbedder {
    session: Mutex<Session>,
    tokenizer: VocabTokenizer,
    dim: usize,
    fingerprint: String,
}

impl OnnxEmbedder {
    pub fn load(model_path: &Path, tokenizer: VocabTokenizer, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(TalonError::InvalidInput("embedding dim must be > 0".into()));
        }
        let session = load_session(model_path)?;
        check_seq_len(&session, &tokenizer)?;
        let fingerprint = format!(
            "onnx-v1:dim{dim}:seq{}:model={:016x}:vocab={:016x}",
            tokenizer.max_seq_len(),
            fnv1a_hash(&std::fs::read(model_path)?),
            tokenizer.vocab_hash()
        );
        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            dim,
            fingerprint,
        })
    }

    fn run_batch(&self, windows: &[EncodedText]) -> Result<Vec<Vec<f32>>> {
        let seq_len = self.tokenizer.max_seq_len();
        let mut ids_rows = Vec::with_capacity(windows.len());
        let mut mask_rows = Vec::with_capacity(windows.len());
        for window in windows {
            ids_rows.push(window.input_ids.clone());
            mask_rows.push(window.attention_mask.clone());
        }

        let ids_arr = pack_batch_i64(&ids_rows, seq_len)?;
        let mask_arr = pack_batch_i64(&mask_rows, seq_len)?;
        let ids_tensor = TensorRef::from_array_view(&ids_arr)
            .map_err(|e| TalonError::Inference(format!("input_ids tensor error: {e}")))?;
        let mask_tensor = TensorRef::from_array_view(&mask_arr)
            .map_err(|e| TalonError::Inference(format!("attention_mask tensor error: {e}")))?;

        let mut session = lock_session(&self.session)?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ])
            .map_err(|e| TalonError::Inference(format!("ort embed inference failed: {e}")))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| TalonError::Inference(format!("ort output extract failed: {e}")))?;
        if shape.len() != 2 {
            return Err(TalonError::Inference(format!(
                "expected 2D embedding output, got shape {shape:?}"
            )));
        }
        let out_batch = shape[0] as usize;
        let out_dim = shape[1] as usize;
        if out_batch != windows.len() || out_dim != self.dim {
            return Err(TalonError::DimensionMismatch {
                expected: windows.len() * self.dim,
                actual: out_batch * out_dim,
            });
        }

        let mut results = Vec::with_capacity(out_batch);
        for i in 0..out_batch {
            let start = i * out_dim;
            let mut row = data[start..start + out_dim].to_vec();
            l2_normalize(&mut row)?;
            results.push(row);
        }
        Ok(results)
    }
}

impl Embedder for OnnxEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut windows = Vec::with_capacity(texts.len());
        let mut owners = Vec::with_capacity(texts.len());
        for (owner, text) in texts.iter().enumerate() {
            for window in self.tokenizer.encode_windows(text) {
                windows.push(window);
                owners.push(owner);
            }
        }

        let mut pooled = vec![vec![0.0f32; self.dim]; texts.len()];
        for (batch, batch_owners) in windows
            .chunks(MAX_BATCH_SIZE)
            .zip(owners.chunks(MAX_BATCH_SIZE))
        {
            for ((window, owner), vector) in
                batch.iter().zip(batch_owners).zip(self.run_batch(batch)?)
            {
                let tokens = window.attention_mask.iter().sum::<i64>().max(1) as f32;
                for (sum, value) in pooled[*owner].iter_mut().zip(vector) {
                    *sum += value * tokens;
                }
            }
        }
        for vector in &mut pooled {
            l2_normalize(vector)?;
        }
        Ok(pooled)
    }

    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }
}

/// ONNX Runtime (`ort`) cross-encoder reranker model.
///
/// A passage longer than its share of the sequence is scored in overlapping windows, and its score
/// is that of the best window, so a match is found wherever it is in the passage.
pub struct OnnxReranker {
    session: Mutex<Session>,
    tokenizer: VocabTokenizer,
}

impl OnnxReranker {
    pub fn load(model_path: &Path, tokenizer: VocabTokenizer) -> Result<Self> {
        if tokenizer.max_seq_len() < 3 {
            return Err(TalonError::InvalidInput(
                "reranking needs max_seq_len >= 3 (query, separator, passage)".into(),
            ));
        }
        let session = load_session(model_path)?;
        check_seq_len(&session, &tokenizer)?;
        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
        })
    }

    fn run_batch(&self, pairs: &[EncodedPair]) -> Result<Vec<f32>> {
        let seq_len = self.tokenizer.max_seq_len();
        let mut ids_rows = Vec::with_capacity(pairs.len());
        let mut mask_rows = Vec::with_capacity(pairs.len());
        for pair in pairs {
            ids_rows.push(pair.input_ids.clone());
            mask_rows.push(pair.attention_mask.clone());
        }

        let ids_arr = pack_batch_i64(&ids_rows, seq_len)?;
        let mask_arr = pack_batch_i64(&mask_rows, seq_len)?;
        let ids_tensor = TensorRef::from_array_view(&ids_arr)
            .map_err(|e| TalonError::Inference(format!("input_ids tensor error: {e}")))?;
        let mask_tensor = TensorRef::from_array_view(&mask_arr)
            .map_err(|e| TalonError::Inference(format!("attention_mask tensor error: {e}")))?;

        let mut session = lock_session(&self.session)?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ])
            .map_err(|e| TalonError::Inference(format!("ort rerank inference failed: {e}")))?;

        let (_shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| TalonError::Inference(format!("ort rerank output error: {e}")))?;
        if data.len() != pairs.len() {
            return Err(TalonError::DimensionMismatch {
                expected: pairs.len(),
                actual: data.len(),
            });
        }
        let mut scores = Vec::with_capacity(data.len());
        for s in data {
            if !s.is_finite() {
                return Err(TalonError::Inference(
                    "reranker returned non-finite score".into(),
                ));
            }
            scores.push(*s);
        }
        Ok(scores)
    }
}

impl Reranker for OnnxReranker {
    fn score_batch(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
        if passages.is_empty() {
            return Ok(Vec::new());
        }
        let mut pairs = Vec::with_capacity(passages.len());
        let mut owners = Vec::with_capacity(passages.len());
        for (owner, passage) in passages.iter().enumerate() {
            for pair in self.tokenizer.encode_pair_windows(query, passage) {
                pairs.push(pair);
                owners.push(owner);
            }
        }

        let mut best = vec![f32::NEG_INFINITY; passages.len()];
        for (batch, batch_owners) in pairs
            .chunks(MAX_BATCH_SIZE)
            .zip(owners.chunks(MAX_BATCH_SIZE))
        {
            for (owner, score) in batch_owners.iter().zip(self.run_batch(batch)?) {
                best[*owner] = best[*owner].max(score);
            }
        }
        Ok(best)
    }
}

/// ONNX Runtime (`ort`) wrapper for the JAX-trained Matryoshka linear projection.
pub struct OnnxProjection {
    session: Mutex<Session>,
    in_dim: usize,
    out_dim: usize,
}

impl OnnxProjection {
    pub fn load(model_path: &Path, in_dim: usize, out_dim: usize) -> Result<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(TalonError::InvalidInput(
                "projection dimensions must be > 0".into(),
            ));
        }
        let session = load_session(model_path)?;
        Ok(Self {
            session: Mutex::new(session),
            in_dim,
            out_dim,
        })
    }

    pub fn project_batch(&self, vectors: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }
        let mut flat = Vec::with_capacity(vectors.len() * self.in_dim);
        for v in vectors {
            if v.len() != self.in_dim {
                return Err(TalonError::DimensionMismatch {
                    expected: self.in_dim,
                    actual: v.len(),
                });
            }
            flat.extend_from_slice(v);
        }
        let input_arr = Array2::from_shape_vec((vectors.len(), self.in_dim), flat)
            .map_err(|e| TalonError::Inference(format!("ndarray shape error: {e}")))?;
        let tensor = TensorRef::from_array_view(&input_arr)
            .map_err(|e| TalonError::Inference(format!("projection input error: {e}")))?;

        let mut session = lock_session(&self.session)?;
        let outputs = session
            .run(ort::inputs!["input_embeddings" => tensor])
            .map_err(|e| TalonError::Inference(format!("ort projection failed: {e}")))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| TalonError::Inference(format!("ort projection output error: {e}")))?;
        if shape.len() != 2
            || shape[0] as usize != vectors.len()
            || shape[1] as usize != self.out_dim
        {
            return Err(TalonError::DimensionMismatch {
                expected: vectors.len() * self.out_dim,
                actual: data.len(),
            });
        }

        let mut out = Vec::with_capacity(vectors.len());
        for i in 0..vectors.len() {
            let start = i * self.out_dim;
            let mut row = data[start..start + self.out_dim].to_vec();
            l2_normalize(&mut row)?;
            out.push(row);
        }
        Ok(out)
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }
}
