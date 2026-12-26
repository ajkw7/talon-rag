use std::collections::HashMap;
use std::path::Path;

use talon_core::{Result, TalonError};

pub const MAX_SEQ_LEN: usize = 512;
pub const PAD_TOKEN_ID: i64 = 0;
pub const UNK_TOKEN_ID: i64 = 1;
pub const SEP_TOKEN_ID: i64 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedText {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPair {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
}

/// Word-level vocabulary tokenizer aligned with `ml/pytorch/model.py`.
#[derive(Debug, Clone)]
pub struct VocabTokenizer {
    vocab: HashMap<String, i64>,
    max_seq_len: usize,
}

impl VocabTokenizer {
    pub fn from_map(vocab: HashMap<String, i64>, max_seq_len: usize) -> Result<Self> {
        if max_seq_len == 0 || max_seq_len > MAX_SEQ_LEN {
            return Err(TalonError::InvalidInput(format!(
                "max_seq_len must be in 1..={MAX_SEQ_LEN}"
            )));
        }
        if vocab.is_empty() {
            return Err(TalonError::InvalidInput("vocab cannot be empty".into()));
        }
        Ok(Self { vocab, max_seq_len })
    }

    pub fn from_json_file(path: &Path, max_seq_len: usize) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let vocab: HashMap<String, i64> = serde_json::from_str(&raw)?;
        Self::from_map(vocab, max_seq_len)
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn tokenize_ids(&self, text: &str, limit: usize) -> Vec<i64> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .take(limit)
            .map(|t| {
                let key = t.to_lowercase();
                self.vocab.get(&key).copied().unwrap_or(UNK_TOKEN_ID)
            })
            .collect()
    }

    pub fn encode(&self, text: &str) -> EncodedText {
        let mut ids = self.tokenize_ids(text, self.max_seq_len);
        let real_len = ids.len();
        ids.resize(self.max_seq_len, PAD_TOKEN_ID);
        let mut mask = vec![0i64; self.max_seq_len];
        for slot in mask.iter_mut().take(real_len) {
            *slot = 1;
        }
        EncodedText {
            input_ids: ids,
            attention_mask: mask,
        }
    }

    pub fn encode_pair(&self, query: &str, passage: &str) -> EncodedPair {
        let budget = self.max_seq_len.saturating_sub(1);
        let q_budget = budget / 2;
        let p_budget = budget - q_budget;

        let mut ids = self.tokenize_ids(query, q_budget);
        ids.push(SEP_TOKEN_ID);
        ids.extend(self.tokenize_ids(passage, p_budget));

        let real_len = ids.len().min(self.max_seq_len);
        ids.truncate(self.max_seq_len);
        ids.resize(self.max_seq_len, PAD_TOKEN_ID);

        let mut mask = vec![0i64; self.max_seq_len];
        for slot in mask.iter_mut().take(real_len) {
            *slot = 1;
        }
        EncodedPair {
            input_ids: ids,
            attention_mask: mask,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_pair_respect_bounds() {
        let mut vocab = HashMap::new();
        vocab.insert("[pad]".into(), PAD_TOKEN_ID);
        vocab.insert("[unk]".into(), UNK_TOKEN_ID);
        vocab.insert("[sep]".into(), SEP_TOKEN_ID);
        vocab.insert("rust".into(), 3);
        vocab.insert("search".into(), 4);

        let tok = VocabTokenizer::from_map(vocab, 6).unwrap_or_else(|_| VocabTokenizer {
            vocab: HashMap::new(),
            max_seq_len: 6,
        });
        let enc = tok.encode("Rust unknown");
        assert_eq!(enc.input_ids, vec![3, UNK_TOKEN_ID, 0, 0, 0, 0]);
        assert_eq!(enc.attention_mask, vec![1, 1, 0, 0, 0, 0]);

        let pair = tok.encode_pair("rust", "search");
        assert_eq!(pair.input_ids, vec![3, SEP_TOKEN_ID, 4, 0, 0, 0]);
        assert_eq!(pair.attention_mask, vec![1, 1, 1, 0, 0, 0]);
    }
}
