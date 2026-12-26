use std::collections::HashMap;
use std::path::Path;

use talon_core::{Result, TalonError};

use crate::hash_embedder::fnv1a_hash;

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

    /// Stable hash of the vocabulary, for detecting a changed tokenizer.
    pub fn vocab_hash(&self) -> u64 {
        let mut entries: Vec<_> = self.vocab.iter().collect();
        entries.sort();
        let mut bytes = Vec::new();
        for (token, id) in entries {
            bytes.extend_from_slice(token.as_bytes());
            bytes.push(0);
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        fnv1a_hash(&bytes)
    }

    /// Pad `ids` to `max_seq_len` and build the matching attention mask.
    fn pad(&self, mut ids: Vec<i64>) -> (Vec<i64>, Vec<i64>) {
        ids.truncate(self.max_seq_len);
        let mut mask = vec![1i64; ids.len()];
        mask.resize(self.max_seq_len, 0);
        ids.resize(self.max_seq_len, PAD_TOKEN_ID);
        (ids, mask)
    }

    fn pad_text(&self, ids: Vec<i64>) -> EncodedText {
        let (input_ids, attention_mask) = self.pad(ids);
        EncodedText {
            input_ids,
            attention_mask,
        }
    }

    fn pad_pair(&self, query_ids: &[i64], passage_ids: &[i64]) -> EncodedPair {
        let mut ids = query_ids.to_vec();
        ids.push(SEP_TOKEN_ID);
        ids.extend_from_slice(passage_ids);
        let (input_ids, attention_mask) = self.pad(ids);
        EncodedPair {
            input_ids,
            attention_mask,
        }
    }

    /// Token budgets for the query and the passage of a pair, leaving one slot for the separator.
    fn pair_budgets(&self) -> (usize, usize) {
        let budget = self.max_seq_len.saturating_sub(1);
        let q_budget = budget / 2;
        (q_budget, budget - q_budget)
    }

    /// Encode the first `max_seq_len` tokens of `text`.
    pub fn encode(&self, text: &str) -> EncodedText {
        self.pad_text(self.tokenize_ids(text, self.max_seq_len))
    }

    /// Encode all of `text` as consecutive windows of `max_seq_len` tokens (always at least one).
    pub fn encode_windows(&self, text: &str) -> Vec<EncodedText> {
        let ids = self.tokenize_ids(text, usize::MAX);
        if ids.is_empty() {
            return vec![self.pad_text(ids)];
        }
        ids.chunks(self.max_seq_len)
            .map(|window| self.pad_text(window.to_vec()))
            .collect()
    }

    /// Encode a query with the start of a passage; tokens beyond either budget are dropped.
    pub fn encode_pair(&self, query: &str, passage: &str) -> EncodedPair {
        let (q_budget, p_budget) = self.pair_budgets();
        self.pad_pair(
            &self.tokenize_ids(query, q_budget),
            &self.tokenize_ids(passage, p_budget),
        )
    }

    /// Encode a query with all of a passage, as one pair per passage window (always at least one).
    ///
    /// Windows overlap by a quarter, and the last one is aligned to the end of the passage so that
    /// it is never a short fragment. The query is still limited to its half of the sequence.
    pub fn encode_pair_windows(&self, query: &str, passage: &str) -> Vec<EncodedPair> {
        let (q_budget, p_budget) = self.pair_budgets();
        let query_ids = self.tokenize_ids(query, q_budget);
        let passage_ids = self.tokenize_ids(passage, usize::MAX);
        let window = p_budget.max(1);
        let stride = window - window / 4;
        let last_start = passage_ids.len().saturating_sub(window);

        let mut pairs = Vec::with_capacity(last_start.div_ceil(stride) + 1);
        let mut start = 0usize;
        loop {
            let end = (start + window).min(passage_ids.len());
            pairs.push(self.pad_pair(&query_ids, &passage_ids[start..end]));
            if start == last_start {
                return pairs;
            }
            start = (start + stride).min(last_start);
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

    #[test]
    fn windows_cover_every_token() -> Result<()> {
        // Token `tN` has id N, so ids can be compared with positions.
        let vocab = (3..60).map(|i| (format!("t{i}"), i)).collect();
        let tok = VocabTokenizer::from_map(vocab, 9)?;
        // Hyphens split tokens, so whitespace words undercount what the model receives.
        let text = (3..60)
            .map(|i| format!("t{i}"))
            .collect::<Vec<_>>()
            .join("-");
        let expected: Vec<i64> = (3..60).collect();

        let seen: Vec<i64> = tok
            .encode_windows(&text)
            .into_iter()
            .flat_map(|w| w.input_ids)
            .filter(|id| *id != PAD_TOKEN_ID)
            .collect();
        assert_eq!(seen, expected);

        let pairs = tok.encode_pair_windows("t3 t4", &text);
        assert_eq!(pairs[0], tok.encode_pair("t3 t4", &text));
        let mut covered = std::collections::BTreeSet::new();
        for pair in &pairs {
            assert_eq!(pair.input_ids.len(), 9);
            assert_eq!(pair.input_ids[..3], [3, 4, SEP_TOKEN_ID]);
            // Every window, including the last, uses its full four-token budget.
            assert_eq!(pair.attention_mask.iter().sum::<i64>(), 7);
            covered.extend(pair.input_ids[3..7].iter().copied());
        }
        assert_eq!(covered.into_iter().collect::<Vec<_>>(), expected);

        assert_eq!(tok.encode_windows(""), vec![tok.encode("")]);
        assert_eq!(
            tok.encode_pair_windows("t3", ""),
            vec![tok.encode_pair("t3", "")]
        );
        Ok(())
    }
}
