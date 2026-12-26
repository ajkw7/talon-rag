use std::collections::HashSet;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalQuery {
    pub query: String,
    pub relevant_doc_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub query_count: usize,
    pub k: usize,
    pub recall_at_k: f64,
    pub mrr_at_k: f64,
    pub ndcg_at_k: f64,
}

pub fn recall_at_k(retrieved: &[String], relevant: &HashSet<String>, k: usize) -> f64 {
    if k == 0 || relevant.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    let mut seen = HashSet::new();
    for doc_id in retrieved.iter().take(k) {
        if seen.insert(doc_id) && relevant.contains(doc_id) {
            hits += 1;
        }
    }
    (hits as f64) / (relevant.len() as f64)
}

pub fn mrr_at_k(retrieved: &[String], relevant: &HashSet<String>, k: usize) -> f64 {
    if k == 0 || relevant.is_empty() {
        return 0.0;
    }
    for (idx, doc_id) in retrieved.iter().take(k).enumerate() {
        if relevant.contains(doc_id) {
            return 1.0 / ((idx as f64) + 1.0);
        }
    }
    0.0
}

pub fn ndcg_at_k(retrieved: &[String], relevant: &HashSet<String>, k: usize) -> f64 {
    if k == 0 || relevant.is_empty() {
        return 0.0;
    }
    let mut dcg = 0.0f64;
    let mut seen = HashSet::new();
    for (idx, doc_id) in retrieved.iter().take(k).enumerate() {
        if seen.insert(doc_id) && relevant.contains(doc_id) {
            dcg += 1.0 / ((idx as f64) + 2.0).log2();
        }
    }
    let ideal_hits = relevant.len().min(k);
    let mut idcg = 0.0f64;
    for idx in 0..ideal_hits {
        idcg += 1.0 / ((idx as f64) + 2.0).log2();
    }
    if idcg <= f64::EPSILON {
        0.0
    } else {
        dcg / idcg
    }
}

/// Average the metrics over queries. Each row is `(retrieved, relevant)` document ids, with the
/// retrieved ids unique and in rank order.
pub fn evaluate_retrieval(results: &[(Vec<String>, Vec<String>)], k: usize) -> EvalSummary {
    if results.is_empty() {
        return EvalSummary {
            query_count: 0,
            k,
            recall_at_k: 0.0,
            mrr_at_k: 0.0,
            ndcg_at_k: 0.0,
        };
    }
    let mut sum_recall = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_ndcg = 0.0;
    for (retrieved, relevant_vec) in results {
        let relevant: HashSet<String> = relevant_vec.iter().cloned().collect();
        sum_recall += recall_at_k(retrieved, &relevant, k);
        sum_mrr += mrr_at_k(retrieved, &relevant, k);
        sum_ndcg += ndcg_at_k(retrieved, &relevant, k);
    }
    let n = results.len() as f64;
    EvalSummary {
        query_count: results.len(),
        k,
        recall_at_k: sum_recall / n,
        mrr_at_k: sum_mrr / n,
        ndcg_at_k: sum_ndcg / n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_compute_expected_values() {
        let relevant: HashSet<String> = ["d1", "d3"].into_iter().map(String::from).collect();
        let retrieved = vec!["d2".into(), "d1".into(), "d4".into(), "d3".into()];
        assert!((recall_at_k(&retrieved, &relevant, 2) - 0.5).abs() < 1e-9);
        assert!((mrr_at_k(&retrieved, &relevant, 4) - 0.5).abs() < 1e-9);
        let ndcg = ndcg_at_k(&retrieved, &relevant, 4);
        assert!(ndcg > 0.6 && ndcg < 0.7);
    }
}
