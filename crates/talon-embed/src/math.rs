use talon_core::{Result, TalonError};

/// Compute the dot product of two equal-length vectors.
pub fn dot_product(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(TalonError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(TalonError::InvalidInput(
                "vector contains non-finite value".into(),
            ));
        }
        sum += x * y;
    }
    Ok(sum)
}

/// Normalize a vector in place to unit L2 length (leaves near-zero vectors unchanged).
pub fn l2_normalize(vec: &mut [f32]) -> Result<()> {
    let mut norm_sq = 0.0f32;
    for x in vec.iter() {
        if !x.is_finite() {
            return Err(TalonError::InvalidInput(
                "vector contains non-finite value".into(),
            ));
        }
        norm_sq += x * x;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
    Ok(())
}

/// Cosine similarity between two equal-length vectors, returning 0.0 for zero-norm inputs.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(TalonError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(TalonError::InvalidInput(
                "vector contains non-finite value".into(),
            ));
        }
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        Ok(0.0)
    } else {
        Ok((dot / denom).clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_and_normalize_behave_cleanly() {
        let mut v = vec![3.0, 4.0];
        assert!(l2_normalize(&mut v).is_ok());
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        let sim = cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap_or(-1.0);
        assert!(sim.abs() < 1e-6);
        assert!(cosine_similarity(&[1.0], &[1.0, 2.0]).is_err());
    }
}
