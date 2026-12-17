use super::Record;
use crate::{Matrix, Result, csr::CsrMatrix};

/// Project feature names into a fixed number of columns without a vocabulary.
pub struct FeatureHasher(pub usize);

impl FeatureHasher {
    /// Return the column and sign of a unit-valued UTF-8 feature.
    pub fn signed_hash(&self, key: &str) -> Result<(usize, f64)> {
        self.hash_bytes(key.as_bytes(), true)
    }

    /// Hash raw bytes as supplied. Switching off sign alternation keeps the
    /// same column and applies a multiplier of one, even to negative inputs.
    pub fn hash_bytes(&self, mut key: &[u8], alternate_sign: bool) -> Result<(usize, f64)> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let hash = murmur3::murmur3_32(&mut key, 0).expect("in-memory byte slice") as i32;
        let sign = if alternate_sign && hash < 0 { -1. } else { 1. };
        Ok((hash.unsigned_abs() as usize % self.0, sign))
    }

    pub fn transform(&self, rows: &[Record]) -> Result<Matrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut x = Matrix::zeros((rows.len(), self.0));
        for (i, row) in rows.iter().enumerate() {
            for (key, &value) in row {
                let (j, sign) = self.signed_hash(key)?;
                x[[i, j]] += value * sign;
            }
        }
        Ok(x)
    }

    pub fn transform_sparse(&self, rows: &[Record]) -> Result<CsrMatrix> {
        self.transform_pairs(
            rows.iter().map(|row| row.iter().map(|(k, &v)| (k, v))),
            true,
        )
    }

    /// Consume a stream of rows, including repeated names. Zero inputs emit
    /// nothing; nonzero contributions that cancel leave a stored zero.
    ///
    /// ```
    /// use sklearn_rust::feature_extraction::FeatureHasher;
    /// let rows = [[("dog", 1.), ("cat", 1.)], [("dog", 0.), ("cat", 0.)]];
    /// let x = FeatureHasher(1).transform_pairs(rows, true).unwrap();
    /// assert_eq!(x.into_parts(), (vec![0, 1, 1], vec![0], vec![0.]));
    /// ```
    pub fn transform_pairs<K: AsRef<[u8]>, R: IntoIterator<Item = (K, f64)>>(
        &self,
        rows: impl IntoIterator<Item = R>,
        alternate_sign: bool,
    ) -> Result<CsrMatrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        let mut entries = Vec::new();
        for row in rows {
            entries.clear();
            for (key, value) in row {
                if value != 0. {
                    let (col, sign) = self.hash_bytes(key.as_ref(), alternate_sign)?;
                    entries.push((col, value * sign));
                }
            }
            // Keep equal-column contributions in input order: addition rounds.
            entries.sort_by_key(|&(col, _)| col);
            for bucket in entries.chunk_by(|a, b| a.0 == b.0) {
                indices.push(bucket[0].0);
                values.push(bucket.iter().map(|&(_, v)| v).sum());
            }
            offsets.push(indices.len());
        }
        CsrMatrix::new((offsets.len() - 1, self.0), offsets, indices, values)
    }
}
