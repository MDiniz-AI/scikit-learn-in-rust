//! Exact retrieval over sparse document vectors. Accumulate only documents
//! reached by query terms, in the same term order as a CSR dot product.
use super::TfidfTransformer;
use crate::{
    Array2, Matrix, Result,
    csr::{CsrMatrix, Features},
    neighbors::{finish_neighbors, push_neighbor},
};

/// A snapshot of the document weights and the postings for each term.
/// Build it with [`TfidfTransformer::index`].
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfIndex {
    weighting: TfidfTransformer,
    postings: CsrMatrix,
    terms: Option<Vec<usize>>,
}

impl TfidfTransformer {
    /// Weight document counts and group them by term for repeated queries.
    ///
    /// ```
    /// use sklearn_rust::{array, feature_extraction::TfidfTransformer};
    /// let docs = array![[1., 1.], [0., 2.], [0., 0.]];
    /// let index = TfidfTransformer::fit(&docs)?.index(&docs)?;
    /// let (scores, ids) = index.top_k(&array![[0., 1.]], 2)?;
    /// assert_eq!(ids, array![[1, 0]]);
    /// assert_eq!(scores[[0, 0]], 1.);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn index<'a>(&self, documents: impl Into<Features<'a>>) -> Result<TfidfIndex> {
        let mut docs = self.transform_sparse(documents)?;
        let (rows, width) = docs.shape();
        // With IDF disabled a hashed vocabulary can be much wider than
        // its stored counts. Avoid allocating an offset for every bucket.
        let mut terms = None;
        if width > 4096 && width / 4 > docs.nnz() {
            let (offsets, mut columns, values) = docs.into_parts();
            let mut keys = columns.clone();
            keys.sort_unstable();
            keys.dedup();
            for j in &mut columns {
                *j = keys.binary_search(j).unwrap();
            }
            docs = CsrMatrix::new((rows, keys.len().max(1)), offsets, columns, values)?;
            terms = Some(keys);
        }
        Ok(TfidfIndex {
            weighting: self.clone(),
            postings: docs.transpose(),
            terms,
        })
    }
}

impl TfidfIndex {
    /// Number of indexed documents, including empty rows.
    pub fn n_documents(&self) -> usize {
        self.postings.shape().1
    }

    // Common terms can visit nearly every document several times. Once
    // the postings cost at least a corpus pass, skip hit bookkeeping and
    // prune against the running kth score in ascending document order.
    fn common_terms(
        &self,
        terms: &[(usize, f64)],
        k: usize,
        sums: &mut [f64],
        best: &mut Vec<(usize, f64)>,
    ) -> Result<()> {
        sums.fill(0.);
        for &(slot, weight) in terms {
            for (doc, value) in self.postings.row(slot) {
                accumulate(&mut sums[doc], weight, value);
            }
        }
        best.clear();
        let mut cutoff = f64::INFINITY;
        for (doc, sum) in sums.iter_mut().enumerate() {
            // Minimize the negative score, canonicalizing signed zeros.
            let cost = 0. - std::mem::replace(sum, f64::NAN);
            if !cost.is_finite() {
                return Err("TF-IDF dot product overflow");
            }
            // No later document can win a tie with the current cutoff.
            if cost < cutoff
                && let Some(limit) = push_neighbor(best, (doc, cost), k)
            {
                cutoff = limit;
            }
        }
        finish_neighbors(best, k);
        Ok(())
    }

    /// Return descending dot products and zero-based document IDs, both
    /// shaped `(queries, k)`. With L2 weighting these are cosine scores.
    /// Ties, including zero scores, prefer the earlier document.
    pub fn top_k<'a>(
        &self,
        queries: impl Into<Features<'a>>,
        k: usize,
    ) -> Result<(Matrix, Array2<usize>)> {
        let n = self.n_documents();
        if k == 0 || k > n {
            return Err("k must be between 1 and the number of documents");
        }
        let queries = self.weighting.transform_sparse(queries)?;
        let rows = queries.shape().0;
        if rows > isize::MAX as usize / size_of::<f64>() / k {
            return Err("too many retrieval results");
        }
        let mut scores = Matrix::zeros((rows, k));
        let mut indices = Array2::zeros((rows, k));
        // A finite zero is a real score: signed sublinear terms can cancel.
        // NaN marks an untouched document. Clear only entries used this row.
        let mut sums = vec![f64::NAN; n];
        let mut hits = Vec::new();
        let mut terms = Vec::new();
        let mut best = Vec::new();
        for i in 0..rows {
            terms.clear();
            let mut visits = 0;
            for (term, weight) in queries.row(i) {
                let slot = match &self.terms {
                    Some(keys) => match keys.binary_search(&term) {
                        Ok(j) => j,
                        Err(_) => continue,
                    },
                    None => term,
                };
                visits += self.postings.row_indices(slot).len();
                terms.push((slot, weight));
            }
            if visits >= n && k <= n / 2 {
                self.common_terms(&terms, k, &mut sums, &mut best)?;
                for (rank, &(doc, cost)) in best.iter().enumerate() {
                    scores[[i, rank]] = 0. - cost;
                    indices[[i, rank]] = doc;
                }
                continue;
            }
            for &(slot, weight) in &terms {
                for (doc, value) in self.postings.row(slot) {
                    let sum = &mut sums[doc];
                    if sum.is_nan() {
                        hits.push(doc);
                        *sum = 0.;
                    }
                    accumulate(sum, weight, value);
                    if !sum.is_finite() {
                        return Err("TF-IDF dot product overflow");
                    }
                }
            }
            // The first k untouched zeros dominate every later untouched
            // document. They can also outrank a negative score.
            for (doc, sum) in sums
                .iter_mut()
                .enumerate()
                .filter(|(_, s)| s.is_nan())
                .take(k)
            {
                hits.push(doc);
                *sum = 0.;
            }
            // All hits are finite. Underflow can produce a negative zero,
            // which must tie with other zeros in corpus order.
            let order =
                |&a: &usize, &b: &usize| sums[b].partial_cmp(&sums[a]).unwrap().then(a.cmp(&b));
            if hits.len() > k {
                hits.select_nth_unstable_by(k, order);
            }
            hits[..k].sort_unstable_by(order);
            for (rank, &doc) in hits[..k].iter().enumerate() {
                scores[[i, rank]] = sums[doc];
                indices[[i, rank]] = doc;
            }
            for doc in hits.drain(..) {
                sums[doc] = f64::NAN;
            }
        }
        Ok((scores, indices))
    }
}

// The arm64 SciPy CSR product contracts each multiply and add.
// A single rounding can decide a tied rank.
fn accumulate(sum: &mut f64, weight: f64, value: f64) {
    *sum = if cfg!(target_arch = "aarch64") {
        weight.mul_add(value, *sum)
    } else {
        *sum + weight * value
    };
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for TfidfIndex {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(rename = "TfidfIndex", deny_unknown_fields)]
        struct State {
            weighting: TfidfTransformer,
            postings: CsrMatrix,
            terms: Option<Vec<usize>>,
        }
        let state = State::deserialize(d)?;
        let width = state.weighting.width();
        let (slots, documents) = state.postings.shape();
        let valid = match &state.terms {
            None => slots == width,
            Some(keys) => {
                slots == keys.len().max(1)
                    && keys.is_sorted_by(|a, b| a < b)
                    && keys
                        .last()
                        .map_or(state.postings.nnz() == 0, |&j| j < width)
            }
        };
        if !valid || documents > isize::MAX as usize / size_of::<f64>() {
            return Err(D::Error::custom("invalid TF-IDF postings"));
        }
        Ok(Self {
            weighting: state.weighting,
            postings: state.postings,
            terms: state.terms,
        })
    }
}
