use super::{DictVectorizer, tokenize};
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    preprocessing::Norm,
};
use std::collections::BTreeMap;

#[cfg(feature = "serde")]
mod checkpoint;

// Keep a single document's token map and the vocabulary, not every tokenized row.
fn vocabulary(docs: &[impl AsRef<str>]) -> Result<(DictVectorizer, Vector)> {
    let mut df = BTreeMap::<String, f64>::new();
    for doc in docs {
        for term in tokenize(doc.as_ref()).into_keys() {
            *df.entry(term).or_default() += 1.;
        }
    }
    if df.is_empty() {
        return Err("empty vocabulary");
    }
    let (vocabulary, counts): (Vec<_>, Vec<_>) = df.into_iter().unzip();
    Ok((DictVectorizer { vocabulary }, Vector::from_vec(counts)))
}

fn counts(dict: &DictVectorizer, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for doc in docs {
        for (term, count) in tokenize(doc.as_ref()) {
            if let Ok(j) = dict.vocabulary.binary_search(&term) {
                indices.push(j);
                values.push(count);
            }
        }
        offsets.push(indices.len());
    }
    CsrMatrix::new(
        (docs.len(), dict.vocabulary.len()),
        offsets,
        indices,
        values,
    )
}

/// Lowercase word unigrams with at least two alphanumeric or underscore characters.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize), serde(transparent))]
pub struct CountVectorizer {
    pub dictionary: DictVectorizer,
}

impl CountVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        let (dictionary, _) = vocabulary(docs)?;
        Ok(Self { dictionary })
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        counts(&self.dictionary, docs)
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        self.transform_sparse(docs).map(|x| x.to_dense())
    }
}

/// Term weighting shared by count matrices and tokenized documents.
#[derive(Clone, Copy)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct TfidfOptions {
    /// Row norm after weighting, or `None` to keep the raw magnitudes.
    pub norm: Option<Norm>,
    /// With IDF disabled, even a very wide count matrix needs no weight vector.
    pub use_idf: bool,
    /// Add one document containing every term when computing IDF.
    pub smooth_idf: bool,
    /// Replace each positive count by `1 + ln(count)` before applying IDF.
    pub sublinear_tf: bool,
}

impl Default for TfidfOptions {
    fn default() -> Self {
        Self {
            norm: Some(Norm::L2),
            use_idf: true,
            smooth_idf: true,
            sublinear_tf: false,
        }
    }
}

/// By default use `1 + ln((1 + n_documents) / (1 + document_frequency))`
/// and scale each nonempty row to unit Euclidean norm.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfTransformer {
    width: usize,
    options: TfidfOptions,
    #[cfg_attr(feature = "serde", serde(with = "crate::float_bits::vector"))]
    idf: Vector,
}

type SparseParts = (Vec<usize>, Vec<usize>, Vec<f64>);

impl TfidfTransformer {
    fn from_df(rows: usize, width: usize, df: Vector, options: TfidfOptions) -> Self {
        let smooth = f64::from(options.smooth_idf);
        let idf = if options.use_idf {
            df.mapv_into(|d| ((rows as f64 + smooth) / (d + smooth)).ln() + 1.)
        } else {
            Vector::zeros(0)
        };
        Self {
            width,
            options,
            idf,
        }
    }

    pub fn fit<'a>(x: impl Into<Features<'a>>) -> Result<Self> {
        Self::fit_with_options(x, TfidfOptions::default())
    }

    pub fn fit_with_options<'a>(x: impl Into<Features<'a>>, options: TfidfOptions) -> Result<Self> {
        let x = x.into();
        x.validate(|v| *v >= 0.)?;
        let (n, p) = x.shape();
        let mut df = Vector::zeros(if options.use_idf { p } else { 0 });
        if options.use_idf {
            for i in 0..n {
                x.visit(i, |j, v| df[j] += f64::from(v != 0.));
            }
        }
        Ok(Self::from_df(n, p, df, options))
    }

    /// Empty when IDF weighting is disabled. Unsmoothed unseen columns have
    /// infinite weight but do not affect documents in which they are absent.
    pub fn idf(&self) -> &Vector {
        &self.idf
    }

    fn weighted_parts(&self, x: CsrMatrix) -> Result<SparseParts> {
        if x.shape().1 != self.width {
            return Err("feature count mismatch");
        }
        let (offsets, indices, mut values) = x.into_parts();
        for bounds in offsets.windows(2) {
            let range = bounds[0]..bounds[1];
            let row = &mut values[range.clone()];
            if self.options.sublinear_tf {
                for v in row.iter_mut().filter(|v| **v != 0.) {
                    *v = 1. + v.ln();
                }
            }
            // A common scale cancels during normalization. Apply it before
            // multiplying by IDF so even very large finite counts are safe.
            let scale = if self.options.norm.is_some() {
                let max = row.iter().fold(0_f64, |m, v| m.max(v.abs()));
                if max == 0. {
                    continue;
                }
                max
            } else {
                1.
            };
            for (&j, v) in indices[range].iter().zip(row.iter_mut()) {
                if *v != 0. {
                    *v /= scale;
                    if self.options.use_idf {
                        *v *= self.idf[j];
                    }
                }
            }
            let norm = match self.options.norm {
                None => continue,
                Some(Norm::L1) => row.iter().map(|v| v.abs()).sum(),
                Some(Norm::L2) => row.iter().map(|v| v * v).sum::<f64>().sqrt(),
                Some(Norm::Max) => row.iter().fold(0_f64, |m, v| m.max(v.abs())),
            };
            if !norm.is_finite() {
                return Err("cannot normalize infinite term weights");
            }
            for v in row {
                *v /= norm;
            }
        }
        Ok((offsets, indices, values))
    }

    /// CSR interchange also represents infinite unnormalized weights, unlike
    /// the finite features accepted by [`CsrMatrix::new`].
    pub fn sparse_parts<'a>(&self, x: impl Into<Features<'a>>) -> Result<SparseParts> {
        let x = x.into();
        x.validate(|v| *v >= 0.)?;
        self.weighted_parts(x.to_csr()?)
    }

    pub fn transform_sparse<'a>(&self, x: impl Into<Features<'a>>) -> Result<CsrMatrix> {
        let x = x.into();
        let (offsets, indices, values) = self.sparse_parts(x)?;
        CsrMatrix::new(x.shape(), offsets, indices, values)
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (offsets, indices, values) = self.sparse_parts(x)?;
        let mut out = Matrix::zeros(x.shape());
        for (i, bounds) in offsets.windows(2).enumerate() {
            for pos in bounds[0]..bounds[1] {
                out[[i, indices[pos]]] = values[pos];
            }
        }
        Ok(out)
    }
}

/// Learn a training vocabulary and apply the fitted term weighting.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TfidfVectorizer {
    pub dictionary: DictVectorizer,
    weighting: TfidfTransformer,
}

impl TfidfVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        Self::fit_with_options(docs, TfidfOptions::default())
    }

    pub fn fit_with_options(docs: &[impl AsRef<str>], options: TfidfOptions) -> Result<Self> {
        let (dictionary, df) = vocabulary(docs)?;
        Ok(Self {
            dictionary,
            weighting: TfidfTransformer::from_df(docs.len(), df.len(), df, options),
        })
    }

    pub fn idf(&self) -> &Vector {
        self.weighting.idf()
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        let x = counts(&self.dictionary, docs)?;
        let shape = x.shape();
        let (offsets, indices, values) = self.weighting.weighted_parts(x)?;
        CsrMatrix::new(shape, offsets, indices, values)
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Matrix {
        if docs.is_empty() {
            return Matrix::zeros((0, self.dictionary.vocabulary.len()));
        }
        self.transform_sparse(docs)
            .expect("fitted vocabulary must be intact")
            .to_dense()
    }
}
