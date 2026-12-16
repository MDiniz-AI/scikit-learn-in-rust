//! The output axis determines how predictions index the class vocabulary.
//! Check it on reload, before the first query can reach a solver.
use super::{Matrix, MultiLinearModel, RidgeDecision, Vector};
use serde::{
    Deserialize, Deserializer,
    de::{Error, SeqAccess, Visitor},
};
use std::fmt;

// Keep ndarray's existing version-1 wire representation. Only change how
// the contiguous data buffer is reserved, not how RidgeStats is written.
pub(super) fn gram<'de, D: Deserializer<'de>>(d: D) -> Result<Matrix, D::Error> {
    #[derive(Deserialize)]
    #[serde(rename = "Array", deny_unknown_fields)]
    struct Array {
        v: u8,
        dim: [usize; 2],
        #[serde(deserialize_with = "entries")]
        data: Vec<f64>,
    }
    let Array { v, dim, data } = Array::deserialize(d)?;
    if v != 1 {
        return Err(D::Error::custom("unknown Gram array version"));
    }
    Matrix::from_shape_vec(dim, data).map_err(D::Error::custom)
}

fn entries<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    struct Entries;
    impl<'de> Visitor<'de> for Entries {
        type Value = Vec<f64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("the entries of a Gram matrix")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            // Repeatedly growing the buffer can leave hundreds of MiB
            // resident after a reload. Bound speculative allocation even
            // for corrupt hints; longer and unhinted sequences still work.
            const MAX_RESERVE: usize = (8 << 20) / size_of::<f64>();
            let mut data = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_RESERVE));
            while let Some(v) = seq.next_element()? {
                data.push(v);
            }
            Ok(data)
        }
    }
    d.deserialize_seq(Entries)
}

pub(super) fn valid_outputs(coef: &Matrix, intercept: &Vector) -> bool {
    !coef.is_empty()
        && coef.nrows() == intercept.len()
        && coef.iter().chain(intercept).all(|v| v.is_finite())
}

pub(super) fn valid_classes(classes: &[usize], outputs: usize) -> bool {
    classes.len() >= 2
        && classes.windows(2).all(|pair| pair[0] < pair[1])
        && outputs == if classes.len() == 2 { 1 } else { classes.len() }
}

impl<'de> Deserialize<'de> for MultiLinearModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            coef: Matrix,
            intercept: Vector,
        }
        let Snapshot { coef, intercept } = Snapshot::deserialize(d)?;
        if !valid_outputs(&coef, &intercept) {
            return Err(D::Error::custom("invalid linear response layout"));
        }
        Ok(Self { coef, intercept })
    }
}

impl<'de> Deserialize<'de> for RidgeDecision {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            model: MultiLinearModel,
            classes: Vec<usize>,
        }
        let Snapshot { model, classes } = Snapshot::deserialize(d)?;
        if !valid_classes(&classes, model.coef.nrows()) {
            return Err(D::Error::custom("invalid ridge class layout"));
        }
        Ok(Self { model, classes })
    }
}
