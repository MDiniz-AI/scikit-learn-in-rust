//! Save only the one-class expansion. Derive the lookup positions from
//! checked support indices rather than trusting a second set of offsets.
use super::{Basis, Kernel, OneClassSVMFit, SolverStatus, SupportModel, Vector, Vectors};
use serde::{Deserialize, Serialize, de::Error};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State<S, C, B> {
    shape: (usize, usize),
    kernel: Kernel,
    basis: B,
    support: S,
    dual_coef: C,
    intercept: f64,
    status: SolverStatus,
}

impl Serialize for OneClassSVMFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        State {
            shape: self.shape_fit(),
            kernel: self.kernel(),
            basis: &self.vectors.basis,
            support: &self.model.support,
            dual_coef: &self.model.dual_coef,
            intercept: self.model.intercept,
            status: self.model.status,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for OneClassSVMFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let State {
            shape: (training_rows, width),
            kernel,
            basis,
            support,
            dual_coef,
            intercept,
            status,
        } = State::<Vec<usize>, Vector, Option<Basis>>::deserialize(d)?;
        let count = support.len();
        if count == 0
            || count != dual_coef.len()
            || support[count - 1] >= training_rows
            || support.windows(2).any(|ids| ids[0] >= ids[1])
            || dual_coef.iter().any(|c| !c.is_finite() || *c <= 0.)
            || !intercept.is_finite()
            || !status.violation.is_finite()
            || status.violation < 0.
        {
            return Err(D::Error::custom(
                "invalid one-class support or coefficients",
            ));
        }
        let positions = match (kernel, &basis) {
            (Kernel::Precomputed, None) if width == training_rows => support.clone(),
            (
                Kernel::Linear
                | Kernel::Rbf(_)
                | Kernel::Laplacian(_)
                | Kernel::Sigmoid { .. }
                | Kernel::Polynomial { .. },
                Some(b),
            ) if b.checked_shape(kernel).map_err(D::Error::custom)? == (count, width) => {
                (0..count).collect()
            }
            _ => return Err(D::Error::custom("invalid one-class kernel basis")),
        };
        Ok(Self {
            training_rows,
            vectors: Vectors {
                kernel,
                width,
                basis,
                count,
            },
            model: SupportModel {
                support,
                dual_coef,
                intercept,
                nu_scale: None,
                status,
                positions,
            },
        })
    }
}
