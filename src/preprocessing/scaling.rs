use super::quantile;
use crate::{Matrix, Result, Vector, check};

#[cfg(feature = "serde")]
mod checkpoint;

fn nonzero(span: f64) -> f64 {
    if span < 10. * f64::EPSILON { 1. } else { span }
}

/// Column extrema map training values to [0, 1]. Test values are not clipped.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MinMaxScaler {
    min: Vector,
    max: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    scale: Vector,
}

impl MinMaxScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let mut scaler = Self {
            min: x.row(0).to_owned(),
            max: x.row(0).to_owned(),
            scale: Vector::zeros(x.ncols()),
        };
        scaler.update(x)?;
        Ok(scaler)
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        check(x, self.min.len())?;
        self.update(x)
    }

    fn update(&mut self, x: &Matrix) -> Result<()> {
        let (mut lo, mut hi) = (self.min.clone(), self.max.clone());
        for row in x.rows() {
            lo.zip_mut_with(&row, |a, b| *a = a.min(*b));
            hi.zip_mut_with(&row, |a, b| *a = a.max(*b));
        }
        *self = Self::from_extrema(lo, hi)?;
        Ok(())
    }

    fn from_extrema(min: Vector, max: Vector) -> Result<Self> {
        let mut scale = &max - &min;
        if scale.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err("feature range overflow");
        }
        scale.mapv_inplace(|v| 1. / nonzero(v));
        Ok(Self { min, max, scale })
    }

    pub fn data_min(&self) -> &Vector {
        &self.min
    }
    pub fn data_max(&self) -> &Vector {
        &self.max
    }
    pub fn scale(&self) -> &Vector {
        &self.scale
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.min.len())?;
        Ok((x - &self.min) * &self.scale)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.min.len())?;
        Ok((x / &self.scale) + &self.min)
    }
}

/// Divide by each column's maximum absolute value without shifting zero.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MaxAbsScaler {
    max_abs: Vector,
}

impl MaxAbsScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        let mut scaler = Self {
            max_abs: Vector::zeros(x.ncols()),
        };
        scaler.partial_fit(x)?;
        Ok(scaler)
    }
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        check(x, self.max_abs.len())?;
        for row in x.rows() {
            self.max_abs.zip_mut_with(&row, |v, x| *v = v.max(x.abs()));
        }
        Ok(())
    }
    pub fn max_abs(&self) -> &Vector {
        &self.max_abs
    }
    pub fn scale(&self) -> Vector {
        self.max_abs.mapv(nonzero)
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.max_abs.len())?;
        Ok(x / &self.scale())
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.max_abs.len())?;
        Ok(x * &self.scale())
    }
}

/// Subtract the median, then divide by the empirical interquartile range.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RobustScaler {
    center: Vector,
    scale: Vector,
}

impl RobustScaler {
    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let mut center = Vector::zeros(x.ncols());
        let mut scale = center.clone();
        let mut values = Vec::with_capacity(x.nrows());
        for (j, col) in x.columns().into_iter().enumerate() {
            values.clear();
            values.extend(col.iter().copied());
            values.sort_unstable_by(f64::total_cmp);
            center[j] = quantile(&values, 0.5);
            scale[j] = nonzero(quantile(&values, 0.75) - quantile(&values, 0.25));
            if !scale[j].is_finite() {
                return Err("interquartile range overflow");
            }
        }
        Ok(Self { center, scale })
    }
    pub fn center(&self) -> &Vector {
        &self.center
    }
    pub fn scale(&self) -> &Vector {
        &self.scale
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        Ok((x - &self.center) / &self.scale)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.center.len())?;
        Ok((x * &self.scale) + &self.center)
    }
}
