//! A unit divisor can be a fallback for a constant column. Keep the
//! extrema themselves so the next batch can distinguish the two cases.
use super::{MaxAbsScaler, MinMaxScaler, RobustScaler, Vector, nonzero};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for MinMaxScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MinMaxScaler", deny_unknown_fields)]
        struct Snapshot {
            min: Vector,
            max: Vector,
        }
        let Snapshot { min, max } = Snapshot::deserialize(d)?;
        if min.is_empty() || min.len() != max.len() {
            return Err(D::Error::custom("invalid extrema dimensions"));
        }
        Self::from_extrema(min, max).map_err(D::Error::custom)
    }
}

impl<'de> Deserialize<'de> for MaxAbsScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "MaxAbsScaler", deny_unknown_fields)]
        struct Snapshot {
            max_abs: Vector,
        }
        let Snapshot { max_abs } = Snapshot::deserialize(d)?;
        if max_abs.is_empty() || max_abs.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err(D::Error::custom("invalid absolute maxima"));
        }
        Ok(Self { max_abs })
    }
}

impl<'de> Deserialize<'de> for RobustScaler {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "RobustScaler", deny_unknown_fields)]
        struct Snapshot {
            center: Vector,
            scale: Vector,
        }
        let Snapshot { center, scale } = Snapshot::deserialize(d)?;
        if center.is_empty()
            || center.len() != scale.len()
            || center.iter().any(|v| !v.is_finite())
            || scale.iter().any(|&v| !v.is_finite() || nonzero(v) != v)
        {
            return Err(D::Error::custom("invalid robust scaling statistics"));
        }
        Ok(Self { center, scale })
    }
}
