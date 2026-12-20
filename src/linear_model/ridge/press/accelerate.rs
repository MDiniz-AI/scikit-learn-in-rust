use crate::Matrix;
use ndarray::ArrayView2;
use std::ffi::c_int;

const ROW_MAJOR: c_int = 101;
const LOWER: c_int = 122;
const TRANSPOSE: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_dsyrk(
        layout: c_int,
        uplo: c_int,
        transpose: c_int,
        order: c_int,
        inner: c_int,
        alpha: f64,
        block: *const f64,
        stride: c_int,
        beta: f64,
        gram: *mut f64,
        gram_stride: c_int,
    );
}

/// Add the lower triangle of `blockᵀ block` without forming a transpose.
/// Unsupported dimensions or strides leave the output untouched.
pub(super) fn add_gram(block: ArrayView2<'_, f64>, gram: &mut Matrix) -> bool {
    let (rows, width) = block.dim();
    if rows == 0
        || width == 0
        || gram.dim() != (width, width)
        || gram.len() > c_int::MAX as usize
        || block.len() > c_int::MAX as usize
    {
        return false;
    }
    let (Ok(inner), Ok(order), Some(a), Some(g)) = (
        c_int::try_from(rows),
        c_int::try_from(width),
        block.as_slice(),
        gram.as_slice_mut(),
    ) else {
        return false;
    };
    // SAFETY: these disjoint row-major slices contain rows*width and
    // width*width elements. With transposed input both row strides are
    // `width`. BLAS reads from `a` and writes the lower triangle of `g`
    // before returning and cannot retain either pointer.
    unsafe {
        cblas_dsyrk(
            ROW_MAJOR,
            LOWER,
            TRANSPOSE,
            order,
            inner,
            1.,
            a.as_ptr(),
            order,
            1.,
            g.as_mut_ptr(),
            order,
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;
    use ndarray::s;

    #[test]
    fn accumulates_only_the_lower_triangle() {
        let block = array![[1., 2.], [3., 4.], [-1., 0.]];
        let mut gram = array![[1., -9.], [0., 1.]];
        assert!(add_gram(block.view(), &mut gram));
        assert!(add_gram(block.view(), &mut gram));
        assert_eq!(gram, array![[23., -9.], [28., 41.]]);
        assert!(!add_gram(block.slice(s![..;-1, ..]), &mut gram));
        assert_eq!(gram, array![[23., -9.], [28., 41.]]);
    }
}
