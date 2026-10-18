//! Fallible reservations for large working buffers.
use crate::OtError;

pub(crate) fn capacity<T>(n: usize, phase: &'static str) -> Result<Vec<T>, OtError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| OtError::Allocation {
        phase,
        requested_bytes: n.saturating_mul(core::mem::size_of::<T>()),
    })?;
    Ok(v)
}

pub(crate) fn filled<T: Clone>(n: usize, value: T, phase: &'static str) -> Result<Vec<T>, OtError> {
    let mut v = capacity(n, phase)?;
    v.resize(n, value);
    Ok(v)
}

pub(crate) fn collect<T>(
    iter: impl ExactSizeIterator<Item = T>,
    phase: &'static str,
) -> Result<Vec<T>, OtError> {
    let mut v = capacity(iter.len(), phase)?;
    v.extend(iter);
    Ok(v)
}
pub(crate) fn copy<T: Copy>(values: &[T], phase: &'static str) -> Result<Vec<T>, OtError> {
    let mut v = capacity(values.len(), phase)?;
    v.extend_from_slice(values);
    Ok(v)
}
