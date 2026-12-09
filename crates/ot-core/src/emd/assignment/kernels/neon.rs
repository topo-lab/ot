#![allow(unsafe_code)]

use core::arch::aarch64::*;

/// Four logical minima lanes, updated in two pairs per full chunk.
pub(in super::super) fn relax(
    row: &[f64],
    v: &[f64],
    h: f64,
    d: &mut [f64],
    pred: &mut [u64],
    r: u64,
) -> (f64, usize, bool) {
    let n = row.len();
    let (v, d, pred) = (&v[..n], &mut d[..n], &mut pred[..n]);
    // SAFETY: This module is compiled only for AArch64 with NEON enabled.
    let (hh, rr, inf) = unsafe { (vdupq_n_f64(h), vdupq_n_u64(r), vdupq_n_f64(f64::INFINITY)) };
    let (mut b0, mut b1) = (inf, inf);
    let mut rc = row.chunks_exact(4);
    let mut vc = v.chunks_exact(4);
    let mut dc = d.chunks_exact_mut(4);
    let mut pc = pred.chunks_exact_mut(4);
    for (((cr, cv), cd), cp) in (&mut rc).zip(&mut vc).zip(&mut dc).zip(&mut pc) {
        let (cr0, cr1) = cr.split_at(2);
        let (cv0, cv1) = cv.split_at(2);
        let (cd0, cd1) = cd.split_at_mut(2);
        let (cp0, cp1) = cp.split_at_mut(2);
        b0 = relax_pair(cr0, cv0, cd0, cp0, hh, rr, b0);
        b1 = relax_pair(cr1, cv1, cd1, cp1, hh, rr, b1);
    }
    // SAFETY: NEON is enabled and both lane indices are within f64x2.
    let lanes = unsafe {
        [
            vgetq_lane_f64::<0>(b0),
            vgetq_lane_f64::<1>(b0),
            vgetq_lane_f64::<0>(b1),
            vgetq_lane_f64::<1>(b1),
        ]
    };
    let (mut bv, tie) = super::merge(lanes);
    let tail = rc.remainder().iter().zip(vc.remainder());
    let rest = dc.into_remainder().iter_mut().zip(pc.into_remainder());
    for ((&c, &vj), (dj, pj)) in tail.zip(rest) {
        let nd = (c - vj) - h;
        if nd < *dj {
            *dj = nd;
            *pj = r;
        }
        if *dj < bv {
            bv = *dj;
        }
    }
    first(d, bv, tie)
}

#[inline(always)]
fn relax_pair(
    row: &[f64],
    v: &[f64],
    d: &mut [f64],
    pred: &mut [u64],
    h: float64x2_t,
    r: uint64x2_t,
    best: float64x2_t,
) -> float64x2_t {
    let (row, v, d, pred) = (&row[..2], &v[..2], &mut d[..2], &mut pred[..2]);
    // SAFETY: NEON is enabled. The checked slices each cover two initialized
    // elements, with exclusive access for the two stores. NEON loads and
    // stores accept the slices' element alignment.
    unsafe {
        let nd = vsubq_f64(vsubq_f64(vld1q_f64(row.as_ptr()), vld1q_f64(v.as_ptr())), h);
        let old = vld1q_f64(d.as_ptr());
        let less = vcltq_f64(nd, old);
        let next = vbslq_f64(less, nd, old);
        vst1q_f64(d.as_mut_ptr(), next);
        let prev = vld1q_u64(pred.as_ptr());
        vst1q_u64(pred.as_mut_ptr(), vbslq_u64(less, r, prev));
        vbslq_f64(vcltq_f64(next, best), next, best)
    }
}

/// Scan in column order, returning the original distance bits at the match.
fn first(d: &[f64], bv: f64, tie: bool) -> (f64, usize, bool) {
    if !(bv < f64::INFINITY) {
        return (bv, super::super::NONE, tie);
    }
    // SAFETY: NEON is enabled.
    let bb = unsafe { vdupq_n_f64(bv) };
    let mut base = 0;
    for ch in d.chunks_exact(4) {
        let (lo, hi) = ch.split_at(2);
        // SAFETY: NEON is enabled. Each half of the chunk covers two
        // initialized f64s and the loads accept element alignment.
        let found = unsafe {
            let e0 = vceqq_f64(vld1q_f64(lo.as_ptr()), bb);
            let e1 = vceqq_f64(vld1q_f64(hi.as_ptr()), bb);
            vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(e0, e1))) != 0
        };
        if found {
            break;
        }
        base += 4;
    }
    let at = base + d[base..].iter().position(|&x| x == bv).unwrap_or(0);
    (d[at], at, tie)
}

/// Update column minima and track the row maximum, propagating NaNs.
pub(in super::super) fn reduce(row: &[f64], v: &mut [f64], at: &mut [u64], r: u64) -> f64 {
    // SAFETY: NEON is enabled.
    let (rr, mut mx) = unsafe { (vdupq_n_u64(r), vdupq_n_f64(0.0)) };
    let mut rc = row.chunks_exact(2);
    let mut vc = v.chunks_exact_mut(2);
    let mut ac = at.chunks_exact_mut(2);
    for ((cr, cv), ca) in (&mut rc).zip(&mut vc).zip(&mut ac) {
        // SAFETY: NEON is enabled. Each chunk has two initialized elements,
        // with exclusive access for the stores, and element alignment suffices.
        unsafe {
            let (c, vv) = (vld1q_f64(cr.as_ptr()), vld1q_f64(cv.as_ptr()));
            let less = vcltq_f64(c, vv);
            vst1q_f64(cv.as_mut_ptr(), vbslq_f64(less, c, vv));
            let prev = vld1q_u64(ca.as_ptr());
            vst1q_u64(ca.as_mut_ptr(), vbslq_u64(less, rr, prev));
            mx = vmaxq_f64(mx, vabsq_f64(c));
        }
    }
    // SAFETY: NEON is enabled and both lane indices are within f64x2.
    let (m0, m1) = unsafe { (vgetq_lane_f64::<0>(mx), vgetq_lane_f64::<1>(mx)) };
    let mut m = if m1.is_nan() || m1 > m0 { m1 } else { m0 };
    let tail = rc.remainder().iter().zip(vc.into_remainder());
    for ((&c, vj), aj) in tail.zip(ac.into_remainder()) {
        if c < *vj {
            *vj = c;
            *aj = r;
        }
        m = if c.is_nan() || c.abs() > m {
            c.abs()
        } else {
            m
        };
    }
    m
}
