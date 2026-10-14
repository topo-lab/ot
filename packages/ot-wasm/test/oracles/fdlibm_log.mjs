// fdlibm's log (e_log.c, fdlibm 5.3) as written, in JavaScript (which never
// fuses multiply-adds): what V8's Math.log computes on x86-64, and what
// ot-core's fdlibm.rs computes everywhere. For the differential tests on
// hosts whose Math.log differs (arm64 V8 fuses multiply-adds).
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
const dv = new DataView(new ArrayBuffer(8));
const hi = (x) => { dv.setFloat64(0, x); return dv.getInt32(0); };
const lo = (x) => { dv.setFloat64(0, x); return dv.getUint32(4); };
const setHi = (x, h) => { dv.setFloat64(0, x); dv.setInt32(0, h); return dv.getFloat64(0); };
const ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10, two54 = 1.80143985094819840000e+16;
const Lg1 = 6.666666666666735130e-01, Lg2 = 3.999999999940941908e-01, Lg3 = 2.857142874366239149e-01, Lg4 = 2.222219843214978396e-01, Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01, Lg7 = 1.479819860511658591e-01;
export function flog(x) {
  let hx = hi(x), lx = lo(x), k = 0;
  if (hx < 0x00100000) { if (((hx & 0x7fffffff) | lx) === 0) return -Infinity; if (hx < 0) return NaN; k -= 54; x *= two54; hx = hi(x); }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023; hx &= 0x000fffff;
  let i = (hx + 0x95f64) & 0x100000;
  x = setHi(x, hx | (i ^ 0x3ff00000)); k += i >> 20;
  const f = x - 1.0;
  if ((0x000fffff & (2 + hx)) < 3) {
    if (f === 0) { if (k === 0) return 0; const dk = k; return dk * ln2_hi + dk * ln2_lo; }
    const R = f * f * (0.5 - 0.33333333333333333 * f);
    if (k === 0) return f - R; const dk = k; return dk * ln2_hi - ((R - dk * ln2_lo) - f);
  }
  const s = f / (2.0 + f), dk = k, z = s * s; i = hx - 0x6147a; const w = z * z; const j = 0x6b851 - hx;
  const t1 = w * (Lg2 + w * (Lg4 + w * Lg6)), t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
  i |= j; const R = t2 + t1;
  if (i > 0) { const hfsq = 0.5 * f * f; if (k === 0) return f - (hfsq - s * (hfsq + R)); return dk * ln2_hi - ((hfsq - (s * (hfsq + R) + dk * ln2_lo)) - f); }
  if (k === 0) return f - s * (f - R); return dk * ln2_hi - ((s * (f - R) - dk * ln2_lo) - f);
}
