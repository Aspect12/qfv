//! Products of real sequences modulo `z^2M + 1` by complex transforms of `M`
//! points, for block convolution.
//!
//! A real sequence of `2M` samples becomes `M` complex ones,
//! `(x[n] + i x[n + M]) w^n` with `w^M = i`, and there a product of sequences
//! is a plain product of points: no bins to mend at DC and Nyquist, and no pass
//! over pairs of bins as the usual packing of a real transform needs. What
//! wraps round comes back negated, which overlap-save throws away in any case.
//!
//! The points come out in whatever order the transform leaves them. A product
//! does not care, and the inverse undoes the forward stage by stage, so nothing
//! is ever put in bit-reversed order.

use std::sync::OnceLock;

/// Points of the innermost transform, done eight side by side.
const LANES: usize = 8;

/// The transform of one size.
pub(super) struct Plan {
    m: usize,
    /// `w^n`: cosines, then sines.
    twist: [Vec<f32>; 2],
    stages: Vec<Stage>,
}

struct Stage {
    /// Points of each block the stage splits.
    span: usize,
    /// Into 4 (else 2).
    four: bool,
    /// `exp(-2 pi i k j / span)` for `j` = 1, 2, 3 (or 1): cosines and sines.
    tw: [[Vec<f32>; 2]; 3],
}

impl Plan {
    fn new(m: usize) -> Plan {
        assert!(m.is_power_of_two() && m >= LANES * LANES);
        let curve = |n: usize, angle: f64| -> [Vec<f32>; 2] {
            let at = |k: usize| (angle * k as f64).sin_cos();
            [
                (0..n).map(|k| at(k).1 as f32).collect(),
                (0..n).map(|k| at(k).0 as f32).collect(),
            ]
        };
        let mut stages = Vec::new();
        let mut span = m;
        while span > LANES {
            let four = (span / LANES).trailing_zeros().is_multiple_of(2);
            let into = if four { 4 } else { 2 };
            let step = -std::f64::consts::TAU / span as f64;
            stages.push(Stage {
                span,
                four,
                tw: std::array::from_fn(|j| {
                    if j + 1 < into {
                        curve(span / into, step * (j + 1) as f64)
                    } else {
                        [Vec::new(), Vec::new()]
                    }
                }),
            });
            span /= into;
        }
        Plan {
            m,
            twist: curve(m, std::f64::consts::FRAC_PI_2 / m as f64),
            stages,
        }
    }

    /// The plan for `m` points, made once.
    pub(super) fn of(m: usize) -> &'static Plan {
        static PLANS: [OnceLock<Plan>; 17] = [const { OnceLock::new() }; 17];
        PLANS[m.trailing_zeros() as usize].get_or_init(|| Plan::new(m))
    }

    /// `x` (its first `2M` samples, zeros past its end) to its points.
    pub(super) fn forward(&self, x: &[f32], re: &mut [f32], im: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if super::super::convolve::avx2_fma() {
            // SAFETY: the processor has AVX2 and FMA.
            unsafe { self.forward_avx2(x, re, im) };
            return;
        }
        self.forward_with::<false>(x, re, im);
    }

    /// The samples `M..2M` of the sequence `re`, `im` are the points of, times
    /// `scale` (which is to hold the `1 / M` a transform and back needs). The
    /// points are lost.
    pub(super) fn inverse_upper(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        out: &mut [f32],
        scale: f32,
    ) {
        #[cfg(target_arch = "x86_64")]
        if super::super::convolve::avx2_fma() {
            // SAFETY: the processor has AVX2 and FMA.
            unsafe { self.inverse_upper_avx2(re, im, out, scale) };
            return;
        }
        self.inverse_upper_with::<false>(re, im, out, scale);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn forward_avx2(&self, x: &[f32], re: &mut [f32], im: &mut [f32]) {
        self.forward_with::<true>(x, re, im);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn inverse_upper_avx2(&self, re: &mut [f32], im: &mut [f32], out: &mut [f32], scale: f32) {
        self.inverse_upper_with::<true>(re, im, out, scale);
    }

    #[inline(always)]
    fn forward_with<const FMA: bool>(&self, x: &[f32], re: &mut [f32], im: &mut [f32]) {
        let m = self.m;
        let (re, im) = (&mut re[..m], &mut im[..m]);
        let (c, s) = (&self.twist[0][..m], &self.twist[1][..m]);
        let (c, s) = (lanes(c), lanes(s));
        let points = re
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<LANES>().0)
            .zip(c.iter().zip(s));
        let (a, b) = x.split_at(m);
        if b.is_empty() {
            // The upper half is zeros.
            for (((re, im), (c, s)), a) in points.zip(lanes(a)) {
                (*re, *im) = (times(*a, *c), times(*a, *s));
            }
        } else {
            let b = &b[..m];
            for (((re, im), (c, s)), (a, b)) in points.zip(lanes(a).iter().zip(lanes(b))) {
                (*re, *im) = mul::<FMA>(*a, *b, *c, *s);
            }
        }
        for stage in &self.stages {
            let blocks = re
                .chunks_exact_mut(stage.span)
                .zip(im.chunks_exact_mut(stage.span));
            if stage.four {
                blocks.for_each(|(re, im)| split4::<FMA>(re, im, &stage.tw));
            } else {
                blocks.for_each(|(re, im)| split2::<FMA>(re, im, &stage.tw[0]));
            }
        }
        for (re, im) in re
            .as_chunks_mut::<LANES>()
            .0
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<LANES>().0.as_chunks_mut::<LANES>().0)
        {
            transpose::<FMA>(re);
            transpose::<FMA>(im);
            split8(re, im);
        }
    }

    #[inline(always)]
    fn inverse_upper_with<const FMA: bool>(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        out: &mut [f32],
        scale: f32,
    ) {
        let m = self.m;
        let (re, im) = (&mut re[..m], &mut im[..m]);
        for (re, im) in re
            .as_chunks_mut::<LANES>()
            .0
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<LANES>().0.as_chunks_mut::<LANES>().0)
        {
            join8(re, im);
            transpose::<FMA>(re);
            transpose::<FMA>(im);
        }
        for stage in self.stages.iter().rev() {
            let blocks = re
                .chunks_exact_mut(stage.span)
                .zip(im.chunks_exact_mut(stage.span));
            if stage.four {
                blocks.for_each(|(re, im)| join4::<FMA>(re, im, &stage.tw));
            } else {
                blocks.for_each(|(re, im)| join2::<FMA>(re, im, &stage.tw[0]));
            }
        }
        let (c, s) = (&self.twist[0][..m], &self.twist[1][..m]);
        let points = lanes(re).iter().zip(lanes(im));
        let turn = lanes(c).iter().zip(lanes(s));
        let out = out[..m].as_chunks_mut::<LANES>().0;
        for ((out, (re, im)), (c, s)) in out.iter_mut().zip(points).zip(turn) {
            // The imaginary part of the point times conj(w^n).
            *out = madd::<FMA>(*im, *c, minus(times(*re, *s))).map(|v| v * scale);
        }
    }
}

type Lane = [f32; LANES];

/// `a * b + c`, in one rounding with `FMA`. (By lanes throughout: told of
/// slices, the compiler finds too many that might overlap, and gives up.)
#[inline(always)]
fn madd<const FMA: bool>(a: Lane, b: Lane, c: Lane) -> Lane {
    if FMA {
        std::array::from_fn(|i| a[i].mul_add(b[i], c[i]))
    } else {
        std::array::from_fn(|i| a[i] * b[i] + c[i])
    }
}

#[inline(always)]
fn times(a: Lane, b: Lane) -> Lane {
    std::array::from_fn(|i| a[i] * b[i])
}

#[inline(always)]
fn minus(a: Lane) -> Lane {
    a.map(|v| -v)
}

/// `(ar + i ai) (br + i bi)`.
#[inline(always)]
fn mul<const FMA: bool>(ar: Lane, ai: Lane, br: Lane, bi: Lane) -> (Lane, Lane) {
    (
        madd::<FMA>(ar, br, minus(times(ai, bi))),
        madd::<FMA>(ar, bi, times(ai, br)),
    )
}

/// `(ar + i ai) (br - i bi)`.
#[inline(always)]
fn mul_conj<const FMA: bool>(ar: Lane, ai: Lane, br: Lane, bi: Lane) -> (Lane, Lane) {
    (
        madd::<FMA>(ar, br, times(ai, bi)),
        madd::<FMA>(ai, br, minus(times(ar, bi))),
    )
}

/// `x` as lanes.
#[inline(always)]
fn lanes(x: &[f32]) -> &[Lane] {
    x.as_chunks().0
}

/// `x` in four equal parts.
#[inline(always)]
fn quarters(x: &mut [f32]) -> [&mut [Lane]; 4] {
    let x = x.as_chunks_mut::<LANES>().0;
    let q = x.len() / 4;
    let (ab, cd) = x.split_at_mut(2 * q);
    let ((a, b), (c, d)) = (ab.split_at_mut(q), cd.split_at_mut(q));
    [a, &mut b[..q], &mut c[..q], &mut d[..q]]
}

#[inline(always)]
fn split4<const FMA: bool>(re: &mut [f32], im: &mut [f32], tw: &[[Vec<f32>; 2]; 3]) {
    let [ar, br, cr, dr] = quarters(re);
    let [ai, bi, ci, di] = quarters(im);
    let q = ar.len();
    let [[c1, s1], [c2, s2], [c3, s3]] =
        tw.each_ref().map(|t| t.each_ref().map(|t| &lanes(t)[..q]));
    for k in 0..q {
        let (t0r, t0i) = (add(ar[k], cr[k]), add(ai[k], ci[k]));
        let (t1r, t1i) = (sub(ar[k], cr[k]), sub(ai[k], ci[k]));
        let (t2r, t2i) = (add(br[k], dr[k]), add(bi[k], di[k]));
        // (b - d) times -i.
        let (t3r, t3i) = (sub(bi[k], di[k]), sub(dr[k], br[k]));
        (ar[k], ai[k]) = (add(t0r, t2r), add(t0i, t2i));
        (br[k], bi[k]) = mul::<FMA>(add(t1r, t3r), add(t1i, t3i), c1[k], s1[k]);
        (cr[k], ci[k]) = mul::<FMA>(sub(t0r, t2r), sub(t0i, t2i), c2[k], s2[k]);
        (dr[k], di[k]) = mul::<FMA>(sub(t1r, t3r), sub(t1i, t3i), c3[k], s3[k]);
    }
}

/// Undoes [`split4`], times 4.
#[inline(always)]
fn join4<const FMA: bool>(re: &mut [f32], im: &mut [f32], tw: &[[Vec<f32>; 2]; 3]) {
    let [ar, br, cr, dr] = quarters(re);
    let [ai, bi, ci, di] = quarters(im);
    let q = ar.len();
    let [[c1, s1], [c2, s2], [c3, s3]] =
        tw.each_ref().map(|t| t.each_ref().map(|t| &lanes(t)[..q]));
    for k in 0..q {
        let (p1r, p1i) = mul_conj::<FMA>(br[k], bi[k], c1[k], s1[k]);
        let (p2r, p2i) = mul_conj::<FMA>(cr[k], ci[k], c2[k], s2[k]);
        let (p3r, p3i) = mul_conj::<FMA>(dr[k], di[k], c3[k], s3[k]);
        let (t0r, t0i) = (add(ar[k], p2r), add(ai[k], p2i));
        let (t2r, t2i) = (sub(ar[k], p2r), sub(ai[k], p2i));
        let (t1r, t1i) = (add(p1r, p3r), add(p1i, p3i));
        // (p1 - p3) times i.
        let (t3r, t3i) = (sub(p3i, p1i), sub(p1r, p3r));
        (ar[k], ai[k]) = (add(t0r, t1r), add(t0i, t1i));
        (cr[k], ci[k]) = (sub(t0r, t1r), sub(t0i, t1i));
        (br[k], bi[k]) = (add(t2r, t3r), add(t2i, t3i));
        (dr[k], di[k]) = (sub(t2r, t3r), sub(t2i, t3i));
    }
}

#[inline(always)]
fn split2<const FMA: bool>(re: &mut [f32], im: &mut [f32], [c, s]: &[Vec<f32>; 2]) {
    let (re, im) = (re.as_chunks_mut::<LANES>().0, im.as_chunks_mut::<LANES>().0);
    let h = re.len() / 2;
    let ((ar, br), (ai, bi)) = (re.split_at_mut(h), im.split_at_mut(h));
    let (br, ai, bi, c, s) = (
        &mut br[..h],
        &mut ai[..h],
        &mut bi[..h],
        &lanes(c)[..h],
        &lanes(s)[..h],
    );
    for k in 0..h {
        let (dr, di) = (sub(ar[k], br[k]), sub(ai[k], bi[k]));
        (ar[k], ai[k]) = (add(ar[k], br[k]), add(ai[k], bi[k]));
        (br[k], bi[k]) = mul::<FMA>(dr, di, c[k], s[k]);
    }
}

/// Undoes [`split2`], times 2.
#[inline(always)]
fn join2<const FMA: bool>(re: &mut [f32], im: &mut [f32], [c, s]: &[Vec<f32>; 2]) {
    let (re, im) = (re.as_chunks_mut::<LANES>().0, im.as_chunks_mut::<LANES>().0);
    let h = re.len() / 2;
    let ((ar, br), (ai, bi)) = (re.split_at_mut(h), im.split_at_mut(h));
    let (br, ai, bi, c, s) = (
        &mut br[..h],
        &mut ai[..h],
        &mut bi[..h],
        &lanes(c)[..h],
        &lanes(s)[..h],
    );
    for k in 0..h {
        let (pr, pi) = mul_conj::<FMA>(br[k], bi[k], c[k], s[k]);
        (br[k], bi[k]) = (sub(ar[k], pr), sub(ai[k], pi));
        (ar[k], ai[k]) = (add(ar[k], pr), add(ai[k], pi));
    }
}

const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;

#[inline(always)]
fn add(a: Lane, b: Lane) -> Lane {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn sub(a: Lane, b: Lane) -> Lane {
    std::array::from_fn(|i| a[i] - b[i])
}

#[inline(always)]
fn half(a: Lane) -> Lane {
    std::array::from_fn(|i| a[i] * HALF)
}

/// Eight transforms of 8 points side by side: one in four, then one in two.
#[inline(always)]
fn split8(re: &mut [Lane; LANES], im: &mut [Lane; LANES]) {
    // In two: x[k] + x[k + 4], and their difference times exp(-2 pi i k / 8).
    let mut r = *re;
    let mut i = *im;
    for k in 0..4 {
        (r[k], r[k + 4]) = (add(re[k], re[k + 4]), sub(re[k], re[k + 4]));
        (i[k], i[k + 4]) = (add(im[k], im[k + 4]), sub(im[k], im[k + 4]));
    }
    (r[5], i[5]) = (half(add(r[5], i[5])), half(sub(i[5], r[5])));
    (r[6], i[6]) = (i[6], sub([0.0; LANES], r[6]));
    (r[7], i[7]) = (
        half(sub(i[7], r[7])),
        half(sub([0.0; LANES], add(r[7], i[7]))),
    );
    for g in [0, 4] {
        let (t0r, t0i) = (add(r[g], r[g + 2]), add(i[g], i[g + 2]));
        let (t1r, t1i) = (sub(r[g], r[g + 2]), sub(i[g], i[g + 2]));
        let (t2r, t2i) = (add(r[g + 1], r[g + 3]), add(i[g + 1], i[g + 3]));
        let (t3r, t3i) = (sub(i[g + 1], i[g + 3]), sub(r[g + 3], r[g + 1]));
        (re[g], im[g]) = (add(t0r, t2r), add(t0i, t2i));
        (re[g + 1], im[g + 1]) = (add(t1r, t3r), add(t1i, t3i));
        (re[g + 2], im[g + 2]) = (sub(t0r, t2r), sub(t0i, t2i));
        (re[g + 3], im[g + 3]) = (sub(t1r, t3r), sub(t1i, t3i));
    }
}

/// Undoes [`split8`], times 8.
#[inline(always)]
fn join8(re: &mut [Lane; LANES], im: &mut [Lane; LANES]) {
    let mut r = *re;
    let mut i = *im;
    for g in [0, 4] {
        let (t0r, t0i) = (add(re[g], re[g + 2]), add(im[g], im[g + 2]));
        let (t2r, t2i) = (sub(re[g], re[g + 2]), sub(im[g], im[g + 2]));
        let (t1r, t1i) = (add(re[g + 1], re[g + 3]), add(im[g + 1], im[g + 3]));
        let (t3r, t3i) = (sub(im[g + 3], im[g + 1]), sub(re[g + 1], re[g + 3]));
        (r[g], i[g]) = (add(t0r, t1r), add(t0i, t1i));
        (r[g + 2], i[g + 2]) = (sub(t0r, t1r), sub(t0i, t1i));
        (r[g + 1], i[g + 1]) = (add(t2r, t3r), add(t2i, t3i));
        (r[g + 3], i[g + 3]) = (sub(t2r, t3r), sub(t2i, t3i));
    }
    (r[5], i[5]) = (half(sub(r[5], i[5])), half(add(r[5], i[5])));
    (r[6], i[6]) = (sub([0.0; LANES], i[6]), r[6]);
    (r[7], i[7]) = (
        half(sub([0.0; LANES], add(r[7], i[7]))),
        half(sub(r[7], i[7])),
    );
    for k in 0..4 {
        (re[k], re[k + 4]) = (add(r[k], r[k + 4]), sub(r[k], r[k + 4]));
        (im[k], im[k + 4]) = (add(i[k], i[k + 4]), sub(i[k], i[k + 4]));
    }
}

/// Rows for columns. `AVX`: called where AVX2 is on.
#[inline(always)]
fn transpose<const AVX: bool>(x: &mut [Lane; LANES]) {
    #[cfg(target_arch = "x86_64")]
    if AVX {
        // SAFETY: AVX2 is on in the caller.
        unsafe { transpose_avx2(x) };
        return;
    }
    let y = *x;
    for (r, row) in x.iter_mut().enumerate() {
        *row = std::array::from_fn(|c| y[c][r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn transpose_avx2(x: &mut [Lane; LANES]) {
    use std::arch::x86_64::*;
    // SAFETY: each lane is eight floats.
    let v: [__m256; 8] = std::array::from_fn(|i| unsafe { _mm256_loadu_ps(x[i].as_ptr()) });
    let mut t = v;
    for i in 0..4 {
        t[2 * i] = _mm256_unpacklo_ps(v[2 * i], v[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_ps(v[2 * i], v[2 * i + 1]);
    }
    let mut u = t;
    for i in [0, 4] {
        u[i] = _mm256_shuffle_ps::<0x44>(t[i], t[i + 2]);
        u[i + 1] = _mm256_shuffle_ps::<0xee>(t[i], t[i + 2]);
        u[i + 2] = _mm256_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
        u[i + 3] = _mm256_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
    }
    for i in 0..4 {
        let (lo, hi) = (
            _mm256_permute2f128_ps::<0x20>(u[i], u[i + 4]),
            _mm256_permute2f128_ps::<0x31>(u[i], u[i + 4]),
        );
        // SAFETY: as above.
        unsafe {
            _mm256_storeu_ps(x[i].as_mut_ptr(), lo);
            _mm256_storeu_ps(x[i + 4].as_mut_ptr(), hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The product's upper half against a sum by hand, for the sizes used and
    /// both code paths.
    #[test]
    fn products_match_a_direct_sum() {
        for m in [64usize, 128, 1024, 8192] {
            let p = Plan::of(m);
            let mut seed = 7u32;
            let mut noise = |n: usize| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / 8_388_608.0 - 1.0
                    })
                    .collect()
            };
            let (x, h) = (noise(2 * m), noise(m));
            let mut both = Vec::new();
            for plain in [false, true] {
                let mut parts = [const { Vec::new() }; 4].map(|_: Vec<f32>| vec![0f32; m]);
                let [xr, xi, hr, hi] = &mut parts;
                if plain {
                    p.forward_with::<false>(&x, xr, xi);
                    p.forward_with::<false>(&h, hr, hi);
                } else {
                    p.forward(&x, xr, xi);
                    p.forward(&h, hr, hi);
                }
                for k in 0..m {
                    let (r, i) = (xr[k], xi[k]);
                    xr[k] = r * hr[k] - i * hi[k];
                    xi[k] = r * hi[k] + i * hr[k];
                }
                let mut out = vec![0f32; m];
                let scale = 1.0 / m as f32;
                if plain {
                    p.inverse_upper_with::<false>(xr, xi, &mut out, scale);
                } else {
                    p.inverse_upper(xr, xi, &mut out, scale);
                }
                both.push(out);
            }
            for j in (0..m).step_by(m / 64) {
                let want: f64 = (0..m)
                    .map(|i| f64::from(h[i]) * f64::from(x[m + j - i]))
                    .sum();
                for out in &both {
                    let off = (f64::from(out[j]) - want).abs() / (m as f64).sqrt();
                    assert!(off < 1e-6, "{m} points, sample {j}: off by {off}");
                }
            }
        }
    }
}
