//! The lane schedule ([`super::lanes`]) with AVX2: all 16 lanes of a round
//! in one vector of 16-bit values, byte for byte the reference's result.
//!
//! The scalar fast path ([`super::scalar_lanes`]) runs about 75 instructions
//! a lane step, and its rounds end in loops whose trip counts depend on the
//! data (which lanes step, get a byte, deliver), so the processor cannot run
//! ahead into the next round. Here a round has no branch that depends on
//! the data except the rare ones (a fragment header or end, the last block):
//!
//! - A lane's 32-bit state is kept as its two halves: every value a decode
//!   works on (slot, bucket start, frequency, offset, quotient) fits 16
//!   bits, so one vector does what 32-bit lanes need two for.
//! - The payload step (take the latched byte below 2^24, count it, decide
//!   whether the lane needs another) is a few vector selects.
//! - The symbol: a lane's model only changes at a fragment header, so each
//!   lane keeps its model's bucket starts, frequencies and reciprocals as
//!   columns ([`Columns`], [`Cols`]); the bucket is the last whose start is
//!   at or below the slot, found by 8 compares and selects across all lanes
//!   at once (no table lookup per symbol).
//! - The quotient inside the bucket: an offset `o` below 2^16 times
//!   `floor(2^16 / f)`, over 2^16, is short of `o / f` by less than one, so
//!   it is the quotient or one less; one step (remainder at or above the
//!   frequency: one more) makes it exact. For `f = 1` the reciprocal is
//!   2^16 - 1, short by less than one too.
//! - The byte hand-out: a lane's rank among the lanes that want a byte is a
//!   prefix sum of the want flags; the first `min(8, left in the input)`
//!   ranks get the next bytes, each its rank's byte (one shuffle).
//! - Delivered symbols are blended into `records` (16 or 32 bytes at once).

use super::{BUCKETS, Error, MODELS, ROUND_BYTES, Tables};
use std::arch::x86_64::*;

/// Flips a 16-bit value's top bit: unsigned order as signed order.
const FLIP: u16 = 0x8000;

/// One model's buckets as the vector decoder holds them: the slot before
/// the bucket's first (its top bit flipped, [`FLIP`]), frequency and
/// reciprocal per bucket. Bucket 0 (symbol 0, slots 1 .. f[0] - 1) starts at
/// 1 with frequency f[0] - 1 and reciprocal 0; unused buckets start at
/// 65536, past every slot. Reciprocals are floor(2^16 / f), and 2^16 - 1
/// for f = 1.
#[derive(Clone, Copy)]
pub(super) struct Columns {
    s: [u16; BUCKETS],
    f: [u16; BUCKETS],
    r: [u16; BUCKETS],
}

pub(super) fn columns(
    freq: &[[u32; BUCKETS]; MODELS],
    start: &[[u32; BUCKETS + 1]; MODELS],
) -> Box<[Columns; MODELS]> {
    let models: Vec<Columns> = (0..MODELS)
        .map(|m| {
            let mut c = Columns {
                s: [u16::MAX ^ FLIP; BUCKETS],
                f: [0; BUCKETS],
                r: [0; BUCKETS],
            };
            c.s[0] = FLIP;
            c.f[0] = freq[m][0].wrapping_sub(1) as u16;
            for k in 1..BUCKETS {
                if start[m][k] >= 1 << 16 {
                    continue;
                }
                // Bucket 0 is never empty: later ones start at 1 or above.
                c.s[k] = (start[m][k] - 1) as u16 ^ FLIP;
                c.f[k] = freq[m][k] as u16;
                c.r[k] = ((1u32 << 16) / freq[m][k]).min(0xffff) as u16;
            }
            c
        })
        .collect();
    match models.into_boxed_slice().try_into() {
        Ok(c) => c,
        Err(_) => unreachable!("one entry per model"),
    }
}

/// Whether this processor runs [`lanes`].
pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt")
}

/// [`super::lanes`] over a slice, 1-16 lanes, 1 or 2 symbols per lane per
/// block. The caller checks [`available`].
pub(super) fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    assert!(available(), "AVX2");
    // SAFETY: AVX2 and POPCNT are present (checked above).
    unsafe {
        match per {
            1 => lanes_avx2::<1>(t, widths, blocks, src, records),
            2 => lanes_avx2::<2>(t, widths, blocks, src, records),
            _ => Err(Error("unsupported lane layout")),
        }
    }
}

/// Each lane's model columns, transposed: `s[k][j]` is lane `j`'s bucket
/// `k` start, and so on.
#[repr(C, align(32))]
struct Cols {
    s: [[u16; 16]; BUCKETS],
    f: [[u16; 16]; BUCKETS],
    r: [[u16; 16]; BUCKETS],
}

impl Cols {
    fn set(&mut self, j: usize, c: &Columns) {
        for k in 0..BUCKETS {
            self.s[k][j] = c.s[k];
            self.f[k][j] = c.f[k];
            self.r[k][j] = c.r[k];
        }
    }
}

#[target_feature(enable = "avx2")]
fn spill(v: __m256i) -> [u16; 16] {
    let mut a = [0u16; 16];
    // SAFETY: 32 bytes written into a 32-byte array.
    unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), v) };
    a
}

#[target_feature(enable = "avx2")]
fn fill(a: &[u16; 16]) -> __m256i {
    // SAFETY: 32 bytes read from a 32-byte array.
    unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
}

/// 16-bit flags (0 or -1) as bytes, lane order.
#[target_feature(enable = "avx2")]
fn flags8(v: __m256i) -> __m128i {
    _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))
}

/// 16-bit values below 256 as bytes, lane order.
#[target_feature(enable = "avx2")]
fn bytes8(v: __m256i) -> __m128i {
    _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))
}

/// Byte flags as a bit a lane.
#[target_feature(enable = "avx2")]
fn bits(v: __m128i) -> u32 {
    _mm_movemask_epi8(v) as u32
}

/// # Safety
/// The processor has AVX2 and POPCNT.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn lanes_avx2<const PER: usize>(
    t: &Tables,
    widths: &[u8],
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let n = widths.len();
    assert!(
        (1..=16).contains(&n) && (1..=2).contains(&PER),
        "a lane layout"
    );
    let stride = n * PER;
    if records.len() < blocks * stride {
        return Err(Error("records do not match the block count"));
    }
    let models = &*t.columns;
    let mut cols = Cols {
        s: [[0; 16]; BUCKETS],
        f: [[0; 16]; BUCKETS],
        r: [[0; 16]; BUCKETS],
    };
    for j in 0..16 {
        cols.set(j, &models[0]);
    }
    let mut width = [0u8; 16];
    width[..n].copy_from_slice(widths);
    let mut phase = [0u8; 16];
    let mut long = 0u32;
    let zero = _mm256_setzero_si256();
    let zero8 = _mm_setzero_si128();
    let one = _mm256_set1_epi16(1);
    let flip = _mm256_set1_epi16(FLIP as i16);
    let low_hi = _mm256_set1_epi16(0x100);
    let base: [__m256i; BUCKETS] = std::array::from_fn(|k| _mm256_set1_epi16((1 << k) >> 1));
    let full = (1u32 << n) - 1;
    let lanes8: [u8; 16] = std::array::from_fn(|j| if j < n { 0xff } else { 0 });
    // SAFETY: 16 bytes read from a 16-byte array.
    let lanes8 = unsafe { _mm_loadu_si128(lanes8.as_ptr().cast()) };
    // The state's halves, and the payload bytes left (up to 65792: a high
    // half too).
    let (mut xh, mut xl) = (zero, zero);
    let (mut left, mut left_hi) = (zero, zero);
    let mut keep = _mm256_set1_epi16(-1);
    let mut has = zero;
    let mut need = _mm256_cvtepi8_epi16(lanes8);
    let mut stalled = zero;
    let mut payload = zero;
    let mut sym = zero8;
    let mut latch = zero8;
    let mut out = zero8;
    let mut done = zero8;
    let (mut left_blocks, mut odd) = (blocks, false);
    // The current block's first record byte.
    let mut first = 0usize;
    let (mut idle, mut next) = (0u32, 0usize);
    while left_blocks != 0 {
        // The step of every lane not stalled.
        let pay = _mm256_andnot_si256(stalled, payload);
        let head = _mm256_andnot_si256(stalled, _mm256_andnot_si256(payload, has));
        let below = _mm256_cmpeq_epi16(_mm256_srli_epi16(xh, 8), zero);
        let take = _mm256_and_si256(_mm256_and_si256(pay, has), below);
        let th = _mm256_or_si256(_mm256_slli_epi16(xh, 8), _mm256_srli_epi16(xl, 8));
        let tl = _mm256_or_si256(_mm256_slli_epi16(xl, 8), _mm256_cvtepu8_epi16(latch));
        let th = _mm256_blendv_epi8(xh, th, take);
        let tl = _mm256_blendv_epi8(xl, tl, take);
        // `take` is -1 where taken.
        let borrow = _mm256_and_si256(take, _mm256_cmpeq_epi16(left, zero));
        left = _mm256_add_epi16(left, take);
        left_hi = _mm256_add_epi16(left_hi, borrow);
        has = _mm256_andnot_si256(take, has);
        // At or below 2^24.
        let low = _mm256_or_si256(
            _mm256_cmpeq_epi16(_mm256_srli_epi16(th, 8), zero),
            _mm256_cmpeq_epi16(_mm256_or_si256(_mm256_xor_si256(th, low_hi), tl), zero),
        );
        let spent = _mm256_cmpeq_epi16(_mm256_or_si256(left, left_hi), zero);
        let end = _mm256_and_si256(_mm256_and_si256(pay, low), spent);
        let decoded = _mm256_andnot_si256(low, pay);
        // needs: no byte in hand, and payload left or the fragment over.
        let idle_lane = _mm256_or_si256(has, _mm256_andnot_si256(low, spent));
        need = _mm256_blendv_epi8(need, _mm256_cmpeq_epi16(idle_lane, zero), pay);
        // The symbol (every lane; kept where the state is above 2^24).
        let slot = _mm256_xor_si256(tl, flip);
        let slot1 = _mm256_sub_epi16(slot, one);
        // SAFETY: rows of 16 aligned 16-bit values.
        let row = |a: &[u16; 16]| unsafe { _mm256_load_si256(a.as_ptr().cast()) };
        let mut offset = _mm256_sub_epi16(slot1, row(&cols.s[0]));
        let mut f = row(&cols.f[0]);
        let mut r = zero;
        let mut b = zero;
        for k in 1..BUCKETS {
            let s = row(&cols.s[k]);
            // Starts ascend: the last bucket starting at or below the slot,
            // and the smallest offset (one before a start wraps round to
            // more than the slot).
            let m = _mm256_cmpgt_epi16(slot, s);
            offset = _mm256_min_epu16(offset, _mm256_sub_epi16(slot1, s));
            f = _mm256_blendv_epi8(f, row(&cols.f[k]), m);
            r = _mm256_blendv_epi8(r, row(&cols.r[k]), m);
            b = _mm256_blendv_epi8(b, base[k], m);
        }
        // Slot 0, which no valid stream reaches: symbol 0 at offset -1.
        let slot0 = _mm256_cmpeq_epi16(tl, zero);
        offset = _mm256_or_si256(offset, slot0);
        let q = _mm256_mulhi_epu16(offset, r);
        let rem = _mm256_sub_epi16(offset, _mm256_mullo_epi16(q, f));
        let fix = _mm256_andnot_si256(slot0, _mm256_cmpeq_epi16(_mm256_max_epu16(rem, f), rem));
        let q = _mm256_sub_epi16(q, fix);
        let rem = _mm256_sub_epi16(rem, _mm256_and_si256(f, fix));
        // (x >> 16) * f + rem in halves (a remainder of -1 has high half -1).
        let nl = _mm256_add_epi16(_mm256_mullo_epi16(th, f), rem);
        let no_carry = _mm256_cmpeq_epi16(_mm256_max_epu16(nl, rem), nl);
        let nh = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mulhi_epu16(th, f), one),
            _mm256_add_epi16(no_carry, slot0),
        );
        let ends = _mm256_movemask_epi8(end);
        let (x0h, x0l) = (xh, xl);
        xh = _mm256_blendv_epi8(th, nh, decoded);
        xl = _mm256_blendv_epi8(tl, nl, decoded);
        let decoded8 = flags8(decoded);
        sym = _mm_blendv_epi8(sym, bytes8(_mm256_add_epi16(b, q)), decoded8);
        out = _mm_or_si128(out, decoded8);
        if ends != 0 {
            // The fragment ends; a byte read in this step does not reach the
            // carried state.
            xh = _mm256_blendv_epi8(xh, _mm256_and_si256(x0h, keep), end);
            xl = _mm256_blendv_epi8(xl, _mm256_and_si256(x0l, keep), end);
            payload = _mm256_andnot_si256(end, payload);
            let mut e = bits(flags8(end));
            while e != 0 {
                let j = e.trailing_zeros() as usize & 15;
                e &= e - 1;
                phase[j] = 0;
            }
        }
        if _mm256_testz_si256(head, head) == 0 {
            // Header, length and length-high bytes: a few per fragment.
            let mut headers = bits(flags8(head));
            let mut py = spill(payload);
            let (mut lf, mut lh, mut kp) = (spill(left), spill(left_hi), spill(keep));
            let mut lt = [0u8; 16];
            // SAFETY: 16 bytes written into a 16-byte array.
            unsafe { _mm_storeu_si128(lt.as_mut_ptr().cast(), latch) };
            has = _mm256_andnot_si256(head, has);
            need = _mm256_or_si256(need, head);
            while headers != 0 {
                let j = headers.trailing_zeros() as usize & 15;
                headers &= headers - 1;
                let bit = 1u32 << j;
                let byte = lt[j];
                let count = match phase[j] {
                    0 => {
                        let group = width[j].wrapping_sub(byte >> 6);
                        let model = group.wrapping_mul(16).wrapping_add(byte & 15);
                        cols.set(j, &models[usize::from(model) & (MODELS - 1)]);
                        kp[j] = if byte & 0x10 != 0 { 0 } else { !0 };
                        long = long & !bit | u32::from(byte & 0x20 != 0) << j;
                        phase[j] = 1;
                        0
                    }
                    1 if long & bit != 0 => {
                        phase[j] = 2;
                        u32::from(byte)
                    }
                    1 => {
                        phase[j] = 3;
                        py[j] = !0;
                        u32::from(byte) + 1
                    }
                    _ => {
                        phase[j] = 3;
                        py[j] = !0;
                        (u32::from(byte) << 8 | u32::from(lf[j])) + 257
                    }
                };
                (lf[j], lh[j]) = (count as u16, (count >> 16) as u16);
            }
            (payload, keep) = (fill(&py), fill(&kp));
            (left, left_hi) = (fill(&lf), fill(&lh));
        }
        // Bytes to the lanes that want one, in lane order, at most 8.
        let waiting = _mm_and_si128(out, done);
        let want = _mm_andnot_si128(waiting, flags8(need));
        // Minus the wanting lanes up to and with each, then the rank: that
        // many less one.
        let p = _mm_add_epi8(want, _mm_slli_si128(want, 1));
        let p = _mm_add_epi8(p, _mm_slli_si128(p, 2));
        let p = _mm_add_epi8(p, _mm_slli_si128(p, 4));
        let p = _mm_add_epi8(p, _mm_slli_si128(p, 8));
        let rank = _mm_xor_si128(p, _mm_set1_epi8(-1));
        let wants = bits(want).count_ones() as usize;
        let (chunk, granted, starved, taken);
        if let Some(c) = src.get(next..next + ROUND_BYTES) {
            // SAFETY: 8 bytes read from an 8-byte slice.
            chunk = unsafe { _mm_loadl_epi64(c.as_ptr().cast()) };
            granted = _mm_and_si128(want, _mm_cmpgt_epi8(_mm_set1_epi8(8), rank));
            // A lane after the eighth byte saw the round's budget spent.
            starved = _mm_andnot_si128(granted, want);
            taken = wants.min(ROUND_BYTES);
        } else {
            let budget = src.len() - next;
            let mut c = [0u8; ROUND_BYTES];
            c[..budget].copy_from_slice(&src[next..]);
            chunk = _mm_cvtsi64_si128(i64::from_le_bytes(c));
            granted = _mm_and_si128(want, _mm_cmpgt_epi8(_mm_set1_epi8(budget as i8), rank));
            starved = zero8;
            taken = wants.min(budget);
        }
        next += taken;
        latch = _mm_blendv_epi8(latch, _mm_shuffle_epi8(chunk, rank), granted);
        has = _mm256_or_si256(has, _mm256_cvtepi8_epi16(granted));
        let stall = _mm_or_si128(waiting, starved);
        stalled = _mm256_cvtepi8_epi16(stall);
        let delivering = _mm_andnot_si128(stall, out);
        out = _mm_and_si128(out, stall);
        // Each lane's symbol at its place in the block: lane j at j * PER
        // (one more for a block's second round of symbols).
        if let Some(at) = records.get_mut(first..first + 16 * PER) {
            let at = at.as_mut_ptr();
            if PER == 1 {
                // SAFETY: 16 bytes inside `records` (checked above).
                unsafe {
                    let old = _mm_loadu_si128(at.cast());
                    _mm_storeu_si128(at.cast(), _mm_blendv_epi8(old, sym, delivering));
                }
            } else {
                let half = _mm256_set1_epi16(if odd { 0xff00u16 as i16 } else { 0xff });
                let mask = _mm256_and_si256(_mm256_cvtepi8_epi16(delivering), half);
                let wide = _mm256_cvtepu8_epi16(sym);
                let both = _mm256_or_si256(wide, _mm256_slli_epi16(wide, 8));
                // SAFETY: 32 bytes inside `records` (checked above).
                unsafe {
                    let old = _mm256_loadu_si256(at.cast());
                    _mm256_storeu_si256(at.cast(), _mm256_blendv_epi8(old, both, mask));
                }
            }
        } else {
            let mut sb = [0u8; 16];
            // SAFETY: 16 bytes into a 16-byte array.
            unsafe { _mm_storeu_si128(sb.as_mut_ptr().cast(), sym) };
            let mut d = bits(delivering);
            while d != 0 {
                let j = d.trailing_zeros() as usize & 15;
                d &= d - 1;
                records[first + j * PER + usize::from(odd)] = sb[j];
            }
        }
        done = _mm_or_si128(done, delivering);
        let complete = bits(done) == full;
        let whole = complete & (PER == 1 || odd);
        odd ^= complete & (PER == 2);
        first += if whole { stride } else { 0 };
        left_blocks -= usize::from(whole);
        done = _mm_andnot_si128(_mm_set1_epi8(-i8::from(complete)), done);
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if bits(_mm_or_si128(granted, delivering)) != 0 {
            0
        } else {
            idle + 1
        };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}
