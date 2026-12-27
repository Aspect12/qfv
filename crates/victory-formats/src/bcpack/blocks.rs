//! The block stage ([`super::unpack_records`]): records into blocks, byte
//! for byte what its first version (`reference.rs`, kept for the tests) makes.
//!
//! Three things make it quick, none of them tied to a processor:
//!
//! - A block's indices are kept packed (16 fields of 2, 3 or 4 bits in one
//!   `u64`), so adding the residuals to the reference's, mapping them to
//!   the block's codes and writing them out are a few word operations, not
//!   a loop over 16 bytes each.
//! - The history is a ring of 256 blocks that starts out holding the
//!   dictionary where blocks -1 to -255 would be ([`seeded`]), and the
//!   current block's own place is cleared before the references are read:
//!   distance 0 (no reference), a block, and a dictionary entry are all one
//!   masked index, without a branch the data decides.
//! - What a BC7 control code or a BC6H mode says about a block (precisions,
//!   where each field goes, which index bits are left out) is worked out
//!   once per code ([`Code`], [`Shape`], [`BC6_PUTS`]).

use super::{
    ANCHOR2, ANCHOR3A, ANCHOR3B, BC6_BITS, BC6_CODE, BC6_LAYOUT, BC7_INDEX, Bc6Ep, Bc6Ix, Bc7Ep,
    Bc7Ix, DICTIONARY, Error, HISTORY, Plain, Tables, bc6_index_bits, bc7_precision,
    pbit_slot_packed, pbits, references, wide, zigzag16,
};

/// The bytes 1 of a word.
const BYTES: u64 = 0x0101_0101_0101_0101;
/// The nibbles 1 of a word.
const NIBBLES: u64 = 0x1111_1111_1111_1111;
/// The top bits of 16 fields of 2 and of 3 bits.
const TOP2: u64 = 0xaaaa_aaaa;
const TOP3: u64 = LOW3 << 2;
/// The low bits of 16 fields of 3 bits.
const LOW3: u64 = 0o1111_1111_1111_1111;

fn bytes8(s: &[u8], at: usize) -> &[u8; 8] {
    s[at..].first_chunk().unwrap_or(&[0; 8])
}

fn u64_at(s: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(*bytes8(s, at))
}

/// Field by field sums, each modulo its width; `top` is the fields' top bits.
fn add_fields(a: u64, b: u64, top: u64) -> u64 {
    (a & !top).wrapping_add(b & !top) ^ ((a ^ b) & top)
}

/// Zigzag residuals (0, -1, 1, -2, ...) byte by byte.
fn zigzag_bytes(v: u64) -> u64 {
    (v >> 1 & (BYTES * 0x7f)) ^ (v & BYTES).wrapping_mul(0xff)
}

/// The history as block 0 finds it: dictionary entry `k` where block
/// `-1 - k` would be. Place 0 is the first block's own.
fn seeded<T: Copy + Default>(entries: impl Iterator<Item = T>) -> Box<[T; HISTORY]> {
    let mut ring = Box::new([T::default(); HISTORY]);
    for (k, e) in entries.take(DICTIONARY).enumerate() {
        ring[HISTORY - 1 - k] = e;
    }
    ring
}

/// The block stage's own form of the tables.
pub(super) struct Packed {
    bc1: Box<[PlainEntry; HISTORY]>,
    bc3: Box<[PlainEntry; HISTORY]>,
    bc4: Box<[PlainEntry; HISTORY]>,
    bc5: Box<[PlainEntry; HISTORY]>,
    bc6: Box<[Bc6Entry; HISTORY]>,
    bc7: Box<[Bc7Entry; HISTORY]>,
    /// The 3-bit index ranks with a symbol's two residuals side by side.
    rank3a: [u8; 64],
    rank4: [u8; 64],
    rank5: [u8; 64],
    /// The BC7 control codes, without and with the p-bit fix
    /// ([`super::pbit_fix`]), each made when first used.
    codes: [std::sync::OnceLock<Codes>; 2],
}

impl Packed {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        bc1: &[Plain],
        bc3: &[Plain],
        bc4: &[Plain],
        bc5: &[Plain],
        bc6: &[(Bc6Ep, Bc6Ix)],
        bc7: &[(Bc7Ep, Bc7Ix)],
        [rank3a, rank4, rank5]: [&[u8; 64]; 3],
    ) -> Packed {
        let pair = |rank: &[u8; 64]| rank.map(|v| v & 7 | (v >> 4 & 7) << 3);
        Packed {
            bc1: seeded(bc1.iter().map(|p| PlainEntry {
                ep: u64::from_le_bytes(p.ep) & BC1_EP,
                a: pack(&p.ix[..16], 2),
                b: 0,
            })),
            bc3: seeded(bc3.iter().map(|p| {
                let e = p.ep;
                PlainEntry {
                    ep: u64::from_le_bytes([e[0], e[3], e[1], e[4], e[2], e[5], e[6], e[7]])
                        & BC3_EP,
                    a: pack(&p.ix[..16], 3),
                    b: pack(&p.ix[16..], 2),
                }
            })),
            bc4: seeded(bc4.iter().map(|p| PlainEntry {
                ep: u64::from_le_bytes(p.ep) & 0xffff,
                a: pack(&p.ix[..16], 3),
                b: 0,
            })),
            bc5: seeded(bc5.iter().map(|p| PlainEntry {
                ep: u64::from_le_bytes(p.ep) & 0xffff_ffff,
                a: pack(&p.ix[..16], 3),
                b: pack(&p.ix[16..], 3),
            })),
            bc6: seeded(bc6.iter().map(|(e, i)| Bc6Entry {
                e: e.e,
                ix: left_aligned(&i.ix, bc6_index_bits(i.mode)),
            })),
            bc7: seeded(bc7.iter().map(|(e, i)| {
                let subsets = usize::from((e.ctrl & 0xff) >> 6);
                let mut rows = e.rows;
                for k in subsets.max(1)..3 {
                    rows[k] = rows[0];
                }
                Bc7Entry {
                    rows,
                    ix: [0, 1].map(|set| left_aligned(&i.ix[set], i.bits[set])),
                }
            })),
            rank3a: pair(rank3a),
            rank4: pair(rank4),
            rank5: pair(rank5),
            codes: Default::default(),
        }
    }
}

/// 16 indices' low `bits` bits, side by side.
fn pack(ix: &[u8], bits: u32) -> u64 {
    ix.iter().enumerate().fold(0, |acc, (p, &v)| {
        acc | (u64::from(v) & ((1 << bits) - 1)) << (bits * p as u32)
    })
}

/// 16 signed indices of `bits` bits, the top four bits of each, left-aligned
/// in a nibble (0 for no bits or more than 16, which count as no reference).
/// No more are needed: a sum is cut to at most 4 bits, and the residual
/// added has nothing below them that could carry.
fn left_aligned(ix: &[i16; 16], bits: u8) -> u64 {
    if !(1..=16).contains(&bits) {
        return 0;
    }
    ix.iter().enumerate().fold(0, |acc, (p, &v)| {
        acc | u64::from((v as u16) << (16 - bits) >> 12) << (4 * p)
    })
}

// BC1, BC3, BC4, BC5.

/// A block of the plain formats: endpoints a byte each (BC3's colour
/// channels in the record's order: both endpoints' red, green, blue), and
/// up to two sets of packed indices.
#[derive(Clone, Copy, Default)]
pub(super) struct PlainEntry {
    ep: u64,
    a: u64,
    b: u64,
}

/// The endpoints' bits.
const BC1_EP: u64 = 0x1f3f_1f1f_3f1f;
const BC3_EP: u64 = 0xffff_1f1f_3f3f_1f1f;

/// A run of blocks: `make` turns a record and the references into the block
/// the history keeps, `write` that into bytes.
fn plain<const S: usize, const B: usize>(
    records: &[u8],
    out: &mut [u8],
    seed: &[PlainEntry; HISTORY],
    paired: bool,
    make: impl Fn(&[u8; S], u64, &PlainEntry) -> PlainEntry,
    write: impl Fn(&PlainEntry) -> [u64; 2],
) {
    let mut ring = *seed;
    let records = records.as_chunks::<S>().0;
    let out = out.as_chunks_mut::<B>().0;
    for (i, (s, block)) in records.iter().zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, paired);
        ring[i % HISTORY] = PlainEntry::default();
        let ep = ring[i.wrapping_sub(ep_ref) % HISTORY].ep;
        let v = make(s, ep, &ring[i.wrapping_sub(ix_ref) % HISTORY]);
        ring[i % HISTORY] = v;
        let [lo, hi] = write(&v);
        for (to, word) in block.as_chunks_mut::<8>().0.iter_mut().zip([lo, hi]) {
            *to = word.to_le_bytes();
        }
    }
}

/// Endpoint residuals (zigzag, a byte each) on the reference's.
fn endpoints(residual: u64, reference: u64, mask: u64) -> u64 {
    add_fields(zigzag_bytes(residual), reference, BYTES << 7) & mask
}

/// 2-bit index residuals: one symbol per 2x2 quad, the quad's upper two
/// pixels in its rank's low nibble, the lower two (a row, 8 bits, on) in
/// the high one.
fn quads(rank: &[u8; 256], s: [u8; 4]) -> u64 {
    let [a, b, c, d] = s.map(|sym| u64::from(rank[usize::from(sym)]));
    let (left, right) = (a | c << 16, b | d << 16);
    let rows = |v: u64| v & 0x000f_000f | (v & 0x00f0_00f0) << 4;
    rows(left) | rows(right) << 4
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8; 8]) -> u64 {
    let r = |k: usize| u64::from(rank[usize::from(s[k] & 63)]) << (6 * k);
    r(0) | r(1) | r(2) | r(3) | r(4) | r(5) | r(6) | r(7)
}

/// 16 indices along the endpoint line -> BC1 codes: 0, 2, 3, 1.
fn bc1_codes(ix: u64) -> u64 {
    let high = ix >> 1 & 0x5555_5555;
    high | (high ^ (ix & 0x5555_5555)) << 1
}

/// 16 indices along the endpoint line -> BC4 codes: 0, 2, 3, ... 7, 1. That
/// is one more, but for 0 and 7, whose sum's low bit is the other way round.
fn bc4_codes(ix: u64) -> u64 {
    let t = ix ^ ix >> 1;
    let ends = !(t | t >> 1) & LOW3;
    add_fields(ix, LOW3, TOP3) ^ ends
}

/// A BC4 half: endpoints are kept 128 below their stored value.
fn bc4_word(ep: u64, ix: u64) -> u64 {
    (ep & 0xffff ^ 0x8080) | bc4_codes(ix) << 16
}

pub(super) fn bc1(records: &[u8], out: &mut [u8], t: &Tables) {
    plain::<12, 8>(
        records,
        out,
        &t.packed.bc1,
        false,
        |s, ep, r| PlainEntry {
            ep: endpoints(u64_at(s, 2), ep, BC1_EP),
            a: add_fields(quads(&t.rank1, [s[8], s[9], s[10], s[11]]), r.a, TOP2),
            b: 0,
        },
        |v| {
            let e = |k: u32| v.ep >> (8 * k) & 0xff;
            let c0 = e(0) << 11 | e(1) << 5 | e(2);
            let c1 = e(3) << 11 | e(4) << 5 | e(5);
            [c0 | c1 << 16 | bc1_codes(v.a) << 32, 0]
        },
    );
}

pub(super) fn bc3(records: &[u8], out: &mut [u8], t: &Tables) {
    plain::<24, 16>(
        records,
        out,
        &t.packed.bc3,
        true,
        |s, ep, r| {
            let alpha = u64::from(u16::from_le_bytes([s[4], s[5]])) << 48;
            let [_, _, _, _, _, _, a @ .., _, _, _, _, _, _, _, _, _, _] = s;
            PlainEntry {
                ep: endpoints(u64_at(s, 14) & 0xffff_ffff_ffff | alpha, ep, BC3_EP),
                a: add_fields(pairs(&t.packed.rank3a, a), r.a, TOP3),
                b: add_fields(quads(&t.rank3c, [s[20], s[21], s[22], s[23]]), r.b, TOP2),
            }
        },
        |v| {
            // Red, green, blue of endpoint 0 on the even bytes, 1 on the odd.
            let e = |k: u32| v.ep >> (8 * k) & 0xff;
            let c0 = e(0) << 11 | e(2) << 5 | e(4);
            let c1 = e(1) << 11 | e(3) << 5 | e(5);
            [
                bc4_word(v.ep >> 48, v.a),
                c0 | c1 << 16 | bc1_codes(v.b) << 32,
            ]
        },
    );
}

pub(super) fn bc4(records: &[u8], out: &mut [u8], t: &Tables) {
    plain::<12, 8>(
        records,
        out,
        &t.packed.bc4,
        false,
        |s, ep, r| {
            let [_, _, _, _, ix @ ..] = s;
            PlainEntry {
                ep: endpoints(u64_at(s, 2), ep, 0xffff),
                a: add_fields(pairs(&t.packed.rank4, ix), r.a, TOP3),
                b: 0,
            }
        },
        |v| [bc4_word(v.ep, v.a), 0],
    );
}

pub(super) fn bc5(records: &[u8], out: &mut [u8], t: &Tables) {
    plain::<24, 16>(
        records,
        out,
        &t.packed.bc5,
        true,
        |s, ep, r| {
            let (ix, _) = s[8..].as_chunks::<8>();
            PlainEntry {
                ep: endpoints(u64_at(s, 4), ep, 0xffff_ffff),
                a: add_fields(pairs(&t.packed.rank5, &ix[0]), r.a, TOP3),
                b: add_fields(pairs(&t.packed.rank5, &ix[1]), r.b, TOP3),
            }
        },
        |v| [bc4_word(v.ep, v.a), bc4_word(v.ep >> 16, v.b)],
    );
}

// Indices of BC6H and BC7.

/// 8 record bytes -> 16 index residuals, a nibble each: a byte's even and
/// odd bits are two zigzag-coded values, the odd one first but in the last
/// two bytes.
fn index_residuals(v: u64) -> u64 {
    // Each byte's even bits to its low nibble, its odd ones to its high one.
    let t = (v ^ v >> 1) & 0x2222_2222_2222_2222;
    let v = v ^ t ^ t << 1;
    let t = (v ^ v >> 2) & 0x0c0c_0c0c_0c0c_0c0c;
    let v = v ^ t ^ t << 2;
    let low = BYTES * 15;
    let swapped = (v & low) << 4 | v >> 4 & low;
    let tail = 0xffff << 48;
    let v = swapped & !tail | v & tail;
    (v >> 1 & (NIBBLES * 7)) ^ (v & NIBBLES).wrapping_mul(15)
}

/// How a set of 16 indices is coded.
#[derive(Clone, Copy)]
struct Set {
    /// 4 less the index bits.
    shift: u32,
    /// The top `4 - shift` bits of each nibble.
    mask: u64,
}

/// The index bits a block leaves out (its anchors' top bits), the highest
/// first; past them 63, the bit the first one's removal leaves clear.
type Drops = [u8; 3];

/// `anchors`: a bit per pixel whose top bit is left out, 1 to 3 of them.
const fn drops(bits: u32, anchors: u32) -> Drops {
    let mut drops = [63; 3];
    let (mut p, mut k) = (16, 0);
    while p > 0 && bits > 0 {
        p -= 1;
        if anchors >> p & 1 != 0 {
            drops[k] = (bits * p + bits - 1) as u8;
            k += 1;
        }
    }
    drops
}

impl Set {
    const fn new(bits: u32) -> Set {
        Set {
            shift: 4 - bits,
            mask: NIBBLES * (0xf0 >> bits & 0xf),
        }
    }

    /// Residuals on the reference's indices, both left-aligned in nibbles.
    fn add(&self, residuals: u64, reference: u64) -> u64 {
        add_fields(residuals << self.shift & self.mask, reference, NIBBLES << 3) & self.mask
    }

    /// The indices ([`Set::add`]'s) as the block holds them.
    fn code(&self, ix: u64, drops: &Drops) -> u64 {
        let bits = 4 - self.shift;
        // Right-aligned, then neighbours moved together, twice as many each
        // time.
        let v = ix >> self.shift;
        let m = BYTES * 15;
        let v = v & m | (v >> 4 & m) << bits;
        let m = 0x00ff_00ff_00ff_00ff;
        let v = v & m | (v >> 8 & m) << (2 * bits);
        let m = 0x0000_ffff_0000_ffff;
        let v = v & m | (v >> 16 & m) << (4 * bits);
        let mut v = v & 0xffff_ffff | v >> 32 << (8 * bits);
        for at in drops {
            let below = (1u64 << (at & 63)) - 1;
            v = v & below | v >> 1 & !below;
        }
        v
    }
}

// BC7.

/// A BC7 block of the history. Rows past the block's subsets repeat the
/// first one (a block with more subsets builds on it), indices are
/// left-aligned in nibbles.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
pub(super) struct Bc7Entry {
    rows: [[u16; 8]; 3],
    ix: [u64; 2],
}

/// A BC7 control code: what its partition decides, and its [`Shape`]. Kept
/// small, so that the codes a texture mixes stay in the nearest cache.
#[derive(Clone, Copy)]
pub(super) struct Code {
    used: bool,
    /// The code's low byte: its place in the shapes.
    shape: u8,
    /// The block's bits before the endpoints.
    head: u16,
    drops: [Drops; 2],
}

/// The codes and their shapes.
pub(super) struct Codes {
    codes: Vec<Code>,
    shapes: Vec<Shape>,
}

impl Codes {
    fn new(ctrl7: &[u16; 512]) -> Codes {
        Codes {
            codes: ctrl7.iter().map(|&ctrl| Code::new(ctrl)).collect(),
            shapes: (0..256).map(Shape::new).collect(),
        }
    }
}

/// What a BC7 block's mode, rotation, index choice and subset count (a
/// control code's low byte) say about it. Every shift is below 128: a field
/// that would start past the block is masked out instead.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    /// Rows 1 and 2: all ones where the block has them.
    has: [u16; 2],
    /// Per column, a residual's lowest bit (0: the record has none there, as
    /// for three subsets' fourth channel) and the precision's bits.
    unit: [u16; 8],
    mask: [u16; 8],
    /// Per row and column, 2^bits of its field: the high half of a product
    /// with it is the field (0: the block has none there).
    field: [[u16; 8]; 3],
    /// 1 and 2^bits per channel: what brings its two endpoints together.
    join: [u16; 8],
    /// Per channel: an endpoint pair's bits.
    pair: [u64; 4],
    /// Where the four channels go; then the p-bits, the two index sets and
    /// (at 0) the head.
    at: [[u64; 4]; 2],
    /// The p-bits: the column of the first endpoint, its bit, bits per row,
    /// whether the second endpoint has its own, and which bits exist.
    p_column: usize,
    p_bit: u32,
    p_row: u32,
    p_second: u64,
    p_mask: u64,
    sets: [Set; 2],
    set_mask: [u64; 2],
    /// Bits of the whole block (128 for every code of the title's).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) bits: u32,
}

impl Code {
    fn new(ctrl: u16) -> Code {
        let mode = ctrl & 7;
        let part = ctrl >> 8 & 63;
        let rot = ctrl >> 3 & 3;
        let after = match mode {
            0 => part & 15,
            1 | 2 | 3 | 7 => part,
            4 => rot | (ctrl >> 5 & 1) << 2,
            5 => rot,
            _ => 0,
        };
        // Pixel 0 and each further subset's anchor lose their top bit.
        let part = usize::from(part);
        let anchors: u32 = match (ctrl & 0xff) >> 6 {
            2 => 1 | 1 << ANCHOR2[part],
            3 => 1 | 1 << ANCHOR3A[part] | 1 << ANCHOR3B[part],
            _ => 1,
        };
        Code {
            used: ctrl != 0,
            shape: ctrl as u8,
            head: 1 << mode | after << (mode + 1),
            drops: BC7_INDEX[usize::from(mode)].map(|bits| drops(bits.into(), anchors)),
        }
    }
}

impl Shape {
    pub(super) fn new(ctrl: u16) -> Shape {
        let mode = ctrl & 7;
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let rot = usize::from(ctrl >> 3 & 3);
        let prec = bc7_precision(ctrl);
        let p_slot = pbit_slot_packed(ctrl);
        let header = match mode {
            0 => 4,
            1 | 2 | 3 | 7 => 6,
            4 => 3,
            5 => 2,
            _ => 0,
        };
        let mut at = u32::from(mode) + 1 + header;
        // Where the next `n` bits go, and whether they start in the block.
        let mut place = |n: u32| {
            let here = at;
            at += n;
            if here < 128 { (here, !0) } else { (0, 0u64) }
        };
        let mut c = Shape {
            has: [1, 2].map(|k| if k < subsets { !0 } else { 0 }),
            unit: [0; 8],
            mask: [0; 8],
            field: [[0; 8]; 3],
            join: [1; 8],
            pair: [0; 4],
            at: [[0; 4]; 2],
            p_column: 0,
            p_bit: 0,
            p_row: 0,
            p_second: 0,
            p_mask: 0,
            sets: [Set::new(0); 2],
            set_mask: [0; 2],
            bits: 0,
        };
        if subsets > 0 {
            for ch in 0..4 {
                let p = u32::from(prec[ch]);
                if p > 0 {
                    if subsets < 3 || ch < 3 {
                        c.unit[2 * ch..][..2].fill(1 << (16 - p));
                    }
                    c.mask[2 * ch..][..2].fill(0xffff << (16 - p));
                }
            }
        }
        // Rotation swaps alpha with a channel, in the stored order too.
        let mut order = [0, 1, 2, 3];
        if rot != 0 {
            order.swap(3, rot - 1);
        }
        for ch in order {
            if prec[ch] == 0 {
                continue;
            }
            let n = u32::from(prec[ch]) - u32::from(Some(ch) == p_slot);
            let (to, in_block) = place(2 * subsets as u32 * n);
            if in_block != 0 {
                for row in &mut c.field[..subsets] {
                    row[2 * ch..][..2].fill(1 << n);
                }
            }
            c.join[2 * ch + 1] = 1 << n;
            (c.pair[ch], c.at[0][ch]) = (2 * u64::from(n), to.into());
        }
        // Mode 1 shares a p-bit per subset (endpoint 0's); the others have
        // one per endpoint.
        let shared = mode == 1;
        let count = match mode {
            1 => subsets,
            m if pbits(m) => 2 * subsets,
            _ => 0,
        } as u32;
        let ch = p_slot.unwrap_or(0);
        let (to, in_block) = place(count);
        c.p_column = 2 * ch;
        // (A channel of no bits holds zeros.)
        c.p_bit = (16 - u32::from(prec[ch])) & 15;
        c.p_row = if shared { 1 } else { 2 };
        c.p_second = u64::from(!shared);
        c.p_mask = ((1 << count) - 1) & in_block;
        c.at[1][0] = to.into();
        // An index a subset is stored a bit short (at its anchor; no two of
        // a partition's fall together).
        let short = subsets.max(1) as u32;
        let written: &[usize] = match mode {
            4 => &[1, 0],
            5 => &[0, 1],
            _ => &[0],
        };
        for &set in written {
            let bits = u32::from(BC7_INDEX[usize::from(mode)][set]);
            c.sets[set] = Set::new(bits);
            let (to, in_block) = place(16 * bits - short);
            (c.at[1][1 + set], c.set_mask[set]) = (to.into(), in_block);
        }
        c.bits = at;
        c
    }
}

/// A row's endpoints: the residuals of 8 record bytes on the reference's.
/// (Plain loops over arrays, here and below: the compiler makes each a few
/// vector instructions.)
#[inline(always)]
fn row(stored: &[u8; 8], reference: &[u16; 8], c: &Shape) -> [u16; 8] {
    // A precision is at most 8 bits, a residual's lowest bit at least bit 8:
    // the residual's low byte is all that counts.
    let mut row = [0; 8];
    for k in 0..8 {
        let v = u16::from(stored[k]);
        let residual = (v >> 1 ^ (v & 1).wrapping_neg()).wrapping_mul(c.unit[k]);
        row[k] = (reference[k] & c.mask[k]).wrapping_add(residual);
    }
    row
}

/// `row` where the block has it (`has` all ones), else its first one.
#[inline(always)]
fn row_or(row: [u16; 8], first: &[u16; 8], has: u16) -> [u16; 8] {
    let mut out = [0; 8];
    for k in 0..8 {
        out[k] = row[k] & has | first[k] & !has;
    }
    out
}

/// Eight bit fields, each from bit `at` (below 128) of a block's two words
/// on, cut at its end.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn put(bits: &[[u64; 4]; 2], at: &[[u64; 4]; 2]) -> [u64; 2] {
    use std::arch::x86_64::*;
    let mut out = [0u64; 2];
    // SAFETY: the build has AVX2; 32-byte arrays read, a 16-byte one written.
    unsafe {
        let load = |v: &[u64; 4]| _mm256_loadu_si256(v.as_ptr().cast());
        let word = _mm256_set1_epi64x(64);
        let place = |k: usize| {
            let (bits, at) = (load(&bits[k]), load(&at[k]));
            // A shift of 64 or more (or below 0) leaves nothing: whichever
            // do not apply.
            let low = _mm256_sllv_epi64(bits, at);
            let high = _mm256_or_si256(
                _mm256_sllv_epi64(bits, _mm256_sub_epi64(at, word)),
                _mm256_srlv_epi64(bits, _mm256_sub_epi64(word, at)),
            );
            _mm256_or_si256(
                _mm256_unpacklo_epi64(low, high),
                _mm256_unpackhi_epi64(low, high),
            )
        };
        let all = _mm256_or_si256(place(0), place(1));
        let all = _mm_or_si128(
            _mm256_castsi256_si128(all),
            _mm256_extracti128_si256(all, 1),
        );
        _mm_storeu_si128(out.as_mut_ptr().cast(), all);
    }
    out
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn put(bits: &[[u64; 4]; 2], at: &[[u64; 4]; 2]) -> [u64; 2] {
    let mut v = 0u128;
    for (bits, at) in bits.as_flattened().iter().zip(at.as_flattened()) {
        v |= u128::from(*bits) << (at & 127);
    }
    [v as u64, (v >> 64) as u64]
}

/// A row's fields as the block holds them, a channel's two side by side:
/// the high halves of `row * field`, then `f0 + f1 * 2^bits`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn field_pairs(row: &[u16; 8], field: &[u16; 8], join: &[u16; 8]) -> [u32; 4] {
    use std::arch::x86_64::*;
    let mut out = [0u32; 4];
    // SAFETY: SSE2 is part of x86-64; three 16-byte arrays read, one
    // written.
    unsafe {
        let load = |v: &[u16; 8]| _mm_loadu_si128(v.as_ptr().cast());
        // A field is at most 255, 2^bits at most 256: signed products hold.
        let f = _mm_mulhi_epu16(load(row), load(field));
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_madd_epi16(f, load(join)));
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
fn field_pairs(row: &[u16; 8], field: &[u16; 8], join: &[u16; 8]) -> [u32; 4] {
    let f = |k: usize| (u32::from(row[k]) * u32::from(field[k]) >> 16) * u32::from(join[k]);
    [f(0) + f(1), f(2) + f(3), f(4) + f(5), f(6) + f(7)]
}

pub(super) fn bc7(records: &[u8], out: &mut [u8], t: &Tables) -> Result<(), Error> {
    let Codes { codes, shapes } =
        t.packed.codes[usize::from(super::pbit_fix())].get_or_init(|| Codes::new(&t.ctrl7));
    let mut ring = *t.packed.bc7;
    let records = records.as_chunks::<32>().0;
    let out = out.as_chunks_mut::<16>().0;
    for (i, (s, block)) in records.iter().zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let code = &codes[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if !code.used {
            return Err(Error("unused BC7 control code"));
        }
        let c = &shapes[usize::from(code.shape)];
        ring[i % HISTORY] = Bc7Entry::default();
        let r = &ring[i.wrapping_sub(ep_ref) % HISTORY].rows;
        let rx = ring[i.wrapping_sub(ix_ref) % HISTORY].ix;
        // The third subset's endpoints are where two subsets' fourth channel
        // is.
        let two = |k: usize| u64::from(u16::from_le_bytes([s[k], s[k + 1]]));
        let third = (two(20) | two(10) << 16 | two(18) << 32).to_le_bytes();
        let first = row(bytes8(s, 4), &r[0], c);
        let second = row(bytes8(s, 12), &r[1], c);
        let third = row(&third, &r[2], c);
        let rows = [
            first,
            row_or(second, &first, c.has[0]),
            row_or(third, &first, c.has[1]),
        ];
        let w = u64_at(s, 12) & 0xffff_ffff_ffff | two(20) << 48;
        let ix = [
            c.sets[0].add(index_residuals(u64_at(s, 22)), rx[0]),
            c.sets[1].add(index_residuals(w), rx[1]),
        ];
        // Part by part: a copy of the whole would read across the rows just
        // written.
        let kept = &mut ring[i % HISTORY];
        kept.rows[0] = rows[0];
        kept.rows[1] = rows[1];
        kept.rows[2] = rows[2];
        kept.ix = ix;

        let pair = [
            field_pairs(&rows[0], &c.field[0], &c.join),
            field_pairs(&rows[1], &c.field[1], &c.join),
            field_pairs(&rows[2], &c.field[2], &c.join),
        ];
        let mut ends = [0u64; 4];
        for ch in 0..4 {
            let n = c.pair[ch];
            ends[ch] = u64::from(pair[0][ch])
                | u64::from(pair[1][ch]) << (n & 63)
                | u64::from(pair[2][ch]) << ((2 * n) & 63);
        }
        let mut p = 0;
        for (k, row) in rows.iter().enumerate() {
            let at = c.p_column & 6;
            let ends = u32::from(row[at]) | u32::from(row[at + 1]) << 16;
            let bits = u64::from(ends >> (c.p_bit & 15));
            let both = bits & 1 | (bits >> 15) & (c.p_second << 1);
            p |= both << (c.p_row * k as u32);
        }
        let index = |set: usize| c.sets[set].code(ix[set], &code.drops[set]) & c.set_mask[set];
        let rest = [p & c.p_mask, index(0), index(1), code.head.into()];
        let v = put(&[ends, rest], &c.at);
        let (to, _) = block.as_chunks_mut::<8>();
        (to[0], to[1]) = (v[0].to_le_bytes(), v[1].to_le_bytes());
    }
    Ok(())
}

// BC6H.

/// A BC6H block of the history: endpoints as [`Bc6Ep`], indices
/// left-aligned in nibbles.
#[derive(Clone, Copy, Default)]
#[repr(align(32))]
pub(super) struct Bc6Entry {
    e: [[u16; 3]; 4],
    ix: u64,
}

/// A run of [`BC6_LAYOUT`] (in one half of the block): the endpoint field,
/// its first bit, the run's bits, and the word and bit it goes to.
#[derive(Clone, Copy)]
struct Put {
    ep: u8,
    ch: u8,
    first: u8,
    word: u8,
    at: u8,
    mask: u16,
}

/// Runs of a mode at most (one is cut in two where it crosses the halves).
const PUTS: usize = 24;

/// Per mode: its header's runs, how many, and where the partition and the
/// indices start.
struct Puts {
    runs: [Put; PUTS],
    count: usize,
    part: u32,
    end: u32,
}

static BC6_PUTS: [Puts; 15] = {
    const NONE: Put = Put {
        ep: 0,
        ch: 0,
        first: 0,
        word: 0,
        at: 0,
        mask: 0,
    };
    const EMPTY: Puts = Puts {
        runs: [NONE; PUTS],
        count: 0,
        part: 0,
        end: 0,
    };
    let mut all = [EMPTY; 15];
    let mut mode = 1;
    while mode < 15 {
        let mut m = EMPTY;
        let mut at = BC6_CODE[mode].1;
        let mut k = 0;
        while k < BC6_LAYOUT[mode].len() {
            let run = BC6_LAYOUT[mode][k];
            k += 1;
            if run.ch == 3 {
                m.part = at;
                at += run.len as u32;
                continue;
            }
            let mut done = 0;
            while done < run.len {
                let here = at + done as u32;
                let room = 64 - here % 64;
                let left = (run.len - done) as u32;
                let len = if left < room { left } else { room };
                m.runs[m.count] = Put {
                    ep: run.ep,
                    ch: run.ch,
                    first: run.first + done,
                    word: (here / 64) as u8,
                    at: (here % 64) as u8,
                    mask: ((1u32 << len) - 1) as u16,
                };
                m.count += 1;
                done += len as u8;
            }
            at += run.len as u32;
        }
        m.end = at;
        all[mode] = m;
        mode += 1;
    }
    all
};

/// The index bits left out: per partition of two subsets, then for one.
static BC6_DROPS: [Drops; 33] = {
    let mut all = [drops(4, 1); 33];
    let mut part = 0;
    while part < 32 {
        all[part] = drops(3, 1 | 1 << ANCHOR2[part]);
        part += 1;
    }
    all
};

pub(super) fn bc6(records: &[u8], out: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut ring = *t.packed.bc6;
    let records = records.as_chunks::<32>().0;
    let out = out.as_chunks_mut::<16>().0;
    for (i, (s, block)) in records.iter().zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        ring[i % HISTORY] = Bc6Entry::default();
        let r = &ring[i.wrapping_sub(ep_ref) % HISTORY].e;
        let rx = ring[i.wrapping_sub(ix_ref) % HISTORY].ix;
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| (16 - u32::from(b)) & 15);
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let sum = |r: u16, v: u16, sh: u32| r.wrapping_add(zigzag16(v) << sh) & 0xffff << sh;
        let mut e = [[0u16; 3]; 4];
        for c in 0..3 {
            let sh = shift[1 + c];
            e[0][c] = sum(r[0][c], wide(s[4 + 2 * c], s[5 + 2 * c]), shift[0]);
            e[1][c] = sum(r[1][c], wide(s[10 + 2 * c], s[11 + 2 * c]), sh);
            (e[2][c], e[3][c]) = if two {
                (
                    sum(r[2][c], s[16 + 2 * c].into(), sh),
                    sum(r[3][c], s[17 + 2 * c].into(), sh),
                )
            } else {
                ((e[0][c] >> shift[0]) << sh, e[1][c])
            };
        }
        let part = s[31] & 31;
        let left_out = &BC6_DROPS[if two { usize::from(part) } else { 32 }];
        let set = Set::new(bc6_index_bits(mode).into());
        let ix = set.add(index_residuals(u64_at(s, 22)), rx);
        ring[i % HISTORY] = Bc6Entry { e, ix };

        let puts = &BC6_PUTS[usize::from(mode)];
        // Fields: the working value has its top bit flipped.
        let mut f = [[0u16; 4]; 4];
        for (k, (f, e)) in f.iter_mut().zip(&e).enumerate() {
            for c in 0..3 {
                f[c] = (e[c] ^ 0x8000) >> shift[if k == 0 { 0 } else { 1 + c }];
            }
        }
        let mut words = [BC6_CODE[usize::from(mode)].0, 0];
        for p in &puts.runs[..puts.count] {
            let v = f[usize::from(p.ep & 3)][usize::from(p.ch & 3)] >> (p.first & 15) & p.mask;
            words[usize::from(p.word & 1)] |= u64::from(v) << (p.at & 63);
        }
        let mut v = u128::from(words[0]) | u128::from(words[1]) << 64;
        if two {
            v |= u128::from(part) << puts.part;
        }
        // The indices are stored from 0 up: half their range added.
        let ix = ix ^ NIBBLES << 3;
        v |= u128::from(set.code(ix, left_out)) << puts.end;
        *block = v.to_le_bytes();
    }
    Ok(())
}
