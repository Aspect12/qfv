//! One room check for a group of root-view loads: the pass over the words.
//!
//! What is looked for is a room-checked load as `victory-shader` writes it
//! (`room_ptr`, `load_word`), before or after its own passes:
//!
//! ```text
//! %in   = OpULessThan %idx %len        (or %len > constant, or %len != 0)
//! %addr = OpSelect %u64 %in %own %sink
//! %blk  = OpConvertUToPtr %addr
//! %ptr  = OpAccessChain %blk %zero
//! %v    = OpLoad %u32 %ptr Aligned 4
//! %r    = OpSelect %u32 %in %v %zero
//! ```
//!
//! `%idx` is a constant `c`, or a value `x`, or `x + c`. Loads of one block
//! with the same `x` and `%len`, with nothing between them that could write
//! memory, become
//!
//! ```text
//! if x + c_max < len { a plain load each } else { each as it was }
//! ```
//!
//! **Why that is exact.** `x + c_max` cannot pass 2^32 (`Module::max` has to
//! prove it, else the loads are left), so where it is inside the room every
//! `x + c` with a smaller `c` is too, and each load reads its own address as
//! before. Where it is not, each load does what it always did, one that
//! straddles the end of the view and a null view (length 0) included. Neither
//! the addresses nor the gaps between the words matter to this, so they are
//! not looked at.

use std::collections::HashMap;

mod op {
    pub const EXT_INST: u16 = 12;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION: u16 = 54;
    pub const LOAD: u16 = 61;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const I_ADD: u16 = 128;
    pub const U_MOD: u16 = 137;
    pub const SELECT: u16 = 169;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const U_LESS_THAN: u16 = 176;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_AND: u16 = 199;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
}

const MAGIC: u32 = 0x0723_0203;
const CAP_PHYSICAL_STORAGE_BUFFER: u32 = 5347;
/// `Aligned` and its literal, the memory operands of every room-checked load.
const ALIGNED_4: [u32; 2] = [2, 4];

/// The fewest loads worth a branch of their own.
pub const MIN_LOADS: usize = 2;
/// The most loads of one group: their values all live from its branch on.
pub const MAX_LOADS: usize = 8;
/// How many instructions past a group's first load another is still fetched
/// from.
pub const WINDOW: usize = 128;

/// What the pass did to a module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub groups: u32,
    pub loads: u32,
}

/// Whether a module can hold a group: two addresses chosen by a select. One
/// walk, nothing kept.
pub fn gated(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != MAGIC {
        return false;
    }
    let (mut at, mut addresses, mut found, mut select) = (5, false, 0, 0);
    while let Some(inst) = inst_at(words, at) {
        match (inst[0] as u16, inst.len()) {
            (op::CAPABILITY, 2) => addresses |= inst[1] == CAP_PHYSICAL_STORAGE_BUFFER,
            (op::FUNCTION, _) if !addresses => return false,
            (op::SELECT, 6) => select = inst[2],
            (op::CONVERT_U_TO_PTR, 4) if inst[3] == select => {
                found += 1;
                if found == MIN_LOADS {
                    return true;
                }
            }
            _ => {}
        }
        at += inst.len();
    }
    false
}

fn inst_at(words: &[u32], at: usize) -> Option<&[u32]> {
    let len = (*words.get(at)? >> 16) as usize;
    if len == 0 {
        return None;
    }
    words.get(at..at + len)
}

/// `words` with its groups of room-checked loads behind one check each;
/// `None` when there is none (or something in the module is not understood).
pub fn coalesce(words: &[u32]) -> Option<(Vec<u32>, Stats)> {
    if !gated(words) {
        return None;
    }
    let m = Module::parse(words)?;
    let groups = m.groups();
    if groups.is_empty() {
        return None;
    }
    Some(m.rewrite(&groups))
}

/// Where an id is made: the number of its instruction.
const NOWHERE: u32 = u32::MAX;

struct Module<'a> {
    words: &'a [u32],
    /// Where each instruction starts.
    starts: Vec<u32>,
    /// By id: the instruction that makes it.
    made: Vec<u32>,
    /// By id: how often its number stands in the module as an operand (a
    /// literal of that value counts too, which can only keep a load as it is).
    uses: Vec<u32>,
    u32_ty: u32,
    u64_ty: u32,
    bool_ty: u32,
}

/// Whether a room holds word `x + c` (`x` none: word `c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Inside {
    x: Option<u32>,
    len: u32,
    c: u32,
    /// The constant's id (0: `c` is 0 and nothing is added to `x`).
    c_id: u32,
}

/// A room-checked load.
#[derive(Clone, Copy, Debug)]
struct Load {
    inside: Inside,
    /// Its own address: a value and the id of a constant added to it (0: none).
    base: u32,
    add: u32,
    sink: u32,
    /// The types of `OpConvertUToPtr` and of `OpAccessChain`, and its index.
    block_ty: u32,
    word_ty: u32,
    zero: u32,
    /// The value (the last instruction's id), and the 0 it is past the room.
    value: u32,
    nothing: u32,
    /// The word's pointer, and the instruction that loads it.
    word: u32,
    read: u32,
}

struct Group {
    /// The instruction (the first load's value) the branch stands at.
    at: u32,
    /// The label of its block.
    label: u32,
    loads: Vec<Load>,
}

impl<'a> Module<'a> {
    fn parse(words: &'a [u32]) -> Option<Module<'a>> {
        let bound = words[3] as usize;
        // (every id is made by at least two words)
        if bound > words.len() {
            return None;
        }
        let mut m = Module {
            words,
            starts: Vec::with_capacity(words.len() / 4),
            made: vec![NOWHERE; bound],
            uses: vec![0; bound],
            u32_ty: 0,
            u64_ty: 0,
            bool_ty: 0,
        };
        let mut at = 5;
        while at < words.len() {
            let inst = inst_at(words, at)?;
            let code = inst[0] as u16;
            let n = m.starts.len() as u32;
            m.starts.push(at as u32);
            at += inst.len();
            if code == op::TYPE_INT && inst.len() == 4 && inst[3] == 0 {
                match inst[2] {
                    32 => m.u32_ty = inst[1],
                    64 => m.u64_ty = inst[1],
                    _ => {}
                }
            }
            if code == op::TYPE_BOOL && inst.len() == 2 {
                m.bool_ty = inst[1];
            }
            if has_typed_result(code) && inst.len() >= 3 {
                *m.made.get_mut(inst[2] as usize)? = n;
            }
            if code != op::CONSTANT {
                for &w in &inst[1..] {
                    if let Some(u) = m.uses.get_mut(w as usize) {
                        *u += 1;
                    }
                }
            }
        }
        (m.u32_ty != 0 && m.u64_ty != 0 && m.bool_ty != 0).then_some(m)
    }

    fn inst(&self, n: u32) -> &'a [u32] {
        let at = self.starts[n as usize] as usize;
        &self.words[at..at + (self.words[at] >> 16) as usize]
    }

    /// The instruction that makes `id`, if it is `code` of `len` words.
    fn made_by(&self, id: u32, code: u16, len: usize) -> Option<(u32, &'a [u32])> {
        let n = *self.made.get(id as usize)?;
        if n == NOWHERE {
            return None;
        }
        let inst = self.inst(n);
        (inst[0] as u16 == code && inst.len() == len).then_some((n, inst))
    }

    /// The value of a 32-bit constant.
    fn constant(&self, id: u32) -> Option<u32> {
        if let Some((_, k)) = self.made_by(id, op::CONSTANT, 4) {
            return (k[1] == self.u32_ty).then_some(k[3]);
        }
        let (_, k) = self.made_by(id, op::CONSTANT_NULL, 3)?;
        (k[1] == self.u32_ty).then_some(0)
    }

    /// The highest value the 32-bit `id` can have, as far as it is seen.
    fn max(&self, id: u32, depth: u32) -> u32 {
        if let Some(k) = self.constant(id) {
            return k;
        }
        let Some(&n) = self.made.get(id as usize) else {
            return u32::MAX;
        };
        if n == NOWHERE || depth == 0 {
            return u32::MAX;
        }
        let inst = self.inst(n);
        if inst[1] != self.u32_ty {
            return u32::MAX;
        }
        let of = |i: usize| self.max(inst[i], depth - 1);
        match (inst[0] as u16, inst.len()) {
            (op::SHIFT_RIGHT_LOGICAL, 5) => match self.constant(inst[4]) {
                Some(by @ 0..32) => of(3) >> by,
                _ => u32::MAX,
            },
            (op::SHIFT_LEFT_LOGICAL, 5) => match self.constant(inst[4]) {
                Some(by @ 0..32) if of(3) <= u32::MAX >> by => of(3) << by,
                _ => u32::MAX,
            },
            (op::BITWISE_AND, 5) => of(3).min(of(4)),
            (op::I_ADD, 5) => of(3).saturating_add(of(4)),
            (op::U_MOD, 5) => match self.constant(inst[4]) {
                Some(k @ 1..) => k - 1,
                _ => u32::MAX,
            },
            (op::SELECT, 6) => of(4).max(of(5)),
            _ => u32::MAX,
        }
    }

    /// `cond` as [`Inside`], if that is what it asks.
    fn inside(&self, cond: u32) -> Option<Inside> {
        let word = |idx: u32, len: u32| {
            if let Some(c) = self.constant(idx) {
                return Some(Inside {
                    x: None,
                    len,
                    c,
                    c_id: idx,
                });
            }
            let sum = self.made_by(idx, op::I_ADD, 5).and_then(|(_, sum)| {
                if sum[1] != self.u32_ty {
                    return None;
                }
                let (a, b) = (sum[3], sum[4]);
                let (x, c_id) = if self.constant(b).is_some() {
                    (a, b)
                } else {
                    (b, a)
                };
                Some((x, c_id, self.constant(c_id)?))
            });
            // (no wrap: `x + c` is a word past `x`, for this `c` and every lesser one)
            Some(match sum {
                Some((x, c_id, c)) if self.max(x, 4).checked_add(c).is_some() => Inside {
                    x: Some(x),
                    len,
                    c,
                    c_id,
                },
                _ => Inside {
                    x: Some(idx),
                    len,
                    c: 0,
                    c_id: 0,
                },
            })
        };
        if let Some((_, i)) = self.made_by(cond, op::U_LESS_THAN, 5) {
            return word(i[3], i[4]);
        }
        if let Some((_, i)) = self.made_by(cond, op::U_GREATER_THAN, 5) {
            return word(i[4], i[3]);
        }
        let (_, i) = self.made_by(cond, op::I_NOT_EQUAL, 5)?;
        if self.constant(i[4]) == Some(0) && self.constant(i[3]).is_none() {
            // (the length is 32 bits wide, as the 0 is)
            return word(i[4], i[3]);
        }
        None
    }

    /// The room-checked load whose value instruction `n` is, read after
    /// instruction `since`. Its address may have been made anywhere before:
    /// loads of one word (again, after a write) share it.
    fn load(&self, n: u32, since: u32) -> Option<Load> {
        let value = self.inst(n);
        if value.len() != 6 || value[1] != self.u32_ty || self.constant(value[5]) != Some(0) {
            return None;
        }
        let cond = value[3];
        let (read, load) = self.made_by(value[4], op::LOAD, 6)?;
        // (what is loaded goes nowhere but into the value: once made, once used)
        if read < since
            || load[1] != self.u32_ty
            || load[4..] != ALIGNED_4
            || self.uses[load[2] as usize] != 2
        {
            return None;
        }
        let (_, word) = self.made_by(load[3], op::ACCESS_CHAIN, 5)?;
        let (_, blk) = self.made_by(word[3], op::CONVERT_U_TO_PTR, 4)?;
        let (_, addr) = self.made_by(blk[3], op::SELECT, 6)?;
        if addr[1] != self.u64_ty || addr[3] != cond {
            return None;
        }
        let inside = self.inside(cond)?;
        let own = addr[4];
        let (base, add) = match self.made_by(own, op::I_ADD, 5) {
            Some((_, sum)) if self.made_by(sum[4], op::CONSTANT, 5).is_some() => (sum[3], sum[4]),
            _ => (own, 0),
        };
        let ids = [base, addr[5], word[4], value[5], inside.len, inside.c_id];
        if (ids.iter().chain(&inside.x)).any(|&id| id as usize >= self.made.len()) {
            return None;
        }
        Some(Load {
            inside,
            base,
            add,
            sink: addr[5],
            block_ty: blk[1],
            word_ty: word[1],
            zero: word[4],
            value: value[2],
            nothing: value[5],
            word: word[2],
            read,
        })
    }

    /// Every group worth it, in the order of the instructions they stand at.
    fn groups(&self) -> Vec<Group> {
        let mut out: Vec<Group> = Vec::new();
        let mut open: Vec<Group> = Vec::new();
        // `since`: the block's label, or the last thing in it that may have
        // written memory. A load that began before it is left where it is.
        let (mut since, mut label, mut first) = (0, 0, 0);
        for n in 0..self.starts.len() as u32 {
            let inst = self.inst(n);
            match inst[0] as u16 {
                op::LABEL if inst.len() == 2 => {
                    (since, label, first) = (n, inst[1], out.len());
                    open.clear();
                }
                // A loop's header stays whole: its back edge and its merge
                // have to be of one block.
                op::LOOP_MERGE => {
                    out.truncate(first);
                    open.clear();
                }
                op::SELECT if since != 0 && inst.get(1) == Some(&self.u32_ty) => {
                    let Some(load) = self.load(n, since) else {
                        continue;
                    };
                    let is = &load.inside;
                    let to = open.iter_mut().find(|g| {
                        let of = &g.loads[0].inside;
                        (of.x, of.len) == (is.x, is.len) && self.fits(&load, n, g)
                    });
                    match to {
                        Some(g) => g.loads.push(load),
                        None => open.push(Group {
                            at: n,
                            label,
                            loads: vec![load],
                        }),
                    }
                }
                code if !only_makes_a_value(code)
                    || code == op::EXT_INST && writes_through(inst) =>
                {
                    out.extend(open.drain(..).filter(|g| g.loads.len() >= MIN_LOADS));
                    since = n;
                }
                _ => {}
            }
        }
        out.sort_unstable_by_key(|g| g.at);
        out
    }

    /// Whether `load`, whose value is made at `n`, can be made at `g` instead.
    fn fits(&self, load: &Load, n: u32, g: &Group) -> bool {
        let made = |id: u32| self.made.get(id as usize).is_some_and(|&at| at < g.at);
        g.loads.len() < MAX_LOADS
            && (n - g.at) as usize <= WINDOW
            && made(load.base)
            && made(load.sink)
    }

    fn rewrite(&self, groups: &[Group]) -> (Vec<u32>, Stats) {
        let mut stats = Stats::default();
        let mut left = Left {
            m: self,
            uses: self.uses.clone(),
            gone: vec![false; self.starts.len()],
        };
        let loads = || groups.iter().flat_map(|g| &g.loads);
        // What the new code uses stays,
        for l in loads() {
            let i = &l.inside;
            for id in [l.base, l.add, l.sink, l.zero, i.len, i.c_id] {
                left.uses[id as usize] += 1;
            }
            left.uses[i.x.unwrap_or(0) as usize] += 1;
        }
        // and what only the old code did goes.
        for l in loads() {
            let value = self.made[l.value as usize];
            left.gone[value as usize] = true;
            left.gone[l.read as usize] = true;
            left.drop(self.inst(value)[3]);
            left.drop(l.word);
        }
        let gone = left.gone;
        stats.groups = groups.len() as u32;
        stats.loads = loads().count() as u32;
        // (a load comes out as its two forms and a phi)
        let room = self.words.len() + 48 * stats.loads as usize + 32 * stats.groups as usize;
        let mut out = Writer {
            words: Vec::with_capacity(room),
            bound: self.words[3],
        };
        out.words.extend_from_slice(&self.words[..5]);
        let mut groups = groups.iter().peekable();
        // The block an old block now ends in, where that is another one.
        let mut ends: HashMap<u32, u32> = HashMap::new();
        let mut phis = Vec::new();
        for n in 0..self.starts.len() as u32 {
            if let Some(g) = groups.next_if(|g| g.at == n) {
                let end = self.branch(&mut out, g);
                ends.insert(g.label, end);
            } else if !gone[n as usize] {
                let inst = self.inst(n);
                if inst[0] as u16 == op::PHI {
                    phis.push((out.words.len(), inst.len()));
                }
                out.words.extend_from_slice(inst);
            }
        }
        for (at, len) in phis {
            for from in out.words[at..at + len][4..].iter_mut().step_by(2) {
                if let Some(end) = ends.get(from) {
                    *from = *end;
                }
            }
        }
        out.words[3] = out.bound;
        (out.words, stats)
    }

    /// Writes `g` and gives the label of the block it leaves open.
    fn branch(&self, out: &mut Writer, g: &Group) -> u32 {
        let last = g.loads.iter().map(|l| l.inside).max_by_key(|i| i.c);
        let all = self.ask(out, &last.expect("a group has loads"));
        let (fast, slow, end) = (out.id(), out.id(), out.id());
        out.put(op::SELECTION_MERGE, &[end, 0]);
        out.put(op::BRANCH_CONDITIONAL, &[all, fast, slow]);
        out.put(op::LABEL, &[fast]);
        let plain: Vec<u32> = (g.loads.iter())
            .map(|l| {
                let own = self.own(out, l);
                self.read(out, l, own)
            })
            .collect();
        out.put(op::BRANCH, &[end]);
        out.put(op::LABEL, &[slow]);
        let checked: Vec<u32> = (g.loads.iter())
            .map(|l| {
                let inside = self.ask(out, &l.inside);
                let own = self.own(out, l);
                let addr = out.make(op::SELECT, self.u64_ty, &[inside, own, l.sink]);
                let v = self.read(out, l, addr);
                out.make(op::SELECT, self.u32_ty, &[inside, v, l.nothing])
            })
            .collect();
        out.put(op::BRANCH, &[end]);
        out.put(op::LABEL, &[end]);
        for ((l, a), b) in g.loads.iter().zip(plain).zip(checked) {
            out.put(op::PHI, &[self.u32_ty, l.value, a, fast, b, slow]);
        }
        end
    }

    /// Whether the room holds the word.
    fn ask(&self, out: &mut Writer, i: &Inside) -> u32 {
        let idx = match i.x {
            None => i.c_id,
            Some(x) if i.c_id == 0 => x,
            Some(x) => out.make(op::I_ADD, self.u32_ty, &[x, i.c_id]),
        };
        out.make(op::U_LESS_THAN, self.bool_ty, &[idx, i.len])
    }

    fn own(&self, out: &mut Writer, l: &Load) -> u32 {
        match l.add {
            0 => l.base,
            add => out.make(op::I_ADD, self.u64_ty, &[l.base, add]),
        }
    }

    fn read(&self, out: &mut Writer, l: &Load, addr: u32) -> u32 {
        let block = out.make(op::CONVERT_U_TO_PTR, l.block_ty, &[addr]);
        let word = out.make(op::ACCESS_CHAIN, l.word_ty, &[block, l.zero]);
        out.make(op::LOAD, self.u32_ty, &[word, ALIGNED_4[0], ALIGNED_4[1]])
    }
}

/// What of the old code is still used.
struct Left<'a> {
    m: &'a Module<'a>,
    uses: Vec<u32>,
    gone: Vec<bool>,
}

impl Left<'_> {
    /// One use of `id` less: with none left (its making counts as one) it
    /// goes too, if it is part of an address or of the question whether that
    /// is in the room.
    fn drop(&mut self, id: u32) {
        let uses = &mut self.uses[id as usize];
        *uses = uses.saturating_sub(1);
        let n = self.m.made[id as usize];
        if *uses != 1 || n == NOWHERE {
            return;
        }
        let inst = self.m.inst(n);
        if matches!(
            inst[0] as u16,
            op::ACCESS_CHAIN
                | op::CONVERT_U_TO_PTR
                | op::SELECT
                | op::I_ADD
                | op::I_NOT_EQUAL
                | op::U_GREATER_THAN
                | op::U_LESS_THAN
        ) {
            self.gone[n as usize] = true;
            for &of in &inst[3..] {
                self.drop(of);
            }
        }
    }
}

struct Writer {
    words: Vec<u32>,
    bound: u32,
}

impl Writer {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    fn put(&mut self, code: u16, operands: &[u32]) {
        let len = operands.len() as u32 + 1;
        self.words.push(len << 16 | u32::from(code));
        self.words.extend_from_slice(operands);
    }

    fn make(&mut self, code: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let len = operands.len() as u32 + 3;
        self.words.extend([len << 16 | u32::from(code), ty, id]);
        self.words.extend_from_slice(operands);
        id
    }
}

/// Instructions that make a value and do nothing else (and `OpLine`,
/// `OpNoLine`). What is not here ends the groups before it: writes, atomics,
/// barriers, calls, `OpDemoteToHelperInvocation`, a block's end.
fn only_makes_a_value(code: u16) -> bool {
    matches!(
        code,
        1 | 8
            | op::EXT_INST
            | op::LOAD
            | 65..=66
            | 77..=84
            | 86..=98
            | 100..=107
            | 109..=124
            | 126..=152
            | 154..=191
            | 194..=205
            | 207..=215
            | op::PHI
            | 317
            | 333..=366
    )
}

/// Instructions of the form `result type, result id, ...` (not all: an id
/// that is not known to be made is not touched).
fn has_typed_result(code: u16) -> bool {
    (only_makes_a_value(code) && !matches!(code, 8 | 317))
        || matches!(code, 41..=46 | 48..=52 | 55 | 57 | 59 | 227 | 229..=242)
}

/// `Modf` and `Frexp` of `GLSL.std.450`, which also write (or another set's
/// instruction of those numbers).
fn writes_through(ext_inst: &[u32]) -> bool {
    matches!(ext_inst.get(4), Some(35 | 51))
}
