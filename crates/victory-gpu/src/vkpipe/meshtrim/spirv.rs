//! Leaves out what a mesh program hands on and nothing reads (`trim`).
//!
//! The card sets a meshlet's output memory aside before the program runs, for
//! every vertex and primitive it may give out and all that it declares. That
//! memory is small, so a program that declares less has more of its meshlets
//! in flight. NVIDIA's driver leaves out what the pixel program of a whole or
//! an optimised pipeline does not declare, but nothing at all where the
//! pipeline has no pixel program (595.99 on an RTX 3070 Ti: twelve slots that
//! nothing reads made such meshlets cost 48 ns in place of 7.5).
//!
//! This works on the finished SPIR-V words. The stores to an output with a
//! `Location` that is not wanted go, with their access chains, the variable,
//! its names and decorations and its place in the entry point's interface.
//! Built-in outputs (position, clip and cull distances, layer, viewport,
//! primitive indices, ...) stay, and so does every other instruction, in its
//! order. A variable with a use not known here stays; a module not known here
//! is left as it is.
//!
//! It is here and not in `victory-shader` because a change to a file of that
//! crate has every program in the players' caches translated again.
//!
//! The idea and the measurements that led here are tequila's
//! (<https://github.com/recompdev/tequila>, GPL-3.0-or-later, commit
//! `91c48740f2d897d7534a34fcf532b09d70d618a3`, `render/meshtrim.rs`) and
//! Darner's (GPL-3.0-or-later, commit
//! `8967721fe0c028a99827d105dbb5d351969aa7fe`, `emit/handed.rs`), which do it
//! to DXIL containers and in the translator. No code is taken from either.

use std::collections::{BTreeMap, HashMap, HashSet};

mod op {
    pub const SOURCE_CONTINUED: u32 = 2;
    pub const SOURCE: u32 = 3;
    pub const SOURCE_EXTENSION: u32 = 4;
    pub const NAME: u32 = 5;
    pub const MEMBER_NAME: u32 = 6;
    pub const STRING: u32 = 7;
    pub const LINE: u32 = 8;
    pub const EXTENSION: u32 = 10;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const SPEC_CONSTANT: u32 = 50;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const GROUP_DECORATE: u32 = 74;
    pub const GROUP_MEMBER_DECORATE: u32 = 75;
    pub const VECTOR_SHUFFLE: u32 = 79;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const COMPOSITE_INSERT: u32 = 82;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
}

const MAGIC: u32 = 0x0723_0203;
/// Vulkan's limit of a module's id bound.
const MOST_IDS: usize = 4_194_303;
const FRAGMENT: u32 = 4;
const MESH_EXT: u32 = 5365;
const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const COMPONENT: u32 = 31;
const PER_VERTEX: u32 = 5285;

/// The components (bits 0 to 3) wanted of each location.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Reads(BTreeMap<u32, u8>);

impl Reads {
    /// Of a pipeline without a pixel program.
    pub(super) fn nothing() -> Reads {
        Reads::default()
    }

    /// What pixel program `words` declares: Vulkan wants an output for each
    /// input that is declared, read or not. `None` for a module that is not
    /// one pixel program, or whose inputs are not plain.
    pub(super) fn of_pixel(words: &[u32]) -> Option<Reads> {
        let m = Module::parse(words, FRAGMENT)?;
        let mut reads = BTreeMap::new();
        for v in m.located(INPUT)? {
            for (at, mask) in v.slots {
                *reads.entry(at).or_default() |= mask;
            }
        }
        Some(Reads(reads))
    }

    fn any(&self, slots: &[(u32, u8)]) -> bool {
        slots
            .iter()
            .any(|(at, mask)| self.0.get(at).is_some_and(|m| m & mask != 0))
    }
}

/// Components a mesh program hands on to the pixels (built-ins left out),
/// before and after.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) before: u32,
    pub(super) after: u32,
}

/// Mesh program `words` without the outputs of which `reads` has nothing, or
/// `None` where there are none or the module is not known here.
pub(super) fn trim(words: &[u32], reads: &Reads) -> Option<(Vec<u32>, Stats)> {
    let m = Module::parse(words, MESH_EXT)?;
    let outputs = m.located(OUTPUT)?;
    // By id: the output that goes which it is, or which it points into.
    let bound = words[3] as usize;
    if bound > MOST_IDS {
        return None;
    }
    let mut part_of = vec![0; bound];
    for v in outputs.iter().filter(|v| !reads.any(&v.slots)) {
        *part_of.get_mut(v.id as usize)? = v.id;
    }
    let var = |part_of: &[u32], id: u32| part_of.get(id as usize).copied().unwrap_or(0);
    for i in m.insts() {
        if let (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, [_, _, to, base, ..]) =
            (i[0] & 0xffff, i)
        {
            let of = var(&part_of, *base);
            if of != 0 {
                *part_of.get_mut(*to as usize)? = of;
            }
        }
    }
    // One that is used for more than to be written stays.
    let mut stay = HashSet::new();
    for i in m.insts() {
        let code = i[0] & 0xffff;
        for (at, &word) in i.iter().enumerate().skip(1) {
            let of = var(&part_of, word);
            if of != 0 && !written_only(code, at) && !literal(code, at) {
                stay.insert(of);
            }
        }
    }
    if !stay.is_empty() {
        for of in part_of.iter_mut().filter(|of| stay.contains(of)) {
            *of = 0;
        }
    }
    let gone = |id: u32| var(&part_of, id) != 0;
    if !outputs.iter().any(|v| gone(v.id)) {
        return None;
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    for i in m.insts() {
        match i[0] & 0xffff {
            op::ENTRY_POINT => {
                let at = interface(i)?;
                let from = out.len();
                out.extend_from_slice(&i[..at]);
                out.extend(i[at..].iter().filter(|&&id| !gone(id)));
                out[from] = ((out.len() - from) as u32) << 16 | op::ENTRY_POINT;
            }
            op::NAME | op::DECORATE | op::STORE if gone(i[1]) => {}
            op::VARIABLE | op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if gone(i[2]) => {}
            _ => out.extend_from_slice(i),
        }
    }
    let components = |v: &Located| v.slots.iter().map(|s| s.1.count_ones()).sum::<u32>();
    let stats = Stats {
        before: outputs.iter().map(components).sum(),
        after: outputs.iter().filter(|v| !gone(v.id)).map(components).sum(),
    };
    Some((out, stats))
}

/// Whether an output that goes may stand at word `at` of an instruction: where
/// it is declared, named or written, all of which goes with it.
fn written_only(code: u32, at: usize) -> bool {
    match code {
        op::ENTRY_POINT => true,
        op::NAME | op::DECORATE | op::STORE => at == 1,
        op::VARIABLE => at == 2,
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => at == 2 || at == 3,
        _ => false,
    }
}

/// Whether word `at` of an instruction is a literal and no id. Only for those
/// whose literals may well equal an id; of the others it says no, and a
/// variable whose id such a literal equals stays.
fn literal(code: u32, at: usize) -> bool {
    match code {
        op::SOURCE_CONTINUED
        | op::SOURCE
        | op::SOURCE_EXTENSION
        | op::EXTENSION
        | op::MEMORY_MODEL
        | op::CAPABILITY
        | op::STRING
        | op::EXT_INST_IMPORT
        | op::TYPE_INT
        | op::TYPE_FLOAT => true,
        op::NAME
        | op::MEMBER_NAME
        | op::LINE
        | op::EXECUTION_MODE
        | op::DECORATE
        | op::MEMBER_DECORATE => at >= 2,
        op::CONSTANT | op::SPEC_CONSTANT | op::TYPE_VECTOR | op::LOOP_MERGE | op::STORE => at >= 3,
        op::SELECTION_MERGE | op::TYPE_POINTER => at == 2,
        op::VARIABLE => at == 3,
        op::EXT_INST => at == 4,
        op::LOAD | op::COMPOSITE_EXTRACT => at >= 4,
        op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE => at >= 5,
        _ => false,
    }
}

/// Where the interface of an `OpEntryPoint` begins, after its name.
fn interface(i: &[u32]) -> Option<usize> {
    let ends = |w: &u32| w.to_le_bytes().contains(&0);
    Some(3 + i.get(3..)?.iter().position(ends)? + 1)
}

/// A variable with a `Location`: each location it takes and the components
/// there.
struct Located {
    id: u32,
    slots: Vec<(u32, u8)>,
}

/// A module with one entry point, its instructions whole.
struct Module<'a> {
    words: &'a [u32],
    mesh: bool,
}

impl<'a> Module<'a> {
    fn parse(words: &'a [u32], model: u32) -> Option<Self> {
        if words.len() < 5 || words[0] != MAGIC {
            return None;
        }
        let (mut at, mut entries) = (5, 0);
        while at < words.len() {
            let i = words.get(at..at + (words[at] >> 16) as usize)?;
            // (as many words as every use here of an instruction's asks for)
            let least = match i.first()? & 0xffff {
                op::ENTRY_POINT => 4,
                op::DECORATE | op::NAME | op::STORE => 3,
                op::MEMBER_DECORATE
                | op::TYPE_POINTER
                | op::TYPE_ARRAY
                | op::TYPE_VECTOR
                | op::CONSTANT
                | op::VARIABLE
                | op::ACCESS_CHAIN
                | op::IN_BOUNDS_ACCESS_CHAIN => 4,
                _ => 1,
            };
            if i.len() < least {
                return None;
            }
            match i[0] & 0xffff {
                op::ENTRY_POINT if i[1] == model => entries += 1,
                op::ENTRY_POINT | op::GROUP_DECORATE | op::GROUP_MEMBER_DECORATE => return None,
                // (a block's members with locations of their own)
                op::MEMBER_DECORATE if i[3] == LOCATION => return None,
                _ => {}
            }
            at += i.len();
        }
        (entries == 1).then_some(Module {
            words,
            mesh: model == MESH_EXT,
        })
    }

    fn insts(&self) -> impl Iterator<Item = &'a [u32]> {
        let (words, mut at) = (self.words, 5);
        std::iter::from_fn(move || {
            let i = &words[at..at + (words.get(at)? >> 16) as usize];
            at += i.len();
            Some(i)
        })
    }

    /// The variables of `storage` with a `Location`; `None` if one of them is
    /// of a type not known here.
    fn located(&self, storage: u32) -> Option<Vec<Located>> {
        let mut decorated: HashMap<u32, (Option<u32>, u32, bool)> = HashMap::new();
        let mut defined: HashMap<u32, &[u32]> = HashMap::new();
        let mut out = Vec::new();
        for i in self.insts() {
            match i[0] & 0xffff {
                op::DECORATE => {
                    let d = decorated.entry(i[1]).or_default();
                    match (i[2], i.get(3)) {
                        (LOCATION, Some(&at)) => d.0 = Some(at),
                        (COMPONENT, Some(&c)) => d.1 = c,
                        (PER_VERTEX, _) => d.2 = true,
                        _ => {}
                    }
                }
                op::TYPE_INT
                | op::TYPE_FLOAT
                | op::TYPE_VECTOR
                | op::TYPE_ARRAY
                | op::TYPE_POINTER => {
                    defined.insert(i[1], i);
                }
                op::CONSTANT => {
                    defined.insert(i[2], i);
                }
                op::VARIABLE if i[3] == storage => {
                    let Some(&(Some(location), first, per_vertex)) = decorated.get(&i[2]) else {
                        continue;
                    };
                    let mut ty = *defined.get(defined.get(&i[1])?.get(3)?)?;
                    // The vertices, primitives or corners.
                    if self.mesh || per_vertex {
                        ty = element(&defined, ty)?.0;
                    }
                    let mut rows = 1;
                    if ty[0] & 0xffff == op::TYPE_ARRAY {
                        (ty, rows) = element(&defined, ty)?;
                    }
                    let mut columns = 1;
                    if ty[0] & 0xffff == op::TYPE_VECTOR {
                        columns = ty[3];
                        ty = defined.get(&ty[2])?;
                    }
                    let scalar = matches!(ty[0] & 0xffff, op::TYPE_INT | op::TYPE_FLOAT)
                        && ty.get(2).is_some_and(|&bits| bits <= 32);
                    if !scalar || rows > 64 || first > 3 || columns > 4 - first {
                        return None;
                    }
                    let mask = (((1u32 << columns) - 1) << first) as u8;
                    let slots = (0..rows).map(|r| Some((location.checked_add(r)?, mask)));
                    out.push(Located {
                        id: i[2],
                        slots: slots.collect::<Option<_>>()?,
                    });
                }
                _ => {}
            }
        }
        Some(out)
    }
}

/// The element type of an array type, and its length.
fn element<'a>(defined: &HashMap<u32, &'a [u32]>, ty: &[u32]) -> Option<(&'a [u32], u32)> {
    if ty[0] & 0xffff != op::TYPE_ARRAY {
        return None;
    }
    Some((*defined.get(&ty[2])?, *defined.get(&ty[3])?.get(3)?))
}

#[cfg(test)]
#[path = "spirv_tests.rs"]
mod tests;
