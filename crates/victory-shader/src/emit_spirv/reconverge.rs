//! `MaximallyReconvergesKHR` only on modules it is allowed on.
//!
//! `SPV_KHR_maximal_reconvergence` asks more of a program's structure than SPIR-V does: a block
//! that several blocks lead to has to be a loop's header, a continue target or the merge block of
//! some construct. The structurizer keeps SPIR-V's own rules only: a selection inside another may
//! share its join, and the join is then named by neither. Of the title's pixel programs that ask
//! for the mode most have such a join, and `spirv-val` refuses them with it and takes them
//! without. What a driver makes of them is undefined, so they go without the mode.

use std::collections::{HashMap, HashSet};

use super::writer::spv;

/// The instructions of a module as (first word, opcode, words).
fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u16, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let head = *words.get(at)?;
        let inst = words.get(at..at + (head >> 16) as usize)?;
        let start = at;
        at += inst.len();
        (!inst.is_empty()).then_some((start, head as u16, inst))
    })
}

/// Whether every block that several blocks lead to is one the mode allows that for.
pub(super) fn allowed(words: &[u32]) -> bool {
    let mut from = HashMap::<u32, HashSet<u32>>::new();
    let mut joins = HashSet::new();
    let mut block = 0;
    for (_, op, inst) in instructions(words) {
        match op {
            spv::OP_LABEL => block = inst[1],
            spv::OP_LOOP_MERGE => joins.extend([block, inst[1], inst[2]]),
            spv::OP_SELECTION_MERGE => {
                joins.insert(inst[1]);
            }
            spv::OP_BRANCH => {
                from.entry(inst[1]).or_default().insert(block);
            }
            spv::OP_BRANCH_CONDITIONAL => {
                for to in &inst[2..4] {
                    from.entry(*to).or_default().insert(block);
                }
            }
            // (the emitter writes none)
            spv::OP_SWITCH => return false,
            _ => {}
        }
    }
    from.iter()
        .all(|(to, from)| from.len() < 2 || joins.contains(to))
}

/// The module without the mode and its extension.
pub(super) fn without(mut words: Vec<u32>) -> Vec<u32> {
    let extension = spv_string(EXTENSION);
    let drop: Vec<_> = instructions(&words)
        .take_while(|&(_, op, _)| op != spv::OP_FUNCTION)
        .filter(|&(_, op, inst)| match op {
            spv::OP_EXTENSION => inst[1..] == extension,
            spv::OP_EXECUTION_MODE => inst[2] == spv::MODE_MAXIMALLY_RECONVERGES_KHR,
            _ => false,
        })
        .map(|(at, _, inst)| at..at + inst.len())
        .collect();
    for range in drop.into_iter().rev() {
        words.drain(range);
    }
    words
}

pub(super) const EXTENSION: &str = "SPV_KHR_maximal_reconvergence";

/// A literal string's words: its bytes, a zero, and zeros to a whole word.
fn spv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize((s.len() / 4 + 1) * 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u16, operands: &[u32]) -> Vec<u32> {
        let head = (operands.len() as u32 + 1) << 16 | u32::from(op);
        [&[head], operands].concat()
    }

    /// A module of blocks, declaring the mode beside another mode and extension.
    fn module(body: &[(u16, &[u32])]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for e in ["SPV_KHR_other", EXTENSION] {
            words.extend(inst(spv::OP_EXTENSION, &spv_string(e)));
        }
        for m in [
            spv::MODE_ORIGIN_UPPER_LEFT,
            spv::MODE_MAXIMALLY_RECONVERGES_KHR,
        ] {
            words.extend(inst(spv::OP_EXECUTION_MODE, &[1, m]));
        }
        words.extend(inst(spv::OP_FUNCTION, &[2, 1, 0, 3]));
        for (op, operands) in body {
            words.extend(inst(*op, operands));
        }
        words
    }

    const IF: u16 = spv::OP_BRANCH_CONDITIONAL;
    const GO: u16 = spv::OP_BRANCH;
    const AT: u16 = spv::OP_LABEL;

    #[test]
    fn a_join_no_construct_names_is_not_allowed() {
        // 10 leads to 12 straight and through 11.
        let diamond = |merge: u32| {
            module(&[
                (AT, &[10]),
                (spv::OP_SELECTION_MERGE, &[merge, 0]),
                (IF, &[9, 12, 11]),
                (AT, &[11]),
                (GO, &[12]),
                (AT, &[12]),
                (GO, &[13]),
                (AT, &[13]),
            ])
        };
        assert!(allowed(&diamond(12)));
        assert!(!allowed(&diamond(13)));
        // Both ways of one branch to a block are one block that leads to it.
        assert!(allowed(&module(&[
            (AT, &[10]),
            (IF, &[9, 11, 11]),
            (AT, &[11])
        ])));
    }

    #[test]
    fn a_loops_header_merge_and_continue_are_allowed() {
        // Two ways each into the header (11), the continue target (13) and the merge (14).
        let round = |merge: &[u32]| {
            module(&[
                (AT, &[10]),
                (GO, &[11]),
                (AT, &[11]),
                (spv::OP_LOOP_MERGE, merge),
                (IF, &[9, 12, 14]),
                (AT, &[12]),
                (IF, &[9, 13, 15]),
                (AT, &[15]),
                (IF, &[9, 13, 14]),
                (AT, &[13]),
                (GO, &[11]),
                (AT, &[14]),
            ])
        };
        assert!(allowed(&round(&[14, 13, 0])));
        assert!(!allowed(&round(&[14, 12, 0])));
    }

    #[test]
    fn only_the_mode_and_its_extension_go() {
        let m = module(&[(AT, &[10])]);
        let gone = inst(spv::OP_EXTENSION, &spv_string(EXTENSION)).len() + 3;
        let left = without(m.clone());
        assert_eq!(left.len(), m.len() - gone);
        let kept: Vec<_> = instructions(&left)
            .map(|(_, op, i)| (op, i[1..].to_vec()))
            .collect();
        assert_eq!(
            kept,
            [
                (spv::OP_EXTENSION, spv_string("SPV_KHR_other")),
                (spv::OP_EXECUTION_MODE, vec![1, spv::MODE_ORIGIN_UPPER_LEFT]),
                (spv::OP_FUNCTION, vec![2, 1, 0, 3]),
                (AT, vec![10]),
            ]
        );
        assert_eq!(without(left.clone()), left);
    }
}
