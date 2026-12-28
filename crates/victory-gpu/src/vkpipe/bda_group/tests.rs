//! The pass on what `victory-shader` writes, without a card.

use super::fixtures::*;
use super::interp::{Did, Memory, run};
use super::spirv::{Stats, coalesce, gated};
use super::{HashMap, is_on, name};

const SELECTION_MERGE: u16 = 247;

fn insts(words: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        out.push(&words[at..at + len]);
        at += len;
    }
    out
}

fn count(words: &[u32], code: u16) -> usize {
    insts(words).iter().filter(|i| i[0] as u16 == code).count()
}

fn grouped(of: &str) -> (Vec<u32>, Vec<u32>, Stats) {
    let before = words(of);
    let (after, stats) = coalesce(&before).expect("a group");
    (before, after, stats)
}

/// Word `i` of the source: never 0.
fn src(i: u32) -> u32 {
    0x1000_0001u32.wrapping_mul(i + 1)
}

fn memory(src_room: u32, dst_room: u32) -> Memory {
    Memory {
        src: (0..src_room).map(src).collect(),
        dst: (0..dst_room).map(|i| 0xD000_0000 | i).collect(),
        sink: 0x5151_5151,
    }
}

#[test]
fn the_switch() {
    assert!(is_on(None) && is_on(Some("1")) && is_on(Some("")));
    assert!(!is_on(Some("0")) && !is_on(Some(" 0 ")));
}

#[test]
fn a_changed_stage_has_a_name_of_its_own() {
    let (a, b) = (name(&[1; 32]), name(&[2; 32]));
    assert!(a != b && a != [1; 32] && a == name(&[1; 32]));
}

#[test]
fn what_the_emitter_writes_is_found() {
    let cases = [
        ("2", PROBE_2, 1, 2),
        ("3", PROBE_3, 1, 3),
        ("4", PROBE_4, 1, 4),
        ("4 raw", PROBE_4_RAW, 1, 4),
        ("gap", PROBE_GAP, 1, 3),
        ("constants", CONSTS, 1, 4),
        ("again", AGAIN, 2, 4),
        ("fold 2", FOLD_2, 1, 2),
        ("fold 3", FOLD_3, 1, 3),
        ("fold 4", FOLD_4, 1, 4),
    ];
    for (what, program, groups, loads) in cases {
        let (before, after, stats) = grouped(program);
        assert_eq!(stats, Stats { groups, loads }, "{what}");
        assert_eq!(
            count(&after, SELECTION_MERGE),
            count(&before, SELECTION_MERGE) + groups as usize,
            "{what}"
        );
    }
}

/// Every id is made once and below the bound, and every phi names the blocks
/// that lead to it, each once.
#[test]
fn the_rewritten_modules_hold_together() {
    for program in [
        PROBE_2,
        PROBE_4_RAW,
        PROBE_GAP,
        CONSTS,
        AGAIN,
        FOLD_3,
        FOLD_4,
    ] {
        let (_, after, _) = grouped(program);
        let all = insts(&after);
        let mut made = std::collections::HashSet::new();
        let mut leads: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut block = 0;
        for i in &all {
            match i[0] as u16 {
                248 => {
                    block = i[1];
                    assert!(made.insert(block) && block < after[3]);
                }
                249 => leads.entry(i[1]).or_default().push(block),
                250 => {
                    leads.entry(i[2]).or_default().push(block);
                    leads.entry(i[3]).or_default().push(block);
                }
                61 | 65 | 113 | 120 | 128 | 169 | 176 | 194 | 245 => {
                    assert!(made.insert(i[2]) && i[2] < after[3]);
                }
                _ => {}
            }
        }
        for i in &all {
            match i[0] as u16 {
                248 => block = i[1],
                245 => {
                    let mut named: Vec<u32> = i[3..].chunks_exact(2).map(|c| c[1]).collect();
                    named.sort_unstable();
                    leads.get_mut(&block).expect("a join").sort_unstable();
                    assert_eq!(named, leads[&block]);
                }
                _ => {}
            }
        }
    }
}

/// Two, three and four words at every place about the end of a view, and
/// where the byte offset is near 2^32: what is stored is the words the room
/// holds and 0 for the rest, by the rule and as the program as it was has it.
/// (Memory ends with the rooms, so nothing looks past one.)
#[test]
fn every_word_is_what_it_was_inside_across_and_past_the_room() {
    let programs: [(&str, &[u32]); 4] = [
        (PROBE_2, &[0, 1]),
        (PROBE_3, &[0, 1, 2]),
        (PROBE_4, &[0, 1, 2, 3]),
        (PROBE_GAP, &[0, 2, 3]),
    ];
    let offsets = [0, 4, 24, 0x7fff_fff8, 0xffff_ffc0, 0xffff_fff0, 0xffff_fffc];
    let mut across = 0;
    for (program, elements) in programs {
        let (before, after, _) = grouped(program);
        for room in 0..14 {
            for off in offsets {
                for thread in 0..18 {
                    let (mut a, mut b) = (memory(room, 80), memory(room, 80));
                    run(&before, &mut a, [off, 0, 0, 0], thread);
                    run(&after, &mut b, [off, 0, 0, 0], thread);
                    let at = |e: &u32| (off.wrapping_add(4 * thread) >> 2) + e;
                    let to = 4 * thread as usize;
                    let want: Vec<u32> = (elements.iter())
                        .map(|e| if at(e) < room { src(at(e)) } else { 0 })
                        .collect();
                    let held = want.iter().filter(|&&w| w != 0).count();
                    across += u32::from(held != 0 && held != want.len());
                    assert_eq!(
                        b.dst[to..to + want.len()],
                        want[..],
                        "room {room}, offset {off:#x}, thread {thread}"
                    );
                    assert_eq!((a.dst, a.sink), (b.dst, b.sink));
                }
            }
        }
    }
    assert!(across > 100, "{across} rows lie across the end");
}

/// A row in the room costs one question, not one a word.
#[test]
fn a_row_in_the_room_asks_once() {
    let (before, after, _) = grouped(PROBE_4);
    let did = |words: &[u32], room: u32| run(words, &mut memory(room, 80), [0; 4], 0);
    // (four of the compares are the stores')
    let of = |compares, loads| Did { compares, loads };
    assert_eq!(did(&before, 4), of(4 + 4, 4));
    assert_eq!(did(&after, 4), of(1 + 4, 4));
    assert_eq!(
        did(&after, 3),
        of(1 + 4 + 4, 4),
        "across the end: all of it"
    );
}

#[test]
fn constant_words_are_what_they_were_for_every_room() {
    let (before, after, _) = grouped(CONSTS);
    for room in 0..8 {
        let (mut a, mut b) = (memory(room, 80), memory(room, 80));
        run(&before, &mut a, [0; 4], 7);
        run(&after, &mut b, [0; 4], 7);
        let want = [0, 1, 3, 4].map(|c| if c < room { src(c) } else { 0 }.wrapping_add(7));
        assert_eq!(b.dst[28..32], want, "room {room}");
        assert_eq!(a.dst, b.dst);
    }
}

/// Loads after a write of the same words see it: they are no part of the
/// group before it.
#[test]
fn a_write_parts_the_groups() {
    let (before, after, stats) = grouped(AGAIN);
    assert_eq!(stats.groups, 2);
    for room in 0..20 {
        for thread in 0..4 {
            let (mut a, mut b) = (memory(0, room), memory(0, room));
            run(&before, &mut a, [0; 4], thread);
            run(&after, &mut b, [0; 4], thread);
            assert_eq!((&a.dst, a.sink), (&b.dst, b.sink), "room {room}");
            let at = 4 * thread as usize;
            if let Some([x, y, _, last]) = b.dst.get(at..at + 4) {
                let old = 0xD000_0000 | (4 * thread + 1);
                assert_eq!(*y, x.wrapping_add(old).wrapping_add(1));
                assert_eq!(last, y, "read again");
            }
        }
    }
}

/// A group in a loop's body: the phis of its header are fed from the block
/// the body now ends in.
#[test]
fn loops_go_round_as_they_did() {
    for (program, k) in [(FOLD_2, 2), (FOLD_3, 3), (FOLD_4, 4)] {
        let (before, after, _) = grouped(program);
        let mut seen = std::collections::HashSet::new();
        for room in [0, 1, 3 * k + 1, 16 * k - 1, 16 * k] {
            for thread in 0..6 {
                let (mut a, mut b) = (memory(room, 8), memory(room, 8));
                let ud = [40, 15, 3, 3];
                run(&before, &mut a, ud, thread);
                run(&after, &mut b, ud, thread);
                assert_eq!(a.dst, b.dst, "rows of {k}, room {room}");
                seen.insert(b.dst[thread as usize]);
            }
        }
        assert!(seen.len() > 12, "the sums tell the rooms apart");
    }
}

/// The word the load's index is made by (`OpShiftRightLogical` by 2) made
/// into a sum: it could wrap, and then a room could hold the last word of a
/// row and not the first.
#[test]
fn an_index_that_could_wrap_is_left_alone() {
    let mut words = words(PROBE_4);
    let mut at = 5;
    while at < words.len() {
        if words[at] as u16 == 194 {
            words[at] = 5 << 16 | 128;
        }
        at += (words[at] >> 16) as usize;
    }
    assert!(gated(&words));
    assert_eq!(coalesce(&words), None);
}

#[test]
fn a_loops_header_is_left_alone() {
    let words = words(PROBE_4);
    // (as good as a loop: the pass asks for no more than the merge)
    let end = insts(&words)
        .iter()
        .rev()
        .take(2)
        .map(|i| i.len())
        .sum::<usize>();
    let mut looped = words[..words.len() - end].to_vec();
    looped.extend([4 << 16 | 246, 1, 1, 0]);
    looped.extend(&words[words.len() - end..]);
    assert_eq!(coalesce(&looped), None);
}

#[test]
fn what_is_no_module_is_left_alone() {
    let whole = words(FOLD_4);
    assert_eq!(coalesce(&[]), None);
    assert_eq!(coalesce(&whole[1..]), None);
    // Cut anywhere, or with a word broken: no panic.
    for n in 0..whole.len() {
        let _ = coalesce(&whole[..n]);
        for bad in [0, 1, 0xffff_ffff, 0x0001_00a9] {
            let mut broken = whole.clone();
            broken[n] = bad;
            let _ = coalesce(&broken);
        }
    }
}

/// `spirv-val`, where there is one on the path.
#[test]
fn the_rewritten_modules_are_valid() {
    let dir = tempfile::tempdir().expect("a folder");
    for (i, program) in [
        PROBE_2,
        PROBE_3,
        PROBE_4,
        PROBE_4_RAW,
        PROBE_GAP,
        CONSTS,
        AGAIN,
        FOLD_2,
        FOLD_3,
        FOLD_4,
    ]
    .iter()
    .enumerate()
    {
        let (_, after, _) = grouped(program);
        let file = dir.path().join(format!("{i}.spv"));
        let bytes: Vec<u8> = after.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&file, bytes).expect("written");
        let ran = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&file)
            .output();
        let Ok(out) = ran else {
            eprintln!("not checked: spirv-val is not on the path");
            return;
        };
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "program {i}: {said}");
    }
}
