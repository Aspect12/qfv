use super::super::fixtures::{MESH, PIXEL_A, PIXEL_B};
use super::*;

const TRIANGLE_INDICES: u32 = 5296;
const PER_PRIMITIVE: u32 = 5271;

/// Each instruction of `words`, without its header.
fn insts(words: &[u32]) -> Vec<&[u32]> {
    let mut at = 5;
    let mut out = Vec::new();
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        out.push(&words[at..at + n]);
        at += n;
    }
    assert_eq!(at, words.len());
    out
}

/// The decorations of each `Location` output, by location and component, the
/// ids left out.
fn outputs(words: &[u32]) -> BTreeMap<(u32, u32), Vec<Vec<u32>>> {
    let all = insts(words);
    let vars = all
        .iter()
        .filter(|i| i[0] & 0xffff == op::VARIABLE && i[3] == OUTPUT);
    let mut out = BTreeMap::new();
    for v in vars {
        let of: Vec<Vec<u32>> = all
            .iter()
            .filter(|i| i[0] & 0xffff == op::DECORATE && i[1] == v[2])
            .map(|i| i[2..].to_vec())
            .collect();
        let find = |d: u32| of.iter().find(|x| x[0] == d).map(|x| x[1]);
        if let Some(at) = find(LOCATION) {
            out.insert((at, find(COMPONENT).unwrap_or(0)), of);
        }
    }
    out
}

/// What is not gone is there still, word for word and in its order; nothing
/// names a variable that is.
fn only_left_out(before: &[u32], after: &[u32]) {
    let (b, a) = (insts(before), insts(after));
    let entry = |i: &&[u32]| i[0] & 0xffff == op::ENTRY_POINT;
    let mut rest = b.iter().filter(|i| !entry(i));
    for i in a.iter().filter(|i| !entry(i)) {
        assert!(rest.any(|r| r == i), "{i:x?} is new or out of its order");
    }
    assert_eq!(before[..5], after[..5]);
    let results = |of: &[&[u32]]| -> HashSet<u32> {
        of.iter()
            .filter(|i| matches!(i[0] & 0xffff, op::VARIABLE | op::ACCESS_CHAIN))
            .map(|i| i[2])
            .collect()
    };
    let (had, has) = (results(&b), results(&a));
    for i in &a {
        let ids = match i[0] & 0xffff {
            op::ENTRY_POINT => &i[interface(i).unwrap()..],
            op::DECORATE | op::NAME | op::STORE => &i[1..2],
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => &i[3..4],
            op::LOAD => &i[3..4],
            _ => &[],
        };
        for id in ids.iter().filter(|id| had.contains(id)) {
            assert!(has.contains(id), "{id} is gone, but not from {i:x?}");
        }
    }
}

fn builtins(words: &[u32]) -> Vec<Vec<u32>> {
    const BUILT_IN: u32 = 11;
    let all = insts(words);
    let of = |i: &&&[u32]| match i[0] & 0xffff {
        op::DECORATE => i[2] == BUILT_IN,
        op::MEMBER_DECORATE => i[3] == BUILT_IN,
        _ => false,
    };
    all.iter().filter(of).map(|i| i.to_vec()).collect()
}

fn at(words: &[u32]) -> Vec<(u32, u32)> {
    outputs(words).into_keys().collect()
}

#[test]
fn without_a_pixel_program_only_built_ins_stay() {
    let (out, stats) = trim(MESH, &Reads::nothing()).expect("outputs to leave out");
    assert_eq!(at(MESH).len(), 14);
    assert!(outputs(&out).is_empty());
    assert_eq!((stats.before, stats.after), (49, 0));
    // Position, clip and cull distance, the triangles.
    assert_eq!(builtins(&out), builtins(MESH));
    assert!(
        builtins(&out)
            .iter()
            .any(|i| i.last() == Some(&TRIANGLE_INDICES))
    );
    only_left_out(MESH, &out);
    assert!(trim(&out, &Reads::nothing()).is_none(), "nothing is left");
}

#[test]
fn what_a_pixel_program_reads_stays_with_its_decorations() {
    let whole = outputs(MESH);
    for (pixel, want, after) in [
        (PIXEL_A, vec![(0, 0), (2, 0), (4, 2)], 4 + 1 + 2),
        (PIXEL_B, vec![(1, 0), (3, 0), (12, 0)], 12),
    ] {
        let reads = Reads::of_pixel(pixel).expect("a pixel program");
        let (out, stats) = trim(MESH, &reads).expect("outputs to leave out");
        assert_eq!(at(&out), want);
        for (at, of) in outputs(&out) {
            assert_eq!(of, whole[&at], "the decorations of {at:?}");
        }
        assert_eq!((stats.before, stats.after), (49, after));
        assert_eq!(builtins(&out), builtins(MESH));
        only_left_out(MESH, &out);
    }
    // (the modes are there to be lost)
    let has = |at: (u32, u32), d: u32| whole[&at].iter().any(|x| x[0] == d);
    const NO_PERSPECTIVE: u32 = 13;
    const FLAT: u32 = 14;
    assert!(has((2, 0), FLAT) && has((3, 0), NO_PERSPECTIVE) && has((12, 0), PER_PRIMITIVE));
}

#[test]
fn a_program_whose_outputs_are_all_read_is_left_as_it_is() {
    let all = Reads((0..=12).map(|l| (l, 0xf)).collect());
    assert!(trim(MESH, &all).is_none());
}

/// `MESH` with `edit` made to its instructions.
fn edited(edit: impl FnOnce(&mut Vec<Vec<u32>>)) -> Vec<u32> {
    let mut all: Vec<Vec<u32>> = insts(MESH).iter().map(|i| i.to_vec()).collect();
    edit(&mut all);
    let mut out = MESH[..5].to_vec();
    out.extend(all.into_iter().flatten());
    out
}

fn variable_at(words: &[Vec<u32>], location: u32) -> u32 {
    let of = |i: &&Vec<u32>| i[0] & 0xffff == op::DECORATE && i[2..] == [LOCATION, location];
    words.iter().find(of).expect("a variable there")[1]
}

#[test]
fn an_output_that_is_read_back_stays() {
    // A load through the chain that its store goes by.
    let words = edited(|all| {
        let var = variable_at(all, 7);
        let chain = |i: &Vec<u32>| i[0] & 0xffff == op::ACCESS_CHAIN && i[3] == var;
        let at = all.iter().position(chain).expect("its chain");
        let load = vec![4 << 16 | op::LOAD, 1, 60_000, all[at][2]];
        all.insert(at + 1, load);
    });
    let (out, stats) = trim(&words, &Reads::nothing()).expect("the others go");
    assert_eq!(at(&out), [(7, 0)]);
    assert_eq!(stats.after, 4);
    only_left_out(&words, &out);

    // One that is handed on whole, by an instruction that is not known here.
    let words = edited(|all| {
        let var = variable_at(all, 9);
        let end = all.len() - 1;
        all.insert(end, vec![3 << 16 | 4999, 1, var]);
    });
    let (out, _) = trim(&words, &Reads::nothing()).expect("the others go");
    assert_eq!(at(&out), [(9, 0)]);
}

#[test]
fn a_literal_that_equals_an_id_keeps_nothing() {
    let words = edited(|all| {
        let var = variable_at(all, 5);
        let first = all.iter().position(|i| i[0] & 0xffff == op::CONSTANT);
        let ty = all[first.unwrap()][1];
        all.insert(
            first.unwrap(),
            vec![4 << 16 | op::CONSTANT, ty, 60_000, var],
        );
    });
    let (out, _) = trim(&words, &Reads::nothing()).unwrap();
    assert!(outputs(&out).is_empty());
}

#[test]
fn a_module_that_is_not_known_is_left_as_it_is() {
    let none = Reads::nothing();
    assert!(trim(&[], &none).is_none());
    assert!(trim(PIXEL_A, &none).is_none(), "not a mesh program");
    assert!(Reads::of_pixel(MESH).is_none(), "not a pixel program");
    assert!(trim(&[&[1], &MESH[1..]].concat(), &none).is_none());
    // Cut short anywhere, or with a word of no sense, it never panics.
    for n in 0..MESH.len() {
        let _ = trim(&MESH[..n], &none);
        let _ = Reads::of_pixel(&PIXEL_B[..n.min(PIXEL_B.len())]);
        for word in [0, u32::MAX, 0x0001_0047, 0x0002_000f, 0x0003_003b] {
            let mut words = MESH.to_vec();
            words[n] = word;
            let _ = trim(&words, &none);
        }
    }
    // A block whose members have locations, and a second entry point.
    let member = edited(|all| {
        let at = all
            .iter()
            .position(|i| i[0] & 0xffff == op::MEMBER_DECORATE);
        let ty = all[at.unwrap()][1];
        let i = vec![5 << 16 | op::MEMBER_DECORATE, ty, 0, LOCATION, 20];
        all.insert(at.unwrap(), i);
    });
    assert!(trim(&member, &none).is_none());
    let twice = edited(|all| {
        let at = all.iter().position(|i| i[0] & 0xffff == op::ENTRY_POINT);
        all.insert(at.unwrap(), all[at.unwrap()].clone());
    });
    assert!(trim(&twice, &none).is_none());
}

/// What the pass costs a pipeline (`--nocapture` shows it).
#[test]
fn the_pass_is_quick() {
    let mut best = std::time::Duration::MAX;
    for _ in 0..200 {
        let began = std::time::Instant::now();
        std::hint::black_box(trim(std::hint::black_box(MESH), &Reads::nothing()));
        best = best.min(began.elapsed());
    }
    eprintln!("{} words in {best:?}", MESH.len());
    assert!(best.as_millis() < 20, "{best:?}");
}
