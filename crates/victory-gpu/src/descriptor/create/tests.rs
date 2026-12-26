//! Views made the quick way name what the long way names.

use super::*;

/// A small xorshift: the same cases every run.
struct Rand(u64);

impl Rand {
    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        all[(self.0 % all.len() as u64) as usize]
    }
}

/// A placed view as a title may describe it: now and then of a texture, with
/// other bytes where a description leaves words open.
fn placed(r: &mut Rand) -> (bool, [u32; 14], [u32; 16]) {
    let junk = [0, 7, 0xdead_beef];
    let mut res = [0u32; 14];
    (res[0], res[1], res[13]) = (r.of(&[1, 1, 1, 3]), r.of(&junk), r.of(&junk));
    (res[2], res[4], res[5]) = (r.of(&[0, 0x1_0000]), r.of(&[64, 4096, 9000]), r.of(&[0, 1]));
    (res[6], res[7], res[9]) = (1, 0x1_0001, r.of(&[0, 1]));
    (res[11], res[12]) = (r.of(&[0, 1]), r.of(&[0, 4, 1 << 30]));
    let mut view = [0u32; 16];
    for w in &mut view {
        *w = r.of(&[0, 1, 5]);
    }
    (view[1], view[3], view[9]) = (r.of(&[1, 1, 1, 4]), r.of(&junk), r.of(&junk));
    (view[10], view[11]) = (r.of(&[0, 0x1000, 0x2_3400]), r.of(&[0, 1, 0xff]));
    let unordered = r.of(&[true, false]);
    if unordered {
        // No padding here: the high half of the first element, whose offset in
        // bytes must fit 64 bits.
        view[3] = r.of(&[0, 7]);
    }
    (unordered, res, view)
}

/// A buffer's quick record is the one of its whole shape, whoever numbered it
/// first, and the view it names is the title's with its open words zero.
#[test]
fn a_placed_buffers_quick_record_is_the_one_of_its_shape() {
    let slot = [0u32; 8];
    let at = slot.as_ptr() as u64;
    let mut r = Rand(0x5EED_0FB0);
    let mut quick = 0;
    for _ in 0..20_000 {
        let (unordered, res, view) = placed(&mut r);
        let taken = placed_buffer(at, unordered, &res, &view);
        assert_eq!(taken, res[0] == 1 && view[1] == 1);
        if !taken {
            continue;
        }
        quick += 1;
        let words = record_words(at);
        let (res, view) = (
            victory_decode::view::placed_resource_words(res, true),
            victory_decode::view::placed_view_words(view, unordered, true),
        );
        let whole = View::Placed(unordered, res, view);
        assert_eq!(view_of_words(words), Some(whole.clone()));
        assert_eq!([words[1], words[2]], words_for(whole));
    }
    assert!(quick > 5000, "{quick}");
}

/// Threads that meet the same new shapes at once give each one number.
#[test]
fn new_shapes_have_one_number_on_every_thread() {
    let one = |t: usize| {
        (0..3000)
            .map(|i| {
                let i = (i * [1, 7, 11, 13][t]) % 3000;
                let mut res = [0u32; 14];
                (res[0], res[4]) = (1, 0x77_0000 + i as u32);
                let mut view = [0u32; 16];
                (view[1], view[7], view[10]) = (1, 16, 0x1000);
                let slot = [0u32; 8];
                let at = slot.as_ptr() as u64;
                assert!(placed_buffer(at, false, &res, &view));
                (i, record_words(at))
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let all: Vec<_> = std::thread::scope(|s| {
        let all: Vec<_> = (0..4).map(|t| s.spawn(move || one(t))).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(all.iter().all(|a| a == &all[0]));
    let distinct: std::collections::BTreeSet<_> = all[0].values().collect();
    assert_eq!(distinct.len(), 3000);
}
