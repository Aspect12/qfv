//! What is found without the lock is what the table holds.

use std::sync::atomic::AtomicBool;

use super::*;

/// The switch off (a test's A/B).
pub(in crate::descriptor) static OFF: AtomicBool = AtomicBool::new(false);

fn views(n: u32) -> Vec<View> {
    let desc = |k| std::array::from_fn(|i| k * (i as u32 % 3));
    (0..n)
        .flat_map(|k| {
            let r = 0x7e11_0000 + k as usize * 16;
            [
                View::Shader(r, None),
                View::Shader(r, Some([0; 10])),
                View::Shader(r, Some(desc(k + 1))),
                View::Unordered(r, 0, Some([0; 10])),
                View::Unordered(0, r, None),
                View::Placed(k % 2 == 0, [k; 14], [k; 16]),
            ]
        })
        .collect()
}

/// Views that differ have words that differ.
#[test]
fn a_views_words_are_its_own() {
    let mut all = views(200);
    all.extend((0..200).map(|k| View::Constant(k, 1)));
    all.extend((0..200).map(|k| View::Sampler([k; 13])));
    all.extend((0..200).map(|k| View::ConsoleSampler([k; 27])));
    let words: std::collections::BTreeSet<Words> = all.iter().map(words_of).collect();
    let distinct: std::collections::BTreeSet<_> = all.iter().collect();
    assert_eq!(words.len(), distinct.len());
    // And say which view it was.
    for v in &all {
        assert_eq!(view_of(&words_of(v)).as_ref(), Some(v));
    }
    assert_eq!(view_of(&[0; 32]), None);
}

/// Every entry is found, by its words of the time; one that went is not, and
/// what takes its place is found in its stead.
#[test]
fn an_entry_is_found_until_it_goes() {
    let all = views(50);
    for round in 0..3 {
        let named: Vec<_> = all.iter().map(|v| words_for(v.clone())).collect();
        for (v, &words) in all.iter().zip(&named) {
            // (`Placed` is named whole, not by an entry.)
            if words[1] >> KIND_SHIFT == 0 {
                assert_eq!(find(&words_of(v)), Some(words), "{v:?} in round {round}");
                assert_eq!(views_read().entry_of(v), Some(words));
                let [i, generation] = words;
                assert_eq!(entry_read(i, generation), Some(Some(v.clone())));
                assert_eq!(entry_read(i, generation + 1), Some(None));
            }
        }
        for k in 0..50 {
            forget(0x7e11_0000 + k * 16);
        }
        for v in &all {
            if !matches!(v, View::Placed(..)) {
                assert_eq!(find(&words_of(v)), None);
            }
        }
        for (v, [i, generation]) in all.iter().zip(named) {
            if generation >> KIND_SHIFT == 0 {
                assert_eq!(entry_read(i, generation), Some(None), "{v:?} went");
                assert_eq!(view_at_locked(i, generation), None);
            }
        }
    }
}

/// While entries go and others take their places, a view found is found under
/// a generation that was its own.
#[test]
fn a_view_found_while_entries_change_places_is_the_one_asked_for() {
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        let looks: Vec<_> = (0..3)
            .map(|_| {
                s.spawn(|| {
                    let mut found = 0u64;
                    while !stop.load(Relaxed) {
                        for k in 0..64usize {
                            let v = View::Shader(0x5e11_0000 + k * 16, Some([k as u32; 10]));
                            if let Some([i, generation]) = find(&words_of(&v)) {
                                found += 1;
                                // It may have gone since: then nothing is there.
                                if let Some(Some(there)) = entry_read(i, generation) {
                                    assert_eq!(there, v);
                                }
                                if let Some(there) = view_at_locked(i, generation) {
                                    assert_eq!(there, v);
                                }
                            }
                        }
                    }
                    found
                })
            })
            .collect();
        for n in 0..20_000usize {
            let k = n * 7 % 64;
            let v = View::Shader(0x5e11_0000 + k * 16, Some([k as u32; 10]));
            let words = words_for(v.clone());
            assert_eq!(view_at_locked(words[0], words[1]), Some(v));
            forget(0x5e11_0000 + (n * 5 % 64) * 16);
        }
        stop.store(true, Relaxed);
        let found: u64 = looks.into_iter().map(|t| t.join().unwrap()).sum();
        assert!(found > 0);
    });
}
