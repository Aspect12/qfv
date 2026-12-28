use super::*;

mod pages;

std::thread_local! {
    /// This thread stages pages as with `VICTORY_VK_ARCH_A_AVX2=0`.
    pub(super) static OLD_WAY: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A group's lanes as two words, at every start and length.
#[test]
fn vk_cpu_arch_a_lane_masks_cover_the_lanes() {
    for lane0 in 0..GROUP_SLOTS {
        for take in 1..=GROUP_SLOTS - lane0 {
            let m = lane_mask(lane0, take);
            for lane in 0..GROUP_SLOTS {
                let on = m[lane as usize >> 6] >> (lane & 63) & 1 != 0;
                assert_eq!(on, (lane0..lane0 + take).contains(&lane), "{lane0} {take}");
            }
        }
    }
}

/// The lanes the pre-filter passes over on a card slot are the ones
/// `classify` calls the card's plain ones with nothing to note.
#[test]
fn vk_cpu_arch_a_plain_lanes_need_nothing_of_the_cpu() {
    let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
    // SAFETY: the bytes outlive the core.
    let x = unsafe { XCore::new(stage.as_mut_ptr().cast(), 256) };
    x.shape_state[5].store(1, Relaxed);
    x.shape_state[6].store(2, Relaxed);
    let tag = crate::descriptor::VIEW_TAG;
    let placed = |kind: u32, n: u32, base: u64| {
        [tag, base as u32, kind << 30 | n << 8 | (base >> 32) as u32]
    };
    let cases: [([u32; 3], bool); 12] = [
        ([0; 3], true),
        ([1, 2, 3], true),
        ([u32::MAX, 2, 3], true),
        // A record past the page.
        ([u32::MAX; 3], false),
        // A constant buffer view.
        ([tag, 0x1000, 1 << 30], true),
        // Placed buffer views: of a shape on the card, of one the CPU's,
        // of one not seen, at no address, past the card's shapes.
        (placed(2, 5, 0x12_3456_7890), true),
        (placed(2, 6, 0x12_3456_7890), false),
        (placed(2, 7, 0x12_3456_7890), false),
        (placed(2, 5, 0), false),
        (placed(2, xl::SHAPE_CAP as u32 + 5, 0x1000), false),
        // A placed texture view, a dictionary record.
        (placed(3, 5, 0x1000), false),
        ([tag, 9, 1], false),
    ];
    let mut words = [[0u32; 3]; GROUP_SLOTS as usize];
    for (k, w) in words.iter_mut().enumerate() {
        *w = cases[k % cases.len()].0;
    }
    // The same of the records where they lie, for every run of lanes.
    let mut page = [[0x5au8; 32]; GROUP_SLOTS as usize];
    for (r, w) in page.iter_mut().zip(&words) {
        for (b, w) in r.chunks_exact_mut(4).zip(w) {
            b.copy_from_slice(&w.to_le_bytes());
        }
    }
    for lane0 in 0..GROUP_SLOTS {
        for take in 1..=GROUP_SLOTS - lane0 {
            let src = page[lane0 as usize..(lane0 + take) as usize].as_flattened();
            let was = plain_lanes(&x, &words, lane0, take);
            assert_eq!(plain_run(&x, src, lane0), was, "{lane0} {take}");
        }
    }
    let m = plain_lanes(&x, &words, 3, 120);
    for lane in 0..GROUP_SLOTS as usize {
        let on = m[lane >> 6] >> (lane & 63) & 1 != 0;
        let want = (3..123).contains(&lane) && cases[lane % cases.len()].1;
        assert_eq!(on, want, "lane {lane}: {:x?}", words[lane]);
    }
}

/// A run of any length from any lane is copied and sorted with AVX2 as a record
/// at a time, and its plain lanes are the ones [`plain_run`] tells.
#[test]
fn vk_cpu_arch_a_avx2_copies_and_sorts_as_one_by_one() {
    let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
    // SAFETY: the bytes outlive the core.
    let x = unsafe { XCore::new(stage.as_mut_ptr().cast(), 256) };
    for n in 0..8 {
        x.shape_state[n].store((n % 3) as u8, Relaxed);
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) as u32 % n
    };
    let tag = crate::descriptor::VIEW_TAG;
    let mut kinds = [0u32; 5];
    for round in 0..40 {
        let mut page = [[0u8; 32]; GROUP_SLOTS as usize];
        for r in page.iter_mut() {
            let kind = below(4) << 30;
            let w = match below(10) {
                0 => [0; 3],
                1 => [u32::MAX; 3],
                2 => [tag ^ 1 << below(32), below(9), kind | below(9)],
                // (All ones but for a word.)
                3 => [[tag, u32::MAX, u32::MAX], [u32::MAX, 0, u32::MAX]][below(2) as usize],
                4 => [tag, 0, kind],
                _ => [tag, below(9), kind | below(9) << 8 | below(2)],
            };
            for (b, w) in r.chunks_exact_mut(4).zip(w) {
                b.copy_from_slice(&w.to_le_bytes());
            }
            for b in r[12..].iter_mut() {
                *b = below(256) as u8;
            }
        }
        for lane0 in 0..GROUP_SLOTS {
            let take = match round {
                0 => GROUP_SLOTS - lane0,
                _ => 1 + below(GROUP_SLOTS - lane0),
            };
            let recs = &page[lane0 as usize..(lane0 + take) as usize];
            let src = recs.as_flattened();
            let mut to = [[0xa5u8; 32]; GROUP_SLOTS as usize + 1];
            let one = sorted_scalar(&mut to[..take as usize], recs);
            assert_eq!(to[..take as usize], *recs);
            assert_eq!(to[take as usize], [0xa5; 32]);
            let mut to = [[0xa5u8; 32]; GROUP_SLOTS as usize + 1];
            let any = copy_sorted(to[..take as usize].as_flattened_mut(), src);
            assert_eq!(any, one, "{lane0} {take}");
            assert_eq!(to[..take as usize], *recs);
            assert_eq!(to[take as usize], [0xa5; 32], "one past the end");
            assert_eq!(
                any.plain_lanes(&x, src, lane0),
                plain_run(&x, src, lane0),
                "{lane0} {take}"
            );
            // Each record is of one kind, or past the page.
            let all = [one.plain, one.placed, one.entries, one.textures];
            let past = recs.iter().filter(|r| words32(r) == [u32::MAX; 3]).count() as u32;
            let sum: u32 = all.iter().map(|m| m.count_ones()).sum();
            assert_eq!(sum + past, take);
            for (n, m) in kinds.iter_mut().zip(all) {
                *n += m.count_ones();
            }
            kinds[4] += past;
        }
    }
    assert!(kinds.iter().all(|&n| n > 100), "{kinds:?}");
}

/// What sorting a page's 128 records takes, decoded one by one and where they
/// lie, over 4 MiB of them (the least of many turns: other work on the PC only
/// adds). Prints; asserts nothing about time.
#[test]
#[ignore]
fn vk_cpu_p99_bench_arch_a_plain_lanes() {
    let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
    // SAFETY: the bytes outlive the core.
    let x = unsafe { XCore::new(stage.as_mut_ptr().cast(), 256) };
    let tag = crate::descriptor::VIEW_TAG;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut pages = vec![[[0u8; 32]; GROUP_SLOTS as usize]; 1024];
    for r in pages.iter_mut().flatten() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let n = (seed >> 40) as u32 % 2048;
        x.shape_state[n as usize].store(1, Relaxed);
        let w = match seed % 12 {
            0..5 => [tag, n << 8, 1 << 30],
            5..9 => [tag, n << 8 | 16, 2 << 30 | n << 8],
            9..11 => [tag, n, 5],
            _ => [0; 3],
        };
        for (b, w) in r.chunks_exact_mut(4).zip(w) {
            b.copy_from_slice(&w.to_le_bytes());
        }
    }
    let mut to = vec![0u8; 4096];
    let mut least = [f64::MAX; 3];
    for turn in 0..600 {
        let way = turn % 3;
        let t = std::time::Instant::now();
        for p in &pages {
            let src = p.as_flattened();
            if way == 2 {
                let m = copy_sorted(&mut to, src).plain_lanes(&x, src, 0);
                std::hint::black_box((&to, m));
                continue;
            }
            to.copy_from_slice(src);
            let m = if way == 1 {
                plain_run(&x, src, 0)
            } else {
                let mut words = [[0u32; 3]; GROUP_SLOTS as usize];
                for (w, r) in words.iter_mut().zip(p) {
                    *w = words32(r);
                }
                plain_lanes(&x, &words, 0, GROUP_SLOTS)
            };
            std::hint::black_box((&to, m));
        }
        let ns = t.elapsed().as_nanos() as f64 / pages.len() as f64;
        let at = &mut least[way];
        *at = at.min(ns);
    }
    eprintln!(
        "a page's copy and sort: {:.0} ns decoded, {:.0} ns where it lies, {:.0} ns as it is copied",
        least[0], least[1], least[2]
    );
}

#[test]
fn vk_cpu_arch_a_only_plain_cpu_state_is_handed_to_the_card() {
    for texel in [false, true] {
        assert!(handable(0, 0, texel));
        assert!(handable(code(NullKind::Uniform), 0, texel));
        assert!(handable(code(NullKind::Storage) | HAS_STRIDE, 0, texel));
        assert!(handable(code(NullKind::Uniform) | HAS_TITLE, 0, texel));
        assert!(!handable(code(NullKind::Storage), 7, texel), "a texture id");
        assert!(!handable(code(NullKind::SampledImage), 0, texel));
        assert!(!handable(code(NullKind::StorageImage), 0, texel));
        assert!(!handable(code(NullKind::UniformTexel), 0, texel));
        assert!(!handable(code(NullKind::Storage) | HAS_ACCEL, 0, texel));
        assert!(!handable(
            code(NullKind::SampledImage) | HAS_ACCEL,
            0,
            texel
        ));
    }
    // V3: a typed view's slot (a storage descriptor, its texel one in
    // binding 1) is the card's when the card writes binding 1.
    let typed = code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE;
    assert!(!handable(typed, 0, false));
    assert!(handable(typed, 0, true));
    assert!(!handable(typed | HAS_ACCEL, 0, true));
}

#[test]
fn vk_cpu_arch_a_a_plain_image_slot_is_handed_over_once_let_go_of() {
    // Fix 1b: sampled and storage images (pinned or not) are let go of
    // and handed over; texel and structure state is not.
    assert!(image_plain(code(NullKind::SampledImage)));
    assert!(image_plain(code(NullKind::StorageImage)));
    assert!(image_plain(code(NullKind::SampledImage) | HAS_TITLE));
    assert!(!image_plain(code(NullKind::SampledImage) | HAS_ACCEL));
    assert!(!image_plain(code(NullKind::StorageImage) | HAS_TEXEL));
    assert!(!image_plain(code(NullKind::Storage)));
    assert!(!image_plain(code(NullKind::UniformTexel)));
    assert!(!image_plain(0));
    // Never both: a plain buffer slot is `handable`, an image one is not.
    for k in 0..=255u8 {
        for texel in [false, true] {
            assert!(
                !(image_plain(k) && handable(k, 0, texel)),
                "kind byte {k:#x}"
            );
        }
    }
}

#[test]
fn vk_cpu_arch_a_cpu_items_keep_slot_order_and_what_was_decoded() {
    let mut c = Cpu::new();
    c.push(7, Some(([1, 2, 3], 9)));
    c.push(8, None);
    c.push(130, Some(([4, 5, 6], 11)));
    let got: Vec<(u32, [u32; 3], u64)> = c.items.iter().map(|i| (i.slot, i.words, i.fp)).collect();
    assert_eq!(
        got,
        vec![(7, [1, 2, 3], 9), (8, [0; 3], 0), (130, [4, 5, 6], 11)]
    );
}

#[test]
fn vk_cpu_arch_a_dict_reasons_count_apart() {
    let mut t = Tally::default();
    for why in [
        DictWhy::Img,
        DictWhy::Img,
        DictWhy::Texel(W_SAMPLER),
        DictWhy::Texel(W_MOVED),
        DictWhy::Texel(W_MOVED),
        DictWhy::Busy,
        DictWhy::Cap,
        DictWhy::ImgStatic,
    ] {
        t.dict(why);
    }
    assert_eq!(t.dict, [2, 3, 1, 1, 1]);
    // V4: the card kinds `dict_state` keeps apart (6 bits).
    let kinds = [WC_PLAIN, WC_TEXEL, WC_NULL, img::WC_IMG, WC_NULL_IMG];
    for (k, a) in kinds.iter().enumerate() {
        assert!(*a < 64);
        assert!(kinds[k + 1..].iter().all(|b| b != a));
    }
    assert_eq!((t.dx[W_SAMPLER as usize], t.dx[W_MOVED as usize]), (1, 2));
    assert_eq!((D_CARD, D_IMG, D_OTHER), (1, 2, 3));
    // `dict_state`'s words: the generation (30 bits), the reason, the
    // state, apart.
    let generation = xl::DICT_CAP as u32 * 4 - 3;
    let w = dict_word(generation, W_MOVED, D_OTHER);
    assert_eq!(
        (w >> 8, w >> 2 & 0x3f, w & 3),
        (u64::from(generation), 6, D_OTHER)
    );
    let w = dict_word(0x3fff_ffff, WC_TEXEL, D_CARD);
    assert_eq!((w >> 8, w >> 2 & 0x3f, w & 3), (0x3fff_ffff, 1, D_CARD));
    assert!(
        Class::Card {
            texel: true,
            img: false
        }
        .card()
            && Class::PLAIN.card()
    );
    assert!(
        Class::Card {
            texel: false,
            img: true
        }
        .card()
    );
    assert!(!Class::Dict(DictWhy::Img).card() && !Class::Tex.card());
    assert!(!Class::Dict(DictWhy::ImgStatic).card());
}

#[test]
fn vk_cpu_arch_a_verify_skips_a_slot_a_later_batch_staged_or_the_card_deferred() {
    let null = [0u8; 16];
    let desc = [7u8; 16];
    let w = |b0: [u8; 16], st: (u32, u64)| Want {
        b0,
        st,
        b1: None,
        b2: None,
        img: None,
    };
    let want = w(desc, (4, 0x1000));
    // Run 2420's three mismatches: batch N's expectation checked after a
    // later batch's prelude wrote the slot (the record went away and
    // came back in the title meanwhile).
    assert_eq!(
        verdict(10, 11, true, true, want, w(null, (0, 0)), null),
        Verdict::Later
    );
    assert_eq!(
        verdict(
            10,
            12,
            true,
            true,
            w(null, (0, 0)),
            w(desc, (1, 0x42b1fc0)),
            null
        ),
        Verdict::Later
    );
    assert_eq!(verdict(10, 10, true, true, want, want, null), Verdict::Ok);
    assert_eq!(
        verdict(10, 10, true, true, want, w(null, (4, 0x1000)), null),
        Verdict::Deferred
    );
    assert_eq!(
        verdict(10, 10, true, true, want, w(null, (0, 0)), null),
        Verdict::Bad
    );
    assert_eq!(
        verdict(10, 10, false, true, want, w(null, (0, 0)), null),
        Verdict::Skip
    );
    assert_eq!(
        verdict(10, 10, true, false, want, w(null, (0, 0)), null),
        Verdict::Skip
    );
    // V3: binding 1 is compared when the expectation has it (a typed
    // view's texel descriptor, the texel null under anything else).
    let texel = [9u8; 16];
    let want1 = Want {
        b1: Some(texel),
        ..want
    };
    let got1 = |b1| Want { b1, ..want };
    assert_eq!(
        verdict(10, 10, true, true, want1, got1(Some(texel)), null),
        Verdict::Ok
    );
    assert_eq!(
        verdict(10, 10, true, true, want1, got1(Some(null)), null),
        Verdict::Bad,
        "a texel descriptor the card did not write"
    );
    assert_eq!(
        verdict(10, 10, true, true, want, got1(Some(texel)), null),
        Verdict::Ok,
        "binding 1 not checked"
    );
    // V4: binding 2 likewise (a texture view's descriptor).
    let image = [5u8; 16];
    let want2 = Want {
        b0: image,
        st: (0, 0),
        b2: Some(image),
        img: Some((3, 7, 1)),
        ..want
    };
    let got2 = |b2| Want { b2, ..want2 };
    assert_eq!(
        verdict(10, 10, true, true, want2, got2(Some(image)), null),
        Verdict::Ok
    );
    assert_eq!(
        verdict(10, 10, true, true, want2, got2(Some(null)), null),
        Verdict::Bad,
        "an image the card did not write in binding 2"
    );
}

#[test]
fn vk_cpu_arch_a_img_classes_and_eligibility() {
    // A texture view is the card's only in the ring (the sweep's range).
    assert_eq!(DictWhy::ImgStatic.idx(), 4);
    assert_ne!(img::WC_IMG, WC_NULL_IMG);
    assert!(null_img_on() || std::env::var("VICTORY_VK_GPU_DESC_XLAT_NULL_IMG").is_ok());
}

#[test]
fn vk_cpu_arch_a_placed_parts_split_as_the_card_does() {
    // kind 2, shape 5, base 0x12_3456_7890 (40 bits).
    let base = 0x12_3456_7890u64;
    let payload = 5u64 << 40 | base;
    let words = [
        crate::descriptor::VIEW_TAG,
        payload as u32,
        (payload >> 32) as u32 | 2 << 30,
    ];
    assert_eq!(crate::descriptor::placed_parts(words), (base, 5));
}

/// The image table's versions run 1 ..= the mask, then 1 again: never 0, the
/// zeroed table's.
#[test]
fn vk_cpu_arch_a_an_image_version_is_never_zero() {
    let mask = victory_vk::desc::xlat::IMG_VER_MASK;
    assert_eq!(img::next_ver(0), 1);
    assert_eq!(img::next_ver(1), 2);
    assert_eq!(img::next_ver(mask - 1), mask);
    assert_eq!(img::next_ver(mask), 1);
    assert_eq!(img::next_ver(u32::MAX), 1);
}

/// A view the CPU has "for a while" is asked for again once a frame and no
/// more; one not known yet, always; one the CPU has for good, never.
#[test]
fn vk_cpu_arch_a_a_view_is_asked_for_again_once_a_frame() {
    use super::classify::{D_CARD, D_OTHER};
    // An entry of the table no other test uses.
    let i = victory_vk::desc::xlat::DICT_CAP as u32 - 1;
    let again = D_IMG | u64::from(img::W_AGAIN) << 2;
    for frame in [1000, 1001, 1002] {
        assert!(img::asked_again(again, i, frame), "first in {frame}");
        assert!(!img::asked_again(again, i, frame), "again in {frame}");
        assert!(!img::asked_again(again, i, frame));
    }
    for _ in 0..2 {
        assert!(img::asked_again(0, i, 1002), "nothing known of it");
        assert!(!img::asked_again(D_IMG, i, 1003), "an image's for good");
        assert!(!img::asked_again(D_CARD, i, 1003));
        assert!(!img::asked_again(D_OTHER, i, 1003));
    }
    assert!(img::asked_again(again, i, 1003), "the others left no mark");
}

/// A staging's list goes back to the thread empty, with its memory, unless a
/// whole table's copy made it long.
#[test]
fn vk_cpu_arch_a_a_page_reuses_the_last_ones_list() {
    let fill = |n: u32| {
        let mut c = Cpu::new();
        assert!(c.items.is_empty());
        for s in 0..n {
            c.push(s, None);
        }
        (c.items.as_ptr(), c.items.capacity())
    };
    let first = fill(100);
    assert_eq!(fill(100), first, "the same memory");
    // One made while another is in use has its own.
    let outer = Cpu::new();
    assert_ne!(fill(100).0, first.0);
    drop(outer);
    assert_eq!(fill(100), first);
    fill(3 * w31::LIST as u32);
    assert!(Cpu::new().items.capacity() <= w31::LIST);
}
