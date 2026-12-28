//! The blocks' own buffers ([`fill_lane`]) go with their blocks, and copies in a
//! row are one region.

use super::*;

#[test]
fn vk_gpu_w15c_a_blocks_buffer_goes_with_the_block() {
    let Some(k) = Kit::for_test() else { return };
    let mut p = pool(k);
    let n = 3 * block_pages();
    let pages: Vec<PhysPage> = (0..n).map(|i| page(78, i)).collect();
    let got = p.back(&k.dev, &pages).unwrap();
    let at: PageMap<Backing> = (got.iter().enumerate())
        .map(|(i, &(_, b))| (i as u64 * PAGE, b))
        .collect();
    let fills = [fill_lane::Fill {
        src: vk::Buffer::null(),
        src_offset: 512,
        dst: 0,
        len: u64::from(n) * PAGE,
    }];
    let copies = p.fill_copies(&k.dev, &fills, &at).expect("buffers");
    // Every page once, at its own backing.
    let mut bytes = 0;
    for c in &copies {
        for r in &c.regions {
            for i in 0..r.size / PAGE {
                let b = at[&(r.src_offset - 512 + i * PAGE)];
                assert_eq!(c.dst, p.fill_buffer_of(b.block));
                assert_eq!(r.dst_offset + i * PAGE, u64::from(b.page) * PAGE);
            }
            bytes += r.size;
        }
    }
    assert_eq!(bytes, u64::from(n) * PAGE);
    let runs = 1 + got
        .windows(2)
        .filter(|w| (w[0].1.block, w[0].1.page + 1) != (w[1].1.block, w[1].1.page))
        .count();
    let regions: usize = copies.iter().map(|c| c.regions.len()).sum();
    assert_eq!(regions, runs, "a region a run");
    // The blocks go, and one in the same place gets a buffer of its own.
    let backs: Vec<Backing> = got.iter().map(|g| g.1).collect();
    let empty = p.reclaim_and_take_with_cushion(&backs, 0);
    assert!(empty.free(&k.dev.device) >= 3 * block_bytes());
    let got = p.back(&k.dev, &pages[..1]).unwrap();
    let at = PageMap::from_iter([(0, got[0].1)]);
    let one = [fill_lane::Fill {
        len: PAGE,
        ..fills[0]
    }];
    assert_eq!(p.fill_copies(&k.dev, &one, &at).unwrap().len(), 1);
    let _ = p
        .reclaim_and_take_with_cushion(&[got[0].1], 0)
        .free(&k.dev.device);
    k.vvl_check().unwrap();
}
