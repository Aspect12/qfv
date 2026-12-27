//! The barriers around flushed value writes ([`value_order`]).

use std::sync::atomic::Ordering::Relaxed;

use super::*;

/// A write between a dispatch and the title's barrier: the drain before it is as
/// wide as ever on its source side and reaches the transfer alone, the barrier
/// behind it has all of the title's scopes and the readers of the value, and a
/// dispatch behind both sees the value and what the first dispatch wrote.
#[test]
fn vk_gpu_serial_the_titles_barrier_goes_behind_the_values_it_flushes() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "value-order");
    let count = counter_pipeline(&w);
    let read = bounded_pipeline(&w, 0);
    for after in [false, true] {
        value_order::SET.store(1 + u8::from(after), Relaxed);
        let vals = filled(dev, &[]);
        let out = filled(dev, &[]);
        out.words()[..8].fill(0xFFFF_FFFF);
        let mut r = w.recorder(dev);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, vals.address);
        r.dispatch(5, 1, 1);
        r.write_value_buf(vw(0x7004, vals.address + 4, 22, false), vals.buffer, 4);
        r.fence_log.clear();
        let title = [ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }];
        r.barrier_scoped(&title, false);
        r.set_pipeline(&read);
        r.set_root_view_range(Bind::Compute, Stage::Compute, 0, vals.address, 32);
        r.set_root_view(Bind::Compute, Stage::Compute, 1, out.address);
        r.dispatch(1, 1, 1);
        let told: Vec<Dep> = r
            .fence_log
            .iter()
            .filter_map(|e| match *e {
                FenceEv::Barrier(ss, sa, ds, da) => Some((ss, sa, ds, da)),
                _ => None,
            })
            .collect();
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let [drain, behind] = told[..] else {
            panic!("one barrier each side: {told:?}");
        };
        // (Nothing is known of what ran before the list: every stage.)
        assert!(drain.0.contains(S::ALL_COMMANDS) && drain.1.contains(A::MEMORY_WRITE));
        assert!(drain.2.contains(S::TRANSFER) && drain.3.contains(A::TRANSFER_WRITE));
        assert!(behind.0.contains(S::TRANSFER) && behind.1.contains(A::TRANSFER_WRITE));
        assert!(behind.2.contains(VALUE_READERS.0) && behind.3.contains(VALUE_READERS.1));
        let wide = |d: Dep| d.2.contains(S::ALL_COMMANDS);
        assert_eq!((wide(drain), wide(behind)), (!after, after));
        if after {
            assert_eq!((drain.2, drain.3), (S::TRANSFER, A::TRANSFER_WRITE));
            // The title's own source, which the dispatch is in.
            assert!(behind.0.contains(S::COMPUTE_SHADER) && behind.1.contains(A::SHADER_WRITE));
        }
        w.run(dev, r.finish().unwrap());
        assert_eq!(&out.words()[..4], &[5, 22, 0, 0], "after: {after}");
        dev.free(&vals);
        dev.free(&out);
    }
    value_order::SET.store(0, Relaxed);
    w.end(dev);
    k.vvl_check().unwrap();
}
