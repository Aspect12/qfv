//! Runs one thread of a test program on the CPU, over buffers that end where
//! their rooms do: a read or write anywhere else but at the sink panics. The
//! card cannot show that a program never looks past a room; this can.
//!
//! It knows the instructions of [`super::fixtures`]'s optimised programs and
//! what the pass writes, no more.

use std::collections::HashMap;

/// Where the views and the sink are in the program's memory.
const SRC: u64 = 0x7_0000_1000;
const DST: u64 = 0x9_0000_2000;
const SINK: u64 = 0xb_0000_3000;

pub struct Memory {
    /// The two views, each as long as its room.
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub sink: u32,
}

/// What a run did, for tests of how the loads are made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Did {
    /// `OpULessThan`, `OpUGreaterThan` and `OpINotEqual`.
    pub compares: u32,
    /// Loads through an address.
    pub loads: u32,
}

impl Memory {
    fn at(&mut self, addr: u64) -> &mut u32 {
        assert_eq!(addr % 4, 0, "{addr:#x} is not a word's address");
        let word = |base: u64| usize::try_from(addr.checked_sub(base)? / 4).ok();
        if addr == SINK {
            return &mut self.sink;
        }
        if let Some(i) = word(DST).filter(|&i| i < self.dst.len()) {
            return &mut self.dst[i];
        }
        match word(SRC).filter(|&i| i < self.src.len()) {
            Some(i) => &mut self.src[i],
            None => panic!("{addr:#x} is in no room"),
        }
    }
}

/// Runs `words` for thread `thread` with the user data `ud`.
pub fn run(words: &[u32], mem: &mut Memory, ud: [u32; 4], thread: u32) -> Did {
    let mut push = Vec::new();
    for a in [SRC, DST] {
        push.extend([a as u32, (a >> 32) as u32]);
    }
    push.extend(ud);
    push.extend([mem.src.len() as u32, mem.dst.len() as u32]);
    push.extend([SINK as u32, (SINK >> 32) as u32]);

    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        insts.push(&words[at..at + len]);
        at += len;
    }
    let mut wide = HashMap::new();
    let mut labels = HashMap::new();
    // By id: a value, or an address, or the word of a variable a pointer names.
    let mut v = vec![0u64; words[3] as usize];
    let (mut push_var, mut entry) = (0, 0);
    for (n, i) in insts.iter().enumerate() {
        match i[0] as u16 {
            21 => {
                wide.insert(i[1], i[2] == 64);
            }
            43 => v[i[2] as usize] = u64::from(i[3]) | i.get(4).map_or(0, |&h| u64::from(h) << 32),
            59 if i[3] == 9 => push_var = i[2],
            54 => entry = n + 2,
            248 => {
                labels.insert(i[1], n);
            }
            _ => {}
        }
    }
    let mut did = Did::default();
    let (mut n, mut block, mut from) = (entry, insts[entry - 1][1], 0);
    // What a pointer into a variable names: push word or thread id.
    let mut named: HashMap<u32, u32> = HashMap::new();
    for _ in 0..100_000 {
        let i = insts[n];
        n += 1;
        let val = |k: usize| v[i[k] as usize];
        let mut to = None;
        let made = match i[0] as u16 {
            61 => match named.get(&i[3]) {
                Some(&w) => u64::from(w),
                None => {
                    did.loads += 1;
                    u64::from(*mem.at(val(3)))
                }
            },
            62 => {
                *mem.at(v[i[1] as usize]) = v[i[2] as usize] as u32;
                continue;
            }
            65 if i[3] == push_var => {
                named.insert(i[2], push[val(5) as usize]);
                0
            }
            // (through an address: the block's only member; else the thread's id)
            65 if val(3) != 0 => val(3),
            65 => {
                assert_eq!(val(4), 0, "the first component");
                named.insert(i[2], thread);
                0
            }
            113 | 120 => val(3),
            128 => val(3).wrapping_add(val(4)),
            132 => val(3).wrapping_mul(val(4)),
            169 => val(if val(3) != 0 { 4 } else { 5 }),
            171 => {
                did.compares += 1;
                u64::from(val(3) != val(4))
            }
            172 => {
                did.compares += 1;
                u64::from(val(3) > val(4))
            }
            176 => {
                did.compares += 1;
                u64::from(val(3) < val(4))
            }
            194 => val(3) >> val(4),
            196 => val(3) << val(4),
            197 => val(3) | val(4),
            198 => val(3) ^ val(4),
            199 => val(3) & val(4),
            245 => {
                // Phis of one block take their values at once.
                let mut new = Vec::new();
                n -= 1;
                while insts[n][0] as u16 == 245 {
                    let p = insts[n];
                    let of = p[3..].chunks_exact(2).find(|c| c[1] == from);
                    new.push((p[2], v[of.expect("an edge from there")[0] as usize]));
                    n += 1;
                }
                for (id, x) in new {
                    v[id as usize] = x;
                }
                continue;
            }
            246 | 247 => continue,
            249 => {
                to = Some(i[1]);
                0
            }
            250 => {
                to = Some(i[if v[i[1] as usize] != 0 { 2 } else { 3 }]);
                0
            }
            253 => return did,
            op => panic!("instruction {op} is not known here"),
        };
        if let Some(to) = to {
            (from, block) = (block, to);
            n = labels[&block] + 1;
            continue;
        }
        let narrow = wide.get(&i[1]) == Some(&false);
        v[i[2] as usize] = if narrow { u64::from(made as u32) } else { made };
    }
    panic!("the program does not end");
}
