//! Which of the title's passes run on its asynchronous compute queue.
//!
//! The title has one word with a bit for each pass that may go there
//! ([`MASK_AT`]), and a function that takes it over into the word in use when
//! asynchronous compute is on ([`APPLY`]). An initialiser sets both words to
//! [`STOCK`] before any other code runs. This hook changes the constant that
//! the initialiser stores. It is only in when the switch names a mask, and
//! then the title sends exactly those passes.
//!
//! That the mask is worth trying was reported of recompdev/tequila. No code
//! of it is here: the places were read from the title.

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "async-compute-mask",
    switch: "VICTORY_TITLE_ASYNC_COMPUTE_MASK",
    // Never on by itself.
    class: Class::Tier,
    what: "the passes that the title sends to its asynchronous compute queue",
    plan,
    live: None,
    report: None,
};

/// The word with the asked passes; the word in use is behind it.
const MASK_AT: usize = 0x76B_8FE0;
/// The title's own mask.
const STOCK: u32 = 0xDE4F;
/// The initialiser: `mov eax, STOCK ; mov [in use], eax ; mov [asked], eax ;
/// ret`.
const INIT: usize = 0x1CA_31F0;
const INIT_MOV: [u8; 5] = [0xB8, 0x4F, 0xDE, 0x00, 0x00];
const INIT_REST: [u8; 13] = [
    0x89, 0x05, 0xE5, 0x5D, 0xA1, 0x05, 0x89, 0x05, 0xE3, 0x5D, 0xA1, 0x05, 0xC3,
];
/// `in use = asynchronous compute is on ? asked : 0`.
const APPLY: usize = 0x262_9530;
const APPLY_CODE: [u8; 24] = [
    0x31, 0xC0, 0x80, 0x3D, 0x20, 0xA4, 0x31, 0x08, 0x00, 0x74, 0x06, 0x8B, 0x05, 0x9F, 0xFA, 0x08,
    0x05, 0x89, 0x05, 0x9D, 0xFA, 0x08, 0x05, 0xC3,
];

/// A mask of 16 bits: `0xD64F`.
fn mask(value: &str) -> Result<u32, Refused> {
    let v = value.trim();
    v.strip_prefix("0x")
        .or_else(|| v.strip_prefix("0X"))
        .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        .filter(|m| *m <= 0xFFFF)
        .ok_or_else(|| Refused::Value(format!("{v}: expected 0x0 to 0xFFFF")))
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let mask = mask(value)?;
    d.relies_on("async compute mask's use", APPLY, &APPLY_CODE)?;
    d.relies_on("async compute mask's stores", INIT + 5, &INIT_REST)?;
    let mut new = vec![0xB8];
    new.extend(mask.to_le_bytes());
    d.code("async compute mask", INIT, &INIT_MOV, &new)?;
    Ok(format!(
        "{mask:#06x} at +{MASK_AT:#x}, the title's is {STOCK:#06x}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_mask_of_sixteen_bits_is_one() {
        assert_eq!(mask("0xDE4F"), Ok(STOCK));
        assert_eq!(mask(" 0Xd64f "), Ok(0xD64F));
        for bad in ["1", "DE4F", "on", "0x", "0x1DE4F", "-0x1", ""] {
            assert!(matches!(mask(bad), Err(Refused::Value(_))), "{bad:?}");
        }
    }

    #[test]
    fn the_places_name_the_same_two_words() {
        let word = |code: &[u8], at: usize, end: usize| {
            let d = i32::from_le_bytes(code[at..at + 4].try_into().unwrap());
            end.wrapping_add_signed(d as isize)
        };
        assert_eq!(INIT_MOV[1..], STOCK.to_le_bytes());
        // The initialiser stores the word in use, then the one asked for.
        assert_eq!(word(&INIT_REST, 2, INIT + 5 + 6), MASK_AT);
        assert_eq!(word(&INIT_REST, 8, INIT + 5 + 12), MASK_AT + 4);
        assert_eq!(word(&APPLY_CODE, 13, APPLY + 17), MASK_AT);
        assert_eq!(word(&APPLY_CODE, 19, APPLY + 23), MASK_AT + 4);
    }
}
