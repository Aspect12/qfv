//! A tiny assembler for the code put beside the title's image: bytes written
//! as hex, `rel32` operands resolved against image offsets or labels.
//! Follows `Asm` of VI-Ultrawide's `patches.rs` (MIT, see `super::ui`).

/// Bytes from hex. Only our own literals come here, so a bad one panics.
pub(super) fn hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "odd hex {s}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

/// `rel32` from the end of an instruction at `next` to `to` (image offsets;
/// our own memory's may be negative or past the image).
pub(super) fn rel(to: i64, next: i64) -> [u8; 4] {
    i32::try_from(to - next)
        .expect("our memory is within reach of the image")
        .to_le_bytes()
}

/// `jmp to` at `at`, `nop`s up to `len`.
pub(super) fn jmp(at: usize, to: i64, len: usize) -> Vec<u8> {
    let mut c = vec![0xe9];
    c.extend(rel(to, at as i64 + 5));
    c.resize(len, 0x90);
    c
}

/// Two floats as the eight bytes they are in memory.
pub(super) fn pair((x, y): (u32, u32)) -> [u8; 8] {
    let mut b = [0; 8];
    b[..4].copy_from_slice(&(x as f32).to_le_bytes());
    b[4..].copy_from_slice(&(y as f32).to_le_bytes());
    b
}

pub(super) struct Asm {
    /// The image offset of the first byte.
    pub at: i64,
    pub c: Vec<u8>,
    labels: Vec<(&'static str, usize)>,
    fix: Vec<(usize, &'static str)>,
}

impl Asm {
    pub fn new(at: i64) -> Asm {
        Asm {
            at,
            c: Vec::new(),
            labels: Vec::new(),
            fix: Vec::new(),
        }
    }

    /// The image offset of the next byte.
    pub fn here(&self) -> i64 {
        self.at + self.c.len() as i64
    }

    /// Bytes, as hex.
    pub fn b(&mut self, h: &str) -> &mut Self {
        self.c.extend(hex(h));
        self
    }

    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.c.extend(b);
        self
    }

    pub fn d(&mut self, v: u32) -> &mut Self {
        self.raw(&v.to_le_bytes())
    }

    pub fn f(&mut self, v: f64) -> &mut Self {
        self.raw(&(v as f32).to_le_bytes())
    }

    /// The `rel32` that ends an instruction, to an image offset.
    pub fn to(&mut self, at: usize) -> &mut Self {
        let r = rel(at as i64, self.here() + 4);
        self.raw(&r)
    }

    /// An instruction (`op`) that ends in a `rel32` to a label.
    pub fn j(&mut self, op: &str, label: &'static str) -> &mut Self {
        self.b(op);
        self.fix.push((self.c.len(), label));
        self.raw(&[0; 4])
    }

    pub fn l(&mut self, label: &'static str) -> &mut Self {
        assert!(
            self.labels.iter().all(|(l, _)| *l != label),
            "label {label} twice"
        );
        self.labels.push((label, self.c.len()));
        self
    }

    /// `cmp byte [at], 0`.
    pub fn cmp0(&mut self, at: usize) -> &mut Self {
        self.b("803d");
        let r = rel(at as i64, self.here() + 5);
        self.raw(&r).raw(&[0])
    }

    pub fn align16(&mut self) -> &mut Self {
        self.c.resize(self.c.len().next_multiple_of(16), 0xcc);
        self
    }

    pub fn rva(&self, label: &str) -> i64 {
        let l = self.labels.iter().find(|x| x.0 == label);
        self.at + l.unwrap_or_else(|| panic!("label {label}")).1 as i64
    }

    /// Fills in every label's operand.
    pub fn resolve(&mut self) {
        for (p, l) in std::mem::take(&mut self.fix) {
            let r = rel(self.rva(l), self.at + p as i64 + 4);
            self.c[p..p + 4].copy_from_slice(&r);
        }
    }
}
