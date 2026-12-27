//! Minimal zlib / raw DEFLATE decoder (RFC 1950/1951) for PNG IDAT, zTXt and iTXt. No external crates.
use anyhow::{bail, Result};

struct Bits<'a> { d: &'a [u8], pos: usize, bit: u64, nbit: u32 }
impl<'a> Bits<'a> {
    fn need(&mut self, n: u32) -> Result<()> {
        while self.nbit < n {
            if self.pos >= self.d.len() { bail!("inflate: unexpected end of data"); }
            self.bit |= (self.d[self.pos] as u64) << self.nbit; self.pos += 1; self.nbit += 8;
        }
        Ok(())
    }
    fn get(&mut self, n: u32) -> Result<u32> {
        if n == 0 { return Ok(0); }
        self.need(n)?;
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n; self.nbit -= n;
        Ok(v)
    }
    fn align(&mut self) { let r = self.nbit % 8; self.bit >>= r; self.nbit -= r; }
    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<()> {
        self.align();
        let buffered = (self.nbit / 8) as usize;
        let from_buf = len.min(buffered);
        for _ in 0..from_buf {
            out.push((self.bit & 0xFF) as u8);
            self.bit >>= 8;
            self.nbit -= 8;
        }
        let rem = len - from_buf;
        if rem > 0 {
            let end = self.pos.checked_add(rem).ok_or_else(|| anyhow::anyhow!("inflate: length overflow"))?;
            if end > self.d.len() { bail!("inflate: unexpected end of data"); }
            out.extend_from_slice(&self.d[self.pos..end]);
            self.pos = end;
        }
        Ok(())
    }
}

struct Huff { counts: [u16; 16], symbols: Vec<u16> }
impl Huff {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 { bail!("inflate: invalid huffman code length {l}"); }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 { bail!("inflate: over-subscribed huffman tree"); }
        }
        let mut offs = [0u16; 16];
        for i in 1..16 { offs[i] = offs[i - 1] + counts[i - 1]; }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() { if l != 0 { symbols[offs[l as usize] as usize] = s as u16; offs[l as usize] += 1; } }
        Ok(Self { counts, symbols })
    }
    fn decode(&self, b: &mut Bits) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first { return Ok(self.symbols[(index + (code - first)) as usize]); }
            index += count; first += count; first <<= 1; code <<= 1;
        }
        bail!("inflate: bad huffman code")
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Raw DEFLATE stream -> bytes.
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>> {
    let mut b = Bits { d: data, pos: 0, bit: 0, nbit: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(data.len() * 4);
    loop {
        let last = b.get(1)?;
        match b.get(2)? {
            0 => {
                b.align();
                let len = b.get(16)? as usize; let nlen = b.get(16)? as usize;
                if len != (!nlen & 0xFFFF) { bail!("inflate: stored block length mismatch"); }
                b.read_aligned_bytes(len, &mut out)?;
            }
            t @ (1 | 2) => {
                let (lit, dist) = if t == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() { *x = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 }; }
                    (Huff::new(&l)?, Huff::new(&[5u8; 30])?)
                } else {
                    let hlit = b.get(5)? as usize + 257; let hdist = b.get(5)? as usize + 1; let hclen = b.get(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 { bail!("inflate: invalid dynamic header (hlit={hlit}, hdist={hdist})"); }
                    const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORD.iter().take(hclen) { cl[o] = b.get(3)? as u8; }
                    let ch = Huff::new(&cl)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = ch.decode(&mut b)?;
                        match s {
                            0..=15 => { lens[i] = s as u8; i += 1; }
                            16 => {
                                if i == 0 { bail!("inflate: repeat with no previous length"); }
                                let p = lens[i - 1];
                                let rep = 3 + b.get(2)? as usize;
                                if i + rep > lens.len() { bail!("inflate: code length repeat overflows table"); }
                                lens[i..i + rep].fill(p);
                                i += rep;
                            }
                            17 => {
                                let rep = 3 + b.get(3)? as usize;
                                if i + rep > lens.len() { bail!("inflate: zero repeat overflows table"); }
                                i += rep;
                            }
                            _ => {
                                let rep = 11 + b.get(7)? as usize;
                                if i + rep > lens.len() { bail!("inflate: zero repeat overflows table"); }
                                i += rep;
                            }
                        }
                    }
                    (Huff::new(&lens[..hlit])?, Huff::new(&lens[hlit..])?)
                };
                loop {
                    let s = lit.decode(&mut b)? as usize;
                    if s < 256 { out.push(s as u8); continue; }
                    if s == 256 { break; }
                    let s = s - 257;
                    if s >= 29 { bail!("inflate: bad length symbol"); }
                    let len = LBASE[s] as usize + b.get(LEXT[s] as u32)? as usize;
                    let ds = dist.decode(&mut b)? as usize;
                    if ds >= 30 { bail!("inflate: bad distance symbol"); }
                    let d = DBASE[ds] as usize + b.get(DEXT[ds] as u32)? as usize;
                    if d > out.len() { bail!("inflate: distance too far back"); }
                    let st = out.len() - d;
                    out.reserve(len);
                    if d >= len {
                        out.extend_from_within(st..st + len);
                    } else {
                        for k in 0..len { let v = out[st + k]; out.push(v); }
                    }
                }
            }
            _ => bail!("inflate: invalid block type"),
        }
        if last == 1 { break; }
    }
    Ok(out)
}

/// zlib stream (2-byte header, DEFLATE, adler32 not checked) -> bytes.
pub fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 2 || (data[0] & 0x0F) != 8 || (data[0] >> 4) > 7 || ((data[0] as u16) << 8 | data[1] as u16) % 31 != 0 {
        bail!("inflate: not a zlib stream");
    }
    if data[1] & 0x20 != 0 { bail!("inflate: preset dictionary not supported"); }
    inflate_raw(&data[2..])
}
