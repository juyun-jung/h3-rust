//! Qwen2 byte-level BPE tokenizer (HF `tokenizers` 0.2x semantics for the FL2VA `tokenizer/tokenizer.json`):
//! added-token split (special tokens matched on the raw text, leftmost-longest) -> NFC normalizer ->
//! Split pre-tokenizer (the Qwen2 regex, `Isolated`, hand-written matcher with the regex's leftmost-first
//! alternation and backtracking semantics) -> ByteLevel (GPT-2 byte->unicode map, no prefix space) ->
//! BPE (merge ranks, lowest rank first, leftmost on ties; no dropout, no unk, no byte fallback).
//! `encode(text)` == `tokenizer(text, add_special_tokens=False)["input_ids"]` (no post-processor ids).
use crate::unicode_tables as ut;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (left id, right id) -> (rank, merged id)
    added: Vec<(String, u32)>,               // added tokens, longest first
    byte_id: [Option<u32>; 256],
    cache: std::cell::RefCell<HashMap<Vec<u8>, Vec<u32>>>,
}

fn in_ranges(c: u32, r: &[(u32, u32)]) -> bool {
    r.binary_search_by(|&(lo, hi)| if hi < c { std::cmp::Ordering::Less } else if lo > c { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }).is_ok()
}
pub fn is_letter(c: char) -> bool { in_ranges(c as u32, ut::LETTER) }
pub fn is_number(c: char) -> bool { in_ranges(c as u32, ut::NUMBER) }
/// Oniguruma `\s` (Unicode White_Space).
pub fn is_space(c: char) -> bool {
    matches!(c as u32, 0x09..=0x0D | 0x20 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
}
fn is_crlf(c: char) -> bool { c == '\r' || c == '\n' }

/// GPT-2 `bytes_to_unicode`.
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; } }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) { out[*b as usize] = char::from_u32(*c).unwrap(); }
    out
}

// ---------------------------------------------------------------------------------------------
// NFC (UAX #15) from the generated tables
fn ccc(c: u32) -> u8 {
    match ut::CCC.binary_search_by(|&(lo, hi, _)| if hi < c { std::cmp::Ordering::Less } else if lo > c { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }) {
        Ok(i) => ut::CCC[i].2, Err(_) => 0,
    }
}
const S_BASE: u32 = 0xAC00; const L_BASE: u32 = 0x1100; const V_BASE: u32 = 0x1161; const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19; const V_COUNT: u32 = 21; const T_COUNT: u32 = 28; const N_COUNT: u32 = V_COUNT * T_COUNT; const S_COUNT: u32 = L_COUNT * N_COUNT;

fn decompose(c: u32, out: &mut Vec<u32>) {
    if (S_BASE..S_BASE + S_COUNT).contains(&c) {
        let s = c - S_BASE;
        out.push(L_BASE + s / N_COUNT); out.push(V_BASE + (s % N_COUNT) / T_COUNT);
        let t = s % T_COUNT; if t != 0 { out.push(T_BASE + t); }
        return;
    }
    match ut::DECOMP_INDEX.binary_search_by_key(&c, |x| x.0) {
        Ok(i) => { let (_, off, len) = ut::DECOMP_INDEX[i]; out.extend_from_slice(&ut::DECOMP_DATA[off as usize..off as usize + len as usize]); }
        Err(_) => out.push(c),
    }
}
fn compose_pair(a: u32, b: u32) -> Option<u32> {
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return Some(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a) && (a - S_BASE) % T_COUNT == 0 && (T_BASE + 1..T_BASE + T_COUNT).contains(&b) {
        return Some(a + (b - T_BASE));
    }
    ut::COMPOSE.binary_search_by(|x| (x.0, x.1).cmp(&(a, b))).ok().map(|i| ut::COMPOSE[i].2)
}
pub fn nfc(s: &str) -> String {
    if s.is_ascii() { return s.to_string(); }
    let mut d: Vec<u32> = Vec::with_capacity(s.len());
    for ch in s.chars() { decompose(ch as u32, &mut d); }
    // canonical ordering: stable sort of every run of non-starters by ccc
    let mut i = 0;
    while i < d.len() {
        if ccc(d[i]) == 0 { i += 1; continue; }
        let st = i;
        while i < d.len() && ccc(d[i]) != 0 { i += 1; }
        d[st..i].sort_by_key(|&c| ccc(c));
    }
    // canonical composition
    let mut out: Vec<u32> = Vec::with_capacity(d.len());
    let mut starter: Option<usize> = None;
    let mut last_cc: i32 = -1;
    for &c in &d {
        let cc = ccc(c) as i32;
        if let Some(si) = starter {
            let blocked = last_cc != -1 && (last_cc >= cc || last_cc == 0);
            if !blocked || (last_cc == -1) {
                if let Some(p) = compose_pair(out[si], c) { out[si] = p; continue; }
            }
        }
        if cc == 0 { starter = Some(out.len()); last_cc = -1; } else { last_cc = cc; }
        out.push(c);
        if cc == 0 { last_cc = -1; }
    }
    out.into_iter().filter_map(char::from_u32).collect()
}

// ---------------------------------------------------------------------------------------------
/// Qwen2 Split regex `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// at position `i` of `c`; returns the match end (every position matches one alternative).
fn match_at(c: &[char], i: usize) -> usize {
    let n = c.len();
    let lower = |k: usize| -> Option<char> { c.get(k).map(|x| x.to_ascii_lowercase()) };
    // 1. contractions
    if c[i] == '\'' {
        for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let ok = suf.chars().enumerate().all(|(j, sc)| lower(i + 1 + j) == Some(sc));
            if ok { return i + 1 + suf.len(); }
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    let mut k = i;
    if !is_crlf(c[k]) && !is_letter(c[k]) && !is_number(c[k]) && k + 1 < n && is_letter(c[k + 1]) { k += 1; }
    if is_letter(c[k]) {
        while k < n && is_letter(c[k]) { k += 1; }
        return k;
    }
    // 3. \p{N}
    if is_number(c[i]) { return i + 1; }
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    let other = |x: char| !is_space(x) && !is_letter(x) && !is_number(x);
    let mut k = i;
    if c[k] == ' ' && k + 1 < n && other(c[k + 1]) { k += 1; }
    if other(c[k]) {
        while k < n && other(c[k]) { k += 1; }
        while k < n && is_crlf(c[k]) { k += 1; }
        return k;
    }
    // whitespace run
    let mut e = i;
    while e < n && is_space(c[e]) { e += 1; }
    if e > i {
        // 5. \s*[\r\n]+  -> ends after the last CR/LF of the run
        if let Some(p) = (i..e).rev().find(|&p| is_crlf(c[p])) { return p + 1; }
        // 6. \s+(?!\S)
        if e == n { return e; }
        if e - i >= 2 { return e - 1; }
        // 7. \s+
        return e;
    }
    i + 1 // unreachable for valid input (kept total)
}
pub fn pre_tokenize(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < c.len() { let e = match_at(&c, i).max(i + 1); out.push(c[i..e].iter().collect()); i = e; }
    out
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?)?;
        let m = &v["model"];
        if m["type"].as_str() != Some("BPE") { bail!("{}: model.type {:?} is not BPE", path.display(), m["type"]); }
        if v["normalizer"]["type"].as_str().map(|t| t != "NFC").unwrap_or(false) { bail!("unsupported normalizer {:?}", v["normalizer"]); }
        let vocab: HashMap<String, u32> = m["vocab"].as_object().ok_or_else(|| anyhow!("no vocab"))?
            .iter().map(|(k, x)| (k.clone(), x.as_u64().unwrap_or(0) as u32)).collect();
        let mut merges = HashMap::new();
        for (rank, mm) in m["merges"].as_array().ok_or_else(|| anyhow!("no merges"))?.iter().enumerate() {
            let (a, b) = match mm {
                serde_json::Value::String(s) => { let (a, b) = s.split_once(' ').ok_or_else(|| anyhow!("bad merge {s}"))?; (a.to_string(), b.to_string()) }
                serde_json::Value::Array(p) if p.len() == 2 => (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string()),
                x => bail!("bad merge {x}"),
            };
            let (Some(&ia), Some(&ib), Some(&im)) = (vocab.get(&a), vocab.get(&b), vocab.get(&format!("{a}{b}"))) else { continue };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }
        let mut added: Vec<(String, u32)> = v["added_tokens"].as_array().map(|a| a.iter().filter_map(|t| {
            let s = t["content"].as_str()?;
            if s.is_empty() { return None; }
            Some((s.to_string(), t["id"].as_u64()? as u32))
        }).collect()).unwrap_or_default();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_char = bytes_to_unicode();
        let mut byte_id = [None; 256];
        let mut buf = [0u8; 4];
        for (i, &ch) in byte_char.iter().enumerate() {
            let s = ch.encode_utf8(&mut buf);
            byte_id[i] = vocab.get(s).copied();
        }
        Ok(Self { vocab, merges, added, byte_id, cache: Default::default() })
    }

    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        self.added.iter().find(|x| x.0 == t).map(|x| x.1).or_else(|| self.vocab.get(t).copied())
    }

    fn bpe(&self, word: &[u8]) -> Result<Vec<u32>> {
        if let Some(v) = self.cache.borrow().get(word) { return Ok(v.clone()); }
        let mut syms: Vec<u32> = Vec::with_capacity(word.len());
        for &b in word {
            syms.push(self.byte_id[b as usize].ok_or_else(|| anyhow!("byte {b:#04x} not in vocab"))?);
        }
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(r, id)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map(|b| r < b.0).unwrap_or(true) { best = Some((r, i, id)); }
                }
            }
            let Some((_, i, id)) = best else { break };
            syms[i] = id; syms.remove(i + 1);
        }
        self.cache.borrow_mut().insert(word.to_vec(), syms.clone());
        Ok(syms)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() { return Ok(()); }
        let norm = nfc(text);
        for piece in pre_tokenize(&norm) {
            out.extend(self.bpe(piece.as_bytes())?);
        }
        Ok(())
    }

    /// `tokenizer(text, add_special_tokens=False)["input_ids"]`
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = vec![];
        let mut rest = text;
        loop {
            // leftmost occurrence of any added token, longest at that position
            let mut hit: Option<(usize, usize, u32)> = None;
            for (t, id) in &self.added {
                if let Some(p) = rest.find(t.as_str()) {
                    if hit.map(|h| p < h.0 || (p == h.0 && t.len() > h.1)).unwrap_or(true) { hit = Some((p, t.len(), *id)); }
                }
            }
            match hit {
                None => { self.encode_plain(rest, &mut out)?; break; }
                Some((p, l, id)) => { self.encode_plain(&rest[..p], &mut out)?; out.push(id); rest = &rest[p + l..]; }
            }
        }
        Ok(out)
    }
}
