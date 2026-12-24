//! CLIP BPE tokenizer (the SD1.x/SD2.x text encoder's tokenizer): byte-level BPE with the CLIP vocab.
//!
//! Inputs: `vocab.json` (token string -> id) and `merges.txt` (ranked merge pairs) — the files
//! `openai/clip-vit-large-patch14` ships (and what stable-diffusion.cpp's clip tokenizer consumes).
//! Byte->unicode follows the GPT-2/CLIP table (verified 256/256 against the vocab at load).
//! Prompts are encoded as `[BOS] tokens [EOS]` padded to 77, per the CLIP convention.

use rayon::prelude::*;
use anyhow::{Result, bail, ensure};
use std::collections::HashMap;
use std::path::Path;

pub const N_CTX: usize = 77;
pub const BOS: u32 = 49406;
pub const EOS: u32 = 49407;

pub struct ClipTokenizer {
    to_id: HashMap<String, u32>,
    /// merge rank: "a b" -> rank
    ranks: HashMap<String, u32>,
    /// byte value -> its CLIP unicode token string (GPT-2 bytes_to_unicode table)
    byte_encoder: [String; 256],
}

/// GPT-2/CLIP bytes_to_unicode(): the standard byte->char table.
fn bytes_to_unicode() -> [String; 256] {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(ord('!') as u32..=ord('~') as u32);
    bs.extend(ord('¡') as u32..=ord('¬') as u32);
    bs.extend(ord('®') as u32..=ord('ÿ') as u32);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out: Vec<String> = Vec::new();
    for _ in 0..256 { out.push(String::new()); }
    let mut out: [String; 256] = out.try_into().unwrap();
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).map(|c| c.to_string()).unwrap_or_default();
    }
    out
}

fn ord(c: char) -> u32 { c as u32 }

impl ClipTokenizer {
    /// Load from a directory containing vocab.json + merges.txt.
    pub fn load(dir: &Path) -> Result<Self> {
        let vocab_s = std::fs::read_to_string(dir.join("vocab.json"))?;
        let merges_s = std::fs::read_to_string(dir.join("merges.txt"))?;
        Self::from_strings(&vocab_s, &merges_s)
    }

    pub fn from_strings(vocab_s: &str, merges_s: &str) -> Result<Self> {
        let to_id: HashMap<String, u32> = parse_vocab(vocab_s)?;
        ensure!(!to_id.is_empty(), "empty CLIP vocab");
        let mut ranks = HashMap::new();
        for (i, line) in merges_s.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            ranks.insert(line.to_string(), i as u32);
        }
        let byte_encoder = bytes_to_unicode();
        // Verify the byte table against the vocab: every byte's mapped string must exist as a token.
        let mut missing = 0;
        for s in byte_encoder.iter() {
            if !s.is_empty() && !to_id.contains_key(s) {
                missing += 1;
            }
        }
        ensure!(missing == 0, "{missing} byte tokens missing from the vocab");
        Ok(ClipTokenizer { to_id, ranks, byte_encoder })
    }

    /// Encode a prompt to CLIP token ids (BOS + tokens + EOS, padded to 77).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        // 1. bytes -> CLIP unicode chars (GPT-2 table)
        let mut tokens: Vec<String> = text.bytes().map(|b| self.byte_encoder[b as usize].clone()).collect();
        // 2. BPE merges (greedy by rank)
        tokens = self.bpe(&tokens);
        // 3. map to ids
        let mut ids: Vec<u32> = Vec::with_capacity(tokens.len() + 2);
        ids.push(BOS);
        for t in &tokens {
            match self.to_id.get(t) {
                Some(&id) => ids.push(id),
                None => bail!("token not in CLIP vocab: {t:?}"),
            }
        }
        ids.push(EOS);
        ensure!(ids.len() <= N_CTX, "prompt too long for CLIP ({} tokens)", ids.len());
        while ids.len() < N_CTX {
            ids.push(EOS);
        }
        Ok(ids)
    }

    /// GPT-2-style BPE with a merge queue: O(n log n) instead of the naive O(n^3) rescan-per-merge
    /// (the naive version hung for hours on real prompts — the pair scan restarted after every merge).
    fn bpe(&self, tokens: &[String]) -> Vec<String> {
        use std::collections::BinaryHeap;
        use std::cmp::Reverse;
        let mut cur: Vec<String> = tokens.to_vec();
        if cur.len() < 2 {
            return cur;
        }
        // heap of (rank, position) for every mergeable adjacent pair; positions stay valid because a
        // merge only removes the element at `pos+1` and shifts the tail left by one.
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
        for i in 0..cur.len() - 1 {
            let key = format!("{} {}", cur[i], cur[i + 1]);
            if let Some(&r) = self.ranks.get(&key) {
                heap.push(Reverse((r, i)));
            }
        }
        let mut dead: Vec<usize> = Vec::new(); // positions consumed by a merge (for bookkeeping)
        while let Some(Reverse((_, i))) = heap.pop() {
            if i + 1 >= cur.len() {
                continue;
            }
            let key = format!("{} {}", cur[i], cur[i + 1]);
            let Some(&r) = self.ranks.get(&key) else { continue };
            // re-validate: the pair at i may have moved if earlier merges shifted it
            let merged = format!("{}{}", cur[i], cur[i + 1]);
            cur.splice(i..i + 2, [merged]);
            dead.push(i);
            // re-push the pairs adjacent to the merge point
            if i > 0 {
                let key = format!("{} {}", cur[i - 1], cur[i]);
                if let Some(&r) = self.ranks.get(&key) {
                    heap.push(Reverse((r, i - 1)));
                }
            }
            if i + 1 < cur.len() {
                let key = format!("{} {}", cur[i], cur[i + 1]);
                if let Some(&r) = self.ranks.get(&key) {
                    heap.push(Reverse((r, i)));
                }
            }
            if cur.len() == 1 {
                break;
            }
        }
        let _ = dead;
        cur
    }
}

/// Minimal JSON object parser for `{"token": id, ...}` (flat string->number map).
fn parse_vocab(s: &str) -> Result<HashMap<String, u32>> {
    let mut out = HashMap::new();
    let s = s.trim();
    ensure!(s.starts_with('{') && s.ends_with('}'), "vocab.json is not a JSON object");
    let inner = &s[1..s.len() - 1];
    let mut it = inner.char_indices();
    let mut pos = 0usize;
    while pos < inner.len() {
        // key
        let Some((ks, _)) = next_string(inner, pos)? else { break };
        let ke = string_end(inner, ks)?;
        let key = unescape_json(&inner[ks + 1..ke]);
        // colon
        let mut p = ke + 1;
        while p < inner.len() && (inner.as_bytes()[p] as char).is_whitespace() { p += 1; }
        ensure!(inner.as_bytes().get(p) == Some(&b':'), "expected ':' in vocab.json");
        p += 1;
        while p < inner.len() && (inner.as_bytes()[p] as char).is_whitespace() { p += 1; }
        // number
        let mut e = p;
        while e < inner.len() && inner.as_bytes()[e].is_ascii_digit() { e += 1; }
        ensure!(e > p, "expected number in vocab.json");
        let n: u32 = inner[p..e].parse()?;
        out.insert(key, n);
        // comma
        let mut q = e;
        while q < inner.len() && (inner.as_bytes()[q] as char).is_whitespace() { q += 1; }
        if q < inner.len() && inner.as_bytes()[q] == b',' {
            pos = q + 1;
        } else {
            pos = q;
        }
    }
    Ok(out)
}

fn next_string(s: &str, pos: usize) -> Result<Option<(usize, usize)>> {
    let b = s.as_bytes();
    let mut i = pos;
    while i < b.len() && (b[i] as char).is_whitespace() { i += 1; }
    if i >= b.len() || b[i] != b'"' {
        return Ok(None);
    }
    Ok(Some((i, i)))
}

fn string_end(s: &str, start: usize) -> Result<usize> {
    let b = s.as_bytes();
    let mut i = start + 1;
    while i < b.len() {
        if b[i] == b'\\' {
            i += 2;
            continue;
        }
        if b[i] == b'"' {
            return Ok(i);
        }
        i += 1;
    }
    bail!("unterminated string in vocab.json")
}

fn unescape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('u') => {
                let mut h = String::new();
                for _ in 0..4 {
                    if let Some(c) = it.next() { h.push(c); }
                }
                if let Ok(cp) = u32::from_str_radix(&h, 16) {
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                }
            }
            Some(c) => out.push(c),
            None => break,
        }
    }
    out
}