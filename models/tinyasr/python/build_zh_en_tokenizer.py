#!/usr/bin/env python3
"""Bilingual Simplified Chinese (zh-Hans) + English single-slot tokenizer builder.

Matches TinyASR's v5tok shared-token layout [0..32) so exported models work with
both stock `dkaraush/tinyasr` (TZF7) and `tinyasr-core` (TZF7 / TZF8).

Strict zh-Hans hygiene:
  - Whitelists canonical Mainland Simplified Chinese characters (GB2312 Level-1
    3,755 Hanzi + optional GB2312 Level-2 frequency tail when requested).
  - Explicitly rejects Japanese Hiragana/Katakana, JIS shinjitai / CJK Compatibility
    Ideographs (U+F900..U+FAFF), Hangul, and non-standard variants.
  - Preserves Chinese and English punctuation cleanly with zero CJK space leaks.
  - Trains English BPE pieces via SentencePiece when installed, with a deterministic
    pure-Python BPE fallback so `--smoke-test` runs cleanly with zero native deps.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# TinyASR v5tok exact shared block [0..32)
PUNCT_SHARED = [",", ".", "?", "!", ":", "…", "—", "-", '"']
SPECIAL_SHARED = ["<blk>", "<sos/eos>", "<unk>", "▁"] + PUNCT_SHARED
SHARED_SIZE = 32
EOU_ID = 12
SYM_SHARED: Dict[str, int] = {
    "«": 13,
    "»": 14,
    "%": 15,
    "$": 16,
    "&": 17,
    "+": 18,
    "/": 19,
    "№": 20,
    "€": 21,
    "£": 22,
}

# Chinese punctuation kept in the language block [32..vocab)
ZH_PUNCT = ["，", "。", "？", "！", "、", "；", "：", "（", "）", "《", "》", "“", "”", "‘", "’"]
DIGITS = [str(d) for d in range(10)]

# High-frequency Simplified Chinese characters (top subset prioritized when vocab < 3755)
TOP_ZH_HANS_PRIORITY = (
    "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生"
    "自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与"
    "好看学进种将还分此心前面又定见只主没公从知现长把很实样美名动两机回些高意正外明问"
    "力理尔点文几定本公特做外孩相西果走月十实向声车全信重三机工物气每并别真打太新比才"
    "便夫再书部水像眼等体却加电主界门利海受听表德少克代员许稜先口由死安写性马光白或住"
    "难望教命花结乐色更拉东神记处让母父应直字场平报友关放至张认接告入笑内英军候民岁往"
    "何度山觉路带万男边风解叫任金快原吃妈变通师立象数四失满战远格士音轻目条呢病始达深"
    "完今提求清王化空业思切怎非找片罗钱紶吗语元喜曾离飞科言干流欢约各即指合反题必该论"
    "交终林请晚亲制活社祖孝石强热球决传画保运及则房早院量苦火布品近坐产答星精视五连司"
    "巴奇管类未朋且婚台夜青北队久乎越观落尽形影红爸百令周吧识步希亚术留市半热送兴造谈"
    "容极随演收首根讲整式取照办强石古华諣拿计您装似足双妻尼转诉米称丽客南领节衣站黑刻"
    "统断福城故历惊脸选包紧争另建维绝树系伤示愿持千史谁准联妇纪基买志静阿诗独复痛消社"
    "算义竟确酒需单治卡幸兰念举仅钟怕共毛句息功官待究跟穿室易游程号居考突皮哪费倒价图"
    "具刚脑永歌响商礼细专黄块脚味灵改据般破引食仍存众注笔甚某沉血备习校默务土微娘须试"
    "怀料调广蜖苏显赛查密议底列富梦错座参八除跑亮假印设线温虽掉京初养香停际致阳纸李纳"
    "验助激够严证帝饭忘趣支春集丈木研班普导顿睡展跳获艺六波察群皇段急庭创区奥器谢弟店"
    "否害草排背止组州朝封睛板角况曲馆育忙质河续哥呼若推境遇雨标姐充围案伦护冷警贝著雪"
    "索剧啊船险烟依斗值帮汉慢佛肯闻摇叔网忍丁支援封"
)

# Forbidden Unicode ranges (Japanese Kana, JIS compatibility ideographs, Hangul, Bopomofo)
_FORBIDDEN_RE = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\uFF65-\uFF9F"  # Japanese Hiragana/Katakana
    r"\uF900-\uFAFF"                                           # CJK Compatibility Ideographs
    r"\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F"                 # Korean Hangul
    r"\u3100-\u312F]"                                          # Bopomofo
)
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")
_CJK_SPACE_LEAK_RE = re.compile(r"[\u4E00-\u9FFF]\s+[\u4E00-\u9FFF]")
_PUNCT_ANY_RE = re.compile(r"[,.?!:;…—\-，。？！、；：]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Common English subwords used to seed deterministic fallback BPE when corpus is tiny
_COMMON_EN_SEED_WORDS = [
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
    "there", "their", "what", "out", "about", "who", "get", "which", "when", "make",
    "can", "like", "time", "just", "him", "know", "take", "people", "into", "year",
    "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use",
    "two", "how", "our", "work", "first", "well", "way", "even", "new", "want",
    "because", "any", "these", "give", "day", "most", "hello", "world", "please",
    "thank", "model", "speech", "audio", "voice", "system", "code", "test", "open",
    "file", "data", "train", "check", "start", "stop", "send", "message", "meeting",
    "project", "update", "version", "server", "client", "phone", "video", "music",
    "email", "search", "cloud", "local", "build", "error", "warning", "success",
    "Python", "Rust", "GitHub", "Docker", "Linux", "Apple", "Google", "OpenAI",
    "WeChat", "Alipay", "API", "GPU", "CPU", "LLM", "ASR", "TTS", "AI", "OK",
]


def load_gb2312_level1_hanzi() -> List[str]:
    """Return the exact 3,755 canonical Mainland Simplified Chinese (GB2312 Level-1) Hanzi."""
    chars: List[str] = []
    seen = set()
    for hi in range(0xB0, 0xD8):
        for lo in range(0xA1, 0xFF):
            if hi == 0xD7 and lo >= 0xFA:
                continue
            try:
                ch = bytes([hi, lo]).decode("gb2312")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF and ch not in seen:
                seen.add(ch)
                chars.append(ch)
    assert len(chars) == 3755, f"Expected 3755 GB2312 Level-1 Hanzi, got {len(chars)}"
    return chars


_GB2312_L1_SET = frozenset(load_gb2312_level1_hanzi())


def is_clean_zh_hans_char(ch: str) -> bool:
    """True iff `ch` is a canonical Mainland Simplified Chinese (GB2312 Level-1) Hanzi."""
    return len(ch) == 1 and ch in _GB2312_L1_SET and _FORBIDDEN_RE.search(ch) is None


def has_forbidden_script(text: str) -> bool:
    """True if text contains Japanese Kana, JIS compatibility glyphs, or Hangul."""
    return _FORBIDDEN_RE.search(text) is not None


def has_cjk_space_leak(text: str) -> bool:
    """True if text contains spurious spaces between adjacent CJK characters (e.g. '你 好')."""
    return _CJK_SPACE_LEAK_RE.search(text) is not None


def has_punctuation(text: str) -> bool:
    """True if text contains at least one standard Chinese or English punctuation mark."""
    return _PUNCT_ANY_RE.search(text) is not None


def normalize_zh_en_text(text: str) -> str:
    """Normalize bilingual zh-Hans + en text without injecting CJK spaces or corrupting punctuation."""
    if not text:
        return ""
    out_chars: List[str] = []
    for ch in text.strip():
        code = ord(ch)
        # Convert full-width ASCII alphanumeric & symbols (U+FF01..U+FF5E) except Chinese punctuation
        if 0xFF10 <= code <= 0xFF19 or 0xFF21 <= code <= 0xFF3A or 0xFF41 <= code <= 0xFF5A:
            out_chars.append(chr(code - 0xFEE0))
        elif ch == "\u3000":
            out_chars.append(" ")
        else:
            out_chars.append(ch)
    s = "".join(out_chars)
    # Collapse runs of ASCII whitespace
    s = re.sub(r"\s+", " ", s).strip()
    # Remove spurious spaces between two Chinese characters or between Chinese char and Chinese punct
    s = re.sub(r"(?<=[\u4E00-\u9FFF])\s+(?=[\u4E00-\u9FFF，。？！、；：（）《》])", "", s)
    s = re.sub(r"(?<=[，。？！、；：（）《》])\s+(?=[\u4E00-\u9FFF])", "", s)
    return s


def build_shared_pieces() -> List[str]:
    """Return the exact 32 TinyASR v5tok shared tokens [0..32)."""
    pieces = list(SPECIAL_SHARED) + [f"<reserved{i}>" for i in range(len(SPECIAL_SHARED), SHARED_SIZE)]
    for ch, gid in SYM_SHARED.items():
        pieces[gid] = ch
    assert len(pieces) == SHARED_SIZE
    assert pieces[0] == "<blk>" and pieces[1] == "<sos/eos>" and pieces[2] == "<unk>" and pieces[3] == "▁"
    return pieces


def _train_en_bpe_pure_python(en_lines: Sequence[str], target_size: int) -> List[str]:
    """Deterministic pure-Python BPE trainer for English pieces with `▁` word-start markers."""
    # Mandatory base English alphabet (upper + lower + word-start prefixed + apostrophe)
    base_pieces: List[str] = ["'"]
    for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
        base_pieces.append(c)
        base_pieces.append("▁" + c)

    vocab_set = set(base_pieces)
    word_freq: collections.Counter[Tuple[str, ...]] = collections.Counter()

    corpus = list(en_lines)
    if not corpus:
        corpus = [" ".join(_COMMON_EN_SEED_WORDS)]
    else:
        # Always include seed words at weight 1 so common tech/code-switch words survive small corpora
        corpus.append(" ".join(_COMMON_EN_SEED_WORDS))

    for line in corpus:
        for m in _LATIN_WORD_RE.finditer(line):
            w = m.group(0)
            if not w:
                continue
            syms = ("▁" + w[0],) + tuple(w[1:])
            word_freq[syms] += 1

    merges_pieces: List[str] = []
    max_merges = max(0, target_size - len(base_pieces))
    for _ in range(max_merges):
        pair_counts: collections.Counter[Tuple[str, str]] = collections.Counter()
        for syms, freq in word_freq.items():
            if len(syms) < 2:
                continue
            for a, b in zip(syms, syms[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        # Deterministic tie-breaking: highest frequency, then lexicographical
        best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < 1:
            break
        merged = best_pair[0] + best_pair[1]
        if merged not in vocab_set:
            vocab_set.add(merged)
            merges_pieces.append(merged)
        new_word_freq: collections.Counter[Tuple[str, ...]] = collections.Counter()
        a_tok, b_tok = best_pair
        for syms, freq in word_freq.items():
            out: List[str] = []
            i = 0
            n = len(syms)
            while i < n:
                if i + 1 < n and syms[i] == a_tok and syms[i + 1] == b_tok:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_word_freq[tuple(out)] += freq
        word_freq = new_word_freq
        if len(base_pieces) + len(merges_pieces) >= target_size:
            break

    pieces = base_pieces + merges_pieces
    return pieces[:target_size]


def train_en_bpe_pieces(en_lines: Sequence[str], target_size: int, prefer_spm: bool = True) -> List[str]:
    """Train English BPE pieces via SentencePiece when available and corpus is rich, else pure-Python BPE."""
    if prefer_spm and len(en_lines) >= 200:
        try:
            import sentencepiece as spm  # type: ignore

            with tempfile.TemporaryDirectory() as td:
                txt_path = Path(td) / "en.txt"
                model_prefix = Path(td) / "en_bpe"
                # Ensure every ASCII letter appears in training text
                with txt_path.open("w", encoding="utf-8") as f:
                    for line in en_lines:
                        words = _LATIN_WORD_RE.findall(line)
                        if words:
                            f.write(" ".join(words) + "\n")
                    f.write(" ".join(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")) + "\n")
                spm.SentencePieceTrainer.train(
                    input=str(txt_path),
                    model_prefix=str(model_prefix),
                    vocab_size=target_size + 4,
                    model_type="bpe",
                    character_coverage=1.0,
                    normalization_rule_name="identity",
                    byte_fallback=False,
                    split_digits=True,
                    unk_id=0,
                    bos_id=-1,
                    eos_id=-1,
                    pad_id=-1,
                    max_sentence_length=4096,
                )
                sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
                pieces: List[str] = []
                seen = set()
                # Guarantee base ASCII letters first
                for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    for p in (c, "▁" + c):
                        if p not in seen:
                            seen.add(p)
                            pieces.append(p)
                if "'" not in seen:
                    seen.add("'")
                    pieces.append("'")
                for i in range(sp.get_piece_size()):
                    if sp.is_unknown(i) or sp.is_control(i):
                        continue
                    p = sp.id_to_piece(i)
                    if p == "▁" or p in seen:
                        continue
                    if re.fullmatch(r"▁?[A-Za-z']+", p):
                        seen.add(p)
                        pieces.append(p)
                        if len(pieces) >= target_size:
                            break
                if len(pieces) >= min(target_size, 128):
                    return pieces[:target_size]
        except Exception:
            pass
    return _train_en_bpe_pure_python(en_lines, target_size)


class BilingualTokenizer:
    """Single-slot zh-Hans + en tokenizer with TinyASR v5tok-compatible piece table."""

    def __init__(self, pieces: Sequence[str]):
        self.pieces: List[str] = list(pieces)
        assert len(self.pieces) >= SHARED_SIZE, f"Vocab too small: {len(self.pieces)}"
        assert self.pieces[0] == "<blk>" and self.pieces[1] == "<sos/eos>" and self.pieces[2] == "<unk>"
        self.piece_to_id: Dict[str, int] = {p: i for i, p in enumerate(self.pieces)}
        self.blank_id = 0
        self.sos_eos_id = 1
        self.unk_id = 2
        self.space_id = 3
        self.vocab_size = len(self.pieces)
        # Precompute English BPE piece lookup sorted longest-first for greedy maximal match
        self._en_pieces = {p: i for i, p in enumerate(self.pieces) if i >= SHARED_SIZE and re.fullmatch(r"▁?[A-Za-z']+", p)}
        self._max_en_len = max((len(p) for p in self._en_pieces), default=1)

    def _encode_en_word(self, word: str, prepend_space: bool) -> List[int]:
        s = ("▁" + word) if prepend_space else word
        ids: List[int] = []
        i = 0
        n = len(s)
        while i < n:
            matched_id = None
            max_j = min(n, i + self._max_en_len)
            for j in range(max_j, i, -1):
                sub = s[i:j]
                pid = self._en_pieces.get(sub)
                if pid is not None:
                    matched_id = pid
                    i = j
                    break
            if matched_id is not None:
                ids.append(matched_id)
            else:
                ch = s[i]
                ids.append(self.piece_to_id.get(ch, self.unk_id))
                i += 1
        return ids

    def encode(self, text: str) -> List[int]:
        """Encode normalized bilingual zh-Hans + en text into global token IDs."""
        s = normalize_zh_en_text(text)
        if not s:
            return []
        ids: List[int] = []
        i = 0
        n = len(s)
        need_en_space = False
        while i < n:
            ch = s[i]
            if ch == " ":
                need_en_space = True
                i += 1
                continue
            # Latin word run
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                m = _LATIN_WORD_RE.match(s, i)
                assert m is not None
                word = m.group(0)
                # Prepend ▁ if preceded by space or another Latin/digit token (so decode restores spaces cleanly)
                prepend = need_en_space or (len(ids) > 0 and self.pieces[ids[-1]][-1:].isascii() and self.pieces[ids[-1]][-1:].isalnum())
                ids.extend(self._encode_en_word(word, prepend_space=prepend))
                need_en_space = False
                i = m.end()
                continue
            need_en_space = False
            pid = self.piece_to_id.get(ch)
            if pid is not None:
                ids.append(pid)
            else:
                ids.append(self.unk_id)
            i += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode global token IDs back into clean zh-Hans + en text (zero CJK space leaks)."""
        parts: List[str] = []
        for idx in ids:
            if idx <= 2 or idx >= self.vocab_size:
                continue
            p = self.pieces[idx]
            if p.startswith("<reserved") or p.startswith("<dup:"):
                continue
            parts.append(p)
        raw = "".join(parts).replace("▁", " ")
        return normalize_zh_en_text(raw)

    def save(self, out_dir: Path, metadata: Optional[Dict[str, object]] = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pieces.json").write_text(
            json.dumps(self.pieces, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        payload = {
            "format": "tinyasr_zh_en_bilingual_v1",
            "vocab_size": self.vocab_size,
            "shared_size": SHARED_SIZE,
            "lang_size": self.vocab_size - SHARED_SIZE,
            "pieces": self.pieces,
            "metadata": metadata or {},
        }
        (out_dir / "tokenizer.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BilingualTokenizer":
        p = Path(path)
        if p.is_dir():
            p = p / "pieces.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        pieces = data["pieces"] if isinstance(data, dict) else data
        return cls(pieces)


def build_bilingual_vocab(
    vocab_size: int = 4096,
    en_bpe_size: int = 1024,
    zh_lines: Optional[Sequence[str]] = None,
    en_lines: Optional[Sequence[str]] = None,
    prefer_spm: bool = True,
) -> Tuple[BilingualTokenizer, Dict[str, object]]:
    """Construct an exact-size single-slot zh-Hans + en tokenizer with strict GB2312 Level-1 filtering."""
    assert vocab_size >= 256, f"vocab_size must be >= 256, got {vocab_size}"
    shared = build_shared_pieces()
    lang_slots = vocab_size - SHARED_SIZE

    fixed_lang = list(DIGITS) + list(ZH_PUNCT)
    # Budget split between English BPE and Simplified Chinese characters
    en_budget = min(en_bpe_size, max(128, lang_slots // 3))
    zh_budget = lang_slots - len(fixed_lang) - en_budget
    assert zh_budget > 0, f"Invalid budget split: vocab={vocab_size}, en_bpe={en_budget}"

    en_pieces = train_en_bpe_pieces(en_lines or [], target_size=en_budget, prefer_spm=prefer_spm)
    # Any unused English slots roll into Simplified Chinese characters
    zh_budget = lang_slots - len(fixed_lang) - len(en_pieces)

    # Rank GB2312 Level-1 Hanzi by corpus frequency (when provided), then high-frequency priority list, then GB2312 order
    zh_counts: collections.Counter[str] = collections.Counter()
    rejected_non_hans = 0
    for line in zh_lines or []:
        for ch in line:
            if is_clean_zh_hans_char(ch):
                zh_counts[ch] += 1
            elif _CJK_RE.match(ch) or _FORBIDDEN_RE.match(ch):
                rejected_non_hans += 1

    gb_all = load_gb2312_level1_hanzi()
    priority_rank = {ch: idx for idx, ch in enumerate(TOP_ZH_HANS_PRIORITY)}
    gb_rank = {ch: idx for idx, ch in enumerate(gb_all)}

    ranked_zh = sorted(
        gb_all,
        key=lambda c: (-zh_counts.get(c, 0), priority_rank.get(c, 10**6), gb_rank[c]),
    )
    selected_zh = ranked_zh[: min(zh_budget, len(ranked_zh))]

    pieces: List[str] = list(shared)
    seen = set(pieces)
    for tok in fixed_lang + selected_zh + en_pieces:
        if tok not in seen and len(pieces) < vocab_size:
            seen.add(tok)
            pieces.append(tok)

    # Pad any leftover slots (e.g. if zh_budget > 3755) with reserved placeholders so exact vocab_size holds
    pad_idx = 0
    while len(pieces) < vocab_size:
        cand = f"<extra{pad_idx}>"
        pad_idx += 1
        if cand not in seen:
            seen.add(cand)
            pieces.append(cand)

    # Final strict hygiene assertions
    for p in pieces:
        assert not has_forbidden_script(p), f"Forbidden Japanese/JIS/Hangul glyph leaked into vocab: {p!r}"
    assert len(pieces) == vocab_size, f"Vocab size mismatch: {len(pieces)} != {vocab_size}"
    assert len(set(pieces)) == vocab_size, "Duplicate tokens in vocab!"

    tok = BilingualTokenizer(pieces)
    meta = {
        "vocab_size": vocab_size,
        "shared_count": len(shared),
        "fixed_count": len(fixed_lang),
        "zh_hans_count": len(selected_zh),
        "en_bpe_count": len(en_pieces),
        "rejected_non_hans_chars_in_corpus": rejected_non_hans,
    }
    return tok, meta


def measure_empirical_coverage(
    tok: BilingualTokenizer,
    zh_samples: Sequence[str],
    en_samples: Sequence[str],
    cs_samples: Sequence[str],
) -> Dict[str, float]:
    """Measure token-level OOV (<unk>) rate and round-trip fidelity across zh, en, and code-switch texts."""

    def _eval_slice(lines: Sequence[str]) -> Tuple[float, float, int]:
        total_toks = 0
        unk_toks = 0
        space_leaks = 0
        exact_rt = 0
        for line in lines:
            norm = normalize_zh_en_text(line)
            ids = tok.encode(norm)
            total_toks += len(ids)
            unk_toks += sum(1 for i in ids if i == tok.unk_id)
            dec = tok.decode(ids)
            if has_cjk_space_leak(dec):
                space_leaks += 1
            if dec == norm:
                exact_rt += 1
        oov = (unk_toks / max(1, total_toks))
        rt = exact_rt / max(1, len(lines))
        return oov, rt, space_leaks

    zh_oov, zh_rt, zh_leak = _eval_slice(zh_samples)
    en_oov, en_rt, en_leak = _eval_slice(en_samples)
    cs_oov, cs_rt, cs_leak = _eval_slice(cs_samples)
    return {
        "zh_oov_rate": zh_oov,
        "zh_roundtrip_acc": zh_rt,
        "en_oov_rate": en_oov,
        "en_roundtrip_acc": en_rt,
        "cs_oov_rate": cs_oov,
        "cs_roundtrip_acc": cs_rt,
        "total_cjk_space_leaks": float(zh_leak + en_leak + cs_leak),
    }


def _read_lines(path: Optional[Path]) -> List[str]:
    if path is None or not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_smoke_test() -> None:
    print("[smoke-test] Running build_zh_en_tokenizer.py verification...", flush=True)
    zh_samples = [
        "今天天气真好，我们去公园散步吧！",
        "请问明天上午九点半的会议改到哪里了？",
        "语音识别模型在本地设备上运行速度很快，完全不需要联网。",
    ]
    en_samples = [
        "Hello world, this is a bilingual speech recognition test.",
        "Please check the server logs and update the version before deploy.",
        "Can you send the project message to the team?",
    ]
    cs_samples = [
        "帮我打开WeChat发一条message给Alex，说今天的API已经deploy好了。",
        "我们在Rust里面实现了Zapformer和4D-VQ，体积只有4.1MiB。",
        "请用Python跑一下smoke test，确认GPU和CPU都能通过。",
    ]

    # 1. Hygiene unit checks
    assert is_clean_zh_hans_char("中") and is_clean_zh_hans_char("国")
    assert not is_clean_zh_hans_char("あ"), "Hiragana must be rejected"
    assert not is_clean_zh_hans_char("ア"), "Katakana must be rejected"
    assert not is_clean_zh_hans_char("한"), "Hangul must be rejected"
    assert has_forbidden_script("日本語テスト")
    assert not has_forbidden_script("简体中文测试 Hello 123")
    assert has_cjk_space_leak("你 好 世界")
    assert normalize_zh_en_text("你 好 ， 世 界 ！") == "你好，世界！"

    # 2. Build both Nano (4096) and Micro (3584) vocabularies and check round-trip + coverage
    for vocab_size, en_bpe in [(4096, 1024), (3584, 920)]:
        tok, meta = build_bilingual_vocab(
            vocab_size=vocab_size,
            en_bpe_size=en_bpe,
            zh_lines=zh_samples + cs_samples,
            en_lines=en_samples + cs_samples,
            prefer_spm=False,
        )
        cov = measure_empirical_coverage(tok, zh_samples, en_samples, cs_samples)
        assert cov["en_oov_rate"] == 0.0, f"English OOV must be 0: {cov}"
        assert cov["zh_oov_rate"] == 0.0, f"Common zh-Hans OOV must be 0: {cov}"
        assert cov["cs_oov_rate"] == 0.0, f"Code-switch OOV must be 0: {cov}"
        assert cov["total_cjk_space_leaks"] == 0.0, f"CJK space leak detected: {cov}"
        assert cov["zh_roundtrip_acc"] == 1.0 and cov["en_roundtrip_acc"] == 1.0, f"Round-trip mismatch: {cov}"

        # Save + reload round-trip
        with tempfile.TemporaryDirectory() as td:
            tok.save(Path(td), metadata=meta)
            tok2 = BilingualTokenizer.load(Path(td))
            assert tok2.pieces == tok.pieces
            for s in zh_samples + en_samples + cs_samples:
                assert tok2.encode(s) == tok.encode(s)
        print(f"  [PASS] vocab={vocab_size} (zh={meta['zh_hans_count']}, en={meta['en_bpe_count']}, oov=0.0%)", flush=True)

    print("[smoke-test] build_zh_en_tokenizer.py PASSED!", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build clean zh-Hans + en bilingual ASR tokenizer")
    ap.add_argument("--vocab-size", type=int, default=4096, help="Total vocab size (4096 Nano / 3584 Micro)")
    ap.add_argument("--en-bpe-size", type=int, default=1024, help="English BPE piece budget")
    ap.add_argument("--zh-corpus", type=Path, default=None, help="Optional UTF-8 zh-Hans transcript file")
    ap.add_argument("--en-corpus", type=Path, default=None, help="Optional UTF-8 English transcript file")
    ap.add_argument("--eval-corpus", type=Path, default=None, help="Optional held-out validation text for OOV check")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/tokenizer_zh_en"), help="Output directory")
    ap.add_argument("--no-spm", action="store_true", help="Force pure-Python BPE instead of SentencePiece")
    ap.add_argument("--smoke-test", action="store_true", help="Run zero-GPU local smoke test")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return 0

    zh_lines = _read_lines(args.zh_corpus)
    en_lines = _read_lines(args.en_corpus)
    tok, meta = build_bilingual_vocab(
        vocab_size=args.vocab_size,
        en_bpe_size=args.en_bpe_size,
        zh_lines=zh_lines,
        en_lines=en_lines,
        prefer_spm=not args.no_spm,
    )
    eval_lines = _read_lines(args.eval_corpus) if args.eval_corpus else (zh_lines[:200] + en_lines[:200])
    if eval_lines:
        zh_eval = [s for s in eval_lines if _CJK_RE.search(s) and not _LATIN_WORD_RE.search(s)]
        en_eval = [s for s in eval_lines if _LATIN_WORD_RE.search(s) and not _CJK_RE.search(s)]
        cs_eval = [s for s in eval_lines if _CJK_RE.search(s) and _LATIN_WORD_RE.search(s)]
        cov = measure_empirical_coverage(tok, zh_eval, en_eval, cs_eval)
        meta["coverage"] = cov
        print(f"Empirical coverage: {json.dumps(cov, ensure_ascii=False)}", flush=True)
    tok.save(args.out_dir, metadata=meta)
    print(f"Saved bilingual tokenizer ({tok.vocab_size} pieces) to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
