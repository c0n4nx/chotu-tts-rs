// Exact TypeScript port of Chotu-TTS v0.3 bilingual_frontend.py (0-byte vocab.json diff).
import { pinyin } from "pinyin-pro";

export interface ZhPinyinTable {
  readonly base: Record<string, string>;
  readonly exact: Record<string, string>;
}

export interface G2PResult {
  readonly ipa: string;
  readonly ids: number[];
}

const CJK_RE = /[\u4e00-\u9fff]/;
const LATIN_RE = /[A-Za-z][A-Za-z0-9'’\-\.]*(?:\s+[A-Za-z][A-Za-z0-9'’\-\.]*)*/g;
const ACRONYM_RE = /^[A-Z]{2,5}$/;
const ALNUM_SPLIT_RE = /^([A-Za-z]{1,6})(\d+)$/;
const TONES = new Set(["→", "↗", "↓", "↘"]);

const SPELL_ACRONYMS = new Set([
  "AI", "API", "ASR", "CI", "CD", "CLI", "CPU", "CSS", "CSV", "DB", "DNS",
  "FPS", "GPU", "HTML", "HTTP", "HTTPS", "ID", "IO", "LLM", "ML", "OS",
  "PDF", "PNG", "PR", "QA", "QPS", "RGB", "RPC", "RTF", "RTT", "SDK",
  "SQL", "SSH", "SSL", "TCP", "TLS", "TPS", "TTS", "UDP", "UI", "URI",
  "URL", "UTF", "UX", "WAV", "XML",
]);

const TECH_IPA: Record<string, string> = {
  JSON: "ʤˈAsᵊn", ONNX: "ˈɑnɪks", CUDA: "kˈudə", WASM: "wˈɑzᵊm",
  YAML: "jˈæmᵊl", INT: "ˈɪnt", UINT: "jˈuˌɪnt", NUMPY: "nˈʌmpˌI",
  PYTORCH: "pˈItˌɔɹʧ", PYTHON: "pˈIθˌɑn", GITHUB: "ɡˈɪthˌʌb", GITLAB: "ɡˈɪtlˌæb",
  RUST: "ɹˈʌst", LINUX: "lˈɪnəks", DOCKER: "dˈɑkɚ", MACOS: "mˈækˌOˌɛs",
  IOS: "ˈIˌOˌɛs", LORA: "lˈɔɹə", DORA: "dˈɔɹə", GGUF: "ʤˈiʤˌijˌuˌɛf",
  SAFETENSORS: "sˈAftˌɛnsɚz", KUBERNETES: "kˌubɚnˈɛtiz", TENSA: "tˈɛnsə",
  TENSOR: "tˈɛnsɚ", QWEN: "ʧwˈɛn", LLAMA: "lˈɑmə", DEEPSEEK: "dˈipsˌik",
  GEMINI: "ʤˈɛmənˌI", CLAUDE: "klˈɔd", OPENAI: "ˈOpənˌAˌI", AWS: "ˈAdˌʌbᵊljˌuˌɛs",
  GCP: "ʤˈisˌipˌi", GRPC: "ʤˈiˌɑɹpˌisˌi", OAUTH: "ˈOˌɔθ", JWT: "ʤˈAdˌʌbᵊljˌutˌi",
  SIMD: "sˈɪmdˌi", WEBGPU: "wˈɛbʤˌipˌijˌu", TYPESCRIPT: "tˈIpskɹˌɪpt",
  JAVASCRIPT: "ʤˈɑvəskɹˌɪpt", POSTGRES: "pˈOstɡɹˌɛs", REDIS: "ɹˈɛdɪs",
  KAFKA: "kˈɑfkə", FASTAPI: "fˈæstˌApˌiˌI", NEXTJS: "nˈɛkstʤˌAˌɛs",
  RUNTIME: "ɹˈʌntˌIm", CHOTU: "ʧˈOtu", TTS: "tˈitˌiˌɛs", FFT: "ˌɛfˌɛftˈi",
  CDN: "sˌidˌiˈɛn", WEBASSEMBLY: "wˈɛbəsˌɛmbli", CARPLAY: "kˈɑɹplˌA",
  MEDIASESSION: "mˈidijəsˌɛʃᵊn", UNSAFE: "ˌʌnsˈAf",
};

const ZH_WORD_TONE_FIX: Record<string, string[]> = {
  轻量: ["qing1", "liang4"],
  重量: ["zhong4", "liang4"],
  容量: ["rong2", "liang4"],
  质量: ["zhi4", "liang4"],
  能量: ["neng2", "liang4"],
  流量: ["liu2", "liang4"],
  批量: ["pi1", "liang4"],
};

const EN_LETTERS: Record<string, string> = {
  A: "ˈA", B: "bˈi", C: "sˈi", D: "dˈi", E: "ˈi", F: "ˈɛf", G: "ʤˈi",
  H: "ˈAʧ", I: "ˈI", J: "ʤˈA", K: "kˈA", L: "ˈɛl", M: "ˈɛm", N: "ˈɛn",
  O: "ˈO", P: "pˈi", Q: "kjˈu", R: "ˈɑɹ", S: "ˈɛs", T: "tˈi", U: "jˈu",
  V: "vˈi", W: "dˈʌbᵊljˌu", X: "ˈɛks", Y: "wˈI", Z: "zˈi",
};

const NEUTRAL_SECOND = new Set([
  "认识", "知道", "时候", "朋友", "东西", "事情", "地方", "什么", "怎么",
  "喜欢", "明白", "告诉", "意思", "关系", "便宜", "清楚", "舒服", "麻烦",
  "客气", "玻璃", "衣服", "眼睛", "耳朵", "头发", "名字", "声音", "太阳",
  "月亮", "先生", "学生", "医生", "我们", "你们", "他们", "她们", "它们",
]);

const YI_KEEP_FIRST = new Set(["第一", "第二", "第三", "统一", "之一", "唯一", "单一", "一一"]);
const CN_DIGITS = "零一二三四五六七八九";
const PUNCT_MAP: Record<string, string> = {
  "，": ",", "。": ".", "？": "?", "！": "!", "、": ",",
  "；": ";", "：": ":", "（": "(", "）": ")", "《": "“", "》": "”",
  "“": "“", "”": "”", "—": ",", "–": ",", "…": ".",
};
const TONE_NUM_TO_SYM: Record<string, string> = { "1": "→", "2": "↗", "3": "↓", "4": "↘", "5": "", "0": "" };

function mapPunct(s: string): string {
  let out = "";
  for (const ch of s) out += PUNCT_MAP[ch] ?? ch;
  return out;
}

function intToZh(n: number): string {
  if (n === 0) return "零";
  if (n >= 100_000_000) {
    const hi = Math.floor(n / 100_000_000);
    const lo = n % 100_000_000;
    return intToZh(hi) + "亿" + (lo === 0 ? "" : (lo < 10_000_000 ? "零" : "") + intToZh(lo));
  }
  if (n >= 10_000) {
    const hi = Math.floor(n / 10_000);
    const lo = n % 10_000;
    return intToZh(hi) + "万" + (lo === 0 ? "" : (lo < 1000 ? "零" : "") + intToZh(lo));
  }
  const units: Array<[number, string]> = [[1000, "千"], [100, "百"], [10, "十"], [1, ""]];
  const out: string[] = [];
  let needZero = false;
  for (const [u, sym] of units) {
    const d = Math.floor(n / u);
    n %= u;
    if (d > 0) {
      if (needZero && out.length > 0) out.push("零");
      needZero = false;
      if (!(u === 10 && d === 1 && out.length === 0)) out.push(CN_DIGITS[d]);
      if (sym) out.push(sym);
    } else if (out.length > 0) {
      needZero = true;
    }
  }
  return out.join("");
}

function normalizeZhNumbers(text: string): string {
  if (!CJK_RE.test(text)) return text;
  text = text.replace(/(\d+)\s*[×xX]\s*(\d+)/g, (_, a: string, b: string) => intToZh(parseInt(a, 10)) + "乘" + intToZh(parseInt(b, 10)));
  text = text.replace(/(\d+(?:\.\d+)?)%/g, (_, val: string) => {
    if (val.includes(".")) {
      const [a, b] = val.split(".", 2);
      return "百分之" + intToZh(parseInt(a, 10)) + "点" + [...b].map((c) => CN_DIGITS[+c]).join("");
    }
    return "百分之" + intToZh(parseInt(val, 10));
  });
  text = text.replace(/(\d{4})年/g, (_, y: string) => [...y].map((c) => CN_DIGITS[+c]).join("") + "年");
  text = text.replace(/(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])/g, (s: string) => {
    if (s.includes(".")) {
      const [a, b] = s.split(".", 2);
      return intToZh(parseInt(a, 10)) + "点" + [...b].map((c) => CN_DIGITS[+c]).join("");
    }
    if (s.length > 8 || (s.length > 1 && s[0] === "0")) {
      return [...s].map((c) => CN_DIGITS[+c]).join("");
    }
    return intToZh(parseInt(s, 10));
  });
  return text;
}

function demoteStress(ipa: string): string {
  return ipa.replaceAll("ˈ", "ˌ");
}

function joinCompactEn(parts: string[]): string {
  const clean = parts.map((p) => p.trim()).filter(Boolean);
  if (!clean.length) return "";
  if (clean.length === 1) return clean[0];
  return clean[0] + clean.slice(1).map(demoteStress).join("");
}

function isLetterAcronym(tok: string): boolean {
  if (!ACRONYM_RE.test(tok)) return false;
  if (TECH_IPA[tok]) return false;
  if (SPELL_ACRONYMS.has(tok)) return true;
  return !/[AEIOU]/.test(tok);
}

function charTone(ph: string): string {
  for (const c of ph) if (TONES.has(c)) return c;
  return "";
}

function setTone(ph: string, tone: string): string {
  if ([...ph].some((c) => TONES.has(c))) return ph.replace(/[→↗↓↘]/, tone);
  if (!tone) return ph;
  if (ph.endsWith("n") || ph.endsWith("ŋ")) return ph.slice(0, -1) + tone + ph.slice(-1);
  return ph + tone;
}

function intToEnWords(n: number): string[] {
  const ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
  const tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
  if (n < 20) return [ones[n]];
  if (n < 100) {
    const t = Math.floor(n / 10);
    const r = n % 10;
    return r ? [tens[t], ones[r]] : [tens[t]];
  }
  if (n < 1000) {
    const h = Math.floor(n / 100);
    const r = n % 100;
    return r ? [ones[h], "hundred", ...intToEnWords(r)] : [ones[h], "hundred"];
  }
  if (n < 1_000_000) {
    const th = Math.floor(n / 1000);
    const r = n % 1000;
    return r ? [...intToEnWords(th), "thousand", ...intToEnWords(r)] : [...intToEnWords(th), "thousand"];
  }
  return [...String(n)].map((d) => ones[+d]);
}

function fallbackWordIpa(word: string): string {
  const rules: Array<[string, string]> = [
    ["tion", "ʃᵊn"], ["sion", "ʒᵊn"], ["ch", "ʧ"], ["sh", "ʃ"], ["th", "θ"],
    ["ph", "f"], ["ng", "ŋ"], ["qu", "kw"], ["ck", "k"], ["ee", "i"], ["oo", "u"],
    ["ai", "A"], ["ay", "A"], ["ea", "i"], ["ou", "W"], ["ow", "O"], ["oi", "Y"],
    ["oy", "Y"], ["ar", "ɑɹ"], ["er", "ɚ"], ["ir", "ɜɹ"], ["or", "ɔɹ"], ["ur", "ɜɹ"],
  ];
  const single: Record<string, string> = {
    a: "æ", b: "b", c: "k", d: "d", e: "ɛ", f: "f", g: "ɡ", h: "h", i: "ɪ",
    j: "ʤ", k: "k", l: "l", m: "m", n: "n", o: "ɑ", p: "p", q: "k", r: "ɹ",
    s: "s", t: "t", u: "ʌ", v: "v", w: "w", x: "ks", y: "j", z: "z",
  };
  const s = word.toLowerCase();
  let out = "";
  let i = 0;
  while (i < s.length) {
    let matched = false;
    for (const [pat, rep] of rules) {
      if (s.startsWith(pat, i)) {
        out += rep;
        i += pat.length;
        matched = true;
        break;
      }
    }
    if (!matched) {
      out += single[s[i]] ?? "";
      i += 1;
    }
  }
  return out;
}

/** Chinese + English + code-switching G2P frontend strictly targeting the 179-token Chotu-TTS v0.3 vocabulary. */
export class BilingualG2P {
  private readonly vocab: Record<string, number>;
  private readonly zhBase: Record<string, string>;
  private readonly zhExact: Record<string, string>;
  private readonly enLex: Record<string, string>;
  private readonly zhSegmenter: Intl.Segmenter | null;

  constructor(
    vocab: Record<string, number>,
    zhTable: ZhPinyinTable,
    enLexicon: Record<string, string>,
  ) {
    this.vocab = vocab;
    this.zhBase = zhTable.base;
    this.zhExact = zhTable.exact;
    this.enLex = enLexicon;
    this.zhSegmenter =
      typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
        ? new Intl.Segmenter("zh-CN", { granularity: "word" })
        : null;
  }

  private pyToIpa(pyNum: string): string {
    const clean = pyNum.toLowerCase().replace("ü", "v").replace("u:", "v");
    if (this.zhExact[clean]) return this.zhExact[clean];
    const m = clean.match(/^([a-z]+)([0-5]?)$/);
    if (!m) return "";
    const base = m[1];
    const tSym = TONE_NUM_TO_SYM[m[2] || "5"] ?? "";
    return this.zhBase[base] ? this.zhBase[base].replace("{T}", tSym) : "";
  }

  private enWordIpa(word: string): string {
    const w = word.replaceAll("’", "'").trim();
    if (!w) return "";
    const up = w.toUpperCase();
    if (TECH_IPA[up]) return TECH_IPA[up];
    if (isLetterAcronym(w)) return joinCompactEn([...w].map((c) => EN_LETTERS[c]));
    if (/^\d+$/.test(w)) {
      const n = parseInt(w, 10);
      if (this.enLex[w]) return this.enLex[w];
      return intToEnWords(n).map((x) => this.enLex[x] || fallbackWordIpa(x)).join(" ");
    }
    const low = w.toLowerCase();
    if (this.enLex[low]) return this.enLex[low];
    if (w.includes("-")) {
      return w.split("-").filter(Boolean).map((p) => this.enWordIpa(p)).join(" ");
    }
    if (low.endsWith("s") && low.length > 3 && this.enLex[low.slice(0, -1)]) {
      return this.enLex[low.slice(0, -1)] + "z";
    }
    if (low.endsWith("ed") && low.length > 4 && this.enLex[low.slice(0, -2)]) {
      return this.enLex[low.slice(0, -2)] + "d";
    }
    if (low.endsWith("ing") && low.length > 5 && this.enLex[low.slice(0, -3)]) {
      return this.enLex[low.slice(0, -3)] + "ɪŋ";
    }
    return fallbackWordIpa(low);
  }

  private alnumIpa(pfx: string, num: string): string {
    const numIpa = this.enWordIpa(num).replaceAll("T", "t").trim();
    let pfxIpa: string;
    if (TECH_IPA[pfx]) {
      pfxIpa = TECH_IPA[pfx];
    } else if (
      pfx.length === 1 ||
      (pfx.length <= 3 && (SPELL_ACRONYMS.has(pfx) || !/[AEIOU]/.test(pfx)))
    ) {
      pfxIpa = joinCompactEn([...pfx].map((c) => EN_LETTERS[c]));
    } else {
      pfxIpa = this.enWordIpa(pfx.toLowerCase()).trim();
    }
    return `${pfxIpa} ${numIpa}`.trim();
  }

  private enSentenceIpa(text: string): string {
    const tokens = text.match(/[A-Za-z0-9'’-]+|[,.\?!;:\(\)“”"-]/g) ?? [];
    const parts: string[] = [];
    for (const tok of tokens) {
      if (/^[,.\?!;:\(\)“”"-]$/.test(tok)) {
        if (parts.length > 0 && parts[parts.length - 1] === " ") parts.pop();
        parts.push(tok);
      } else {
        const up = tok.toUpperCase();
        const mAlnum = tok.match(ALNUM_SPLIT_RE);
        let ipa: string;
        if (TECH_IPA[up]) ipa = TECH_IPA[up];
        else if (mAlnum) ipa = this.alnumIpa(mAlnum[1].toUpperCase(), mAlnum[2]);
        else if (isLetterAcronym(tok)) ipa = joinCompactEn([...tok].map((c) => EN_LETTERS[c]));
        else ipa = this.enWordIpa(tok);
        if (parts.length > 0 && parts[parts.length - 1] !== " ") parts.push(" ");
        parts.push(ipa);
      }
    }
    return parts.join("").replace(/\s+([,.?!;:])/g, "$1").replace(/\s+/g, " ").trim();
  }

  private segmentZh(clause: string): string[] {
    if (this.zhSegmenter) {
      const words: string[] = [];
      for (const seg of this.zhSegmenter.segment(clause)) {
        if (seg.segment.trim()) words.push(seg.segment);
      }
      return words;
    }
    return [...clause].filter((c) => c.trim());
  }

  private zhSandhiTokens(text: string): Array<[string, string]> {
    const clauses = text.split(/([，。？！、；：（）《》,.?!;:])/);
    const units: Array<[string, string]> = [];
    for (const rawClause of clauses) {
      const clause = rawClause.trim();
      if (!clause) continue;
      if (!CJK_RE.test(clause)) {
        const p = mapPunct(clause).trim();
        if (p) units.push([p, p]);
        continue;
      }
      const cleanClause = clause.replace(/\s+/g, "");
      const pyArr = pinyin(cleanClause, { toneType: "num", type: "array", nonZh: "consecutive" });
      const charPy: Array<string | null> = [];
      let pi = 0;
      for (const ch of cleanClause) {
        if (CJK_RE.test(ch)) {
          charPy.push(pyArr[pi] || "");
          pi += 1;
        } else {
          charPy.push(null);
          if (pi < pyArr.length && pyArr[pi] === ch) pi += 1;
        }
      }
      for (const [phrase, pys] of Object.entries(ZH_WORD_TONE_FIX)) {
        let from = 0;
        while ((from = cleanClause.indexOf(phrase, from)) !== -1) {
          for (let k = 0; k < pys.length; k++) charPy[from + k] = pys[k];
          from += phrase.length;
        }
      }
      const words = this.segmentZh(cleanClause);
      const entries: Array<[number, string, string]> = [];
      let charIdx = 0;
      for (let wi = 0; wi < words.length; wi++) {
        const w = words[wi];
        const wChars = [...w];
        const startIdx = charIdx;
        charIdx += wChars.length;
        if (!CJK_RE.test(w)) {
          entries.push([wi, w, mapPunct(w)]);
          continue;
        }
        const pairs: Array<[string, string]> = wChars.map((ch, k) => {
          const py = charPy[startIdx + k] || pinyin(ch, { toneType: "num" });
          return [ch, this.pyToIpa(py)];
        });
        if (NEUTRAL_SECOND.has(w) && pairs.length === 2) {
          pairs[1][1] = setTone(pairs[1][1], "");
        }
        for (const [ch, ph] of pairs) entries.push([wi, ch, ph]);
      }

      const n = entries.length;
      for (let i = 0; i < n - 1; i++) {
        if (entries[i][1] === "不" && charTone(entries[i + 1][2]) === "↘") {
          entries[i][2] = setTone(entries[i][2], "↗");
        }
      }
      for (let i = 0; i < n - 1; i++) {
        if (entries[i][1] === "一") {
          const w = words[entries[i][0]];
          if (YI_KEEP_FIRST.has(w)) continue;
          const nxtT = charTone(entries[i + 1][2]);
          if (nxtT === "↘") entries[i][2] = setTone(entries[i][2], "↗");
          else if (nxtT === "→" || nxtT === "↗" || nxtT === "↓") {
            entries[i][2] = setTone(entries[i][2], "↘");
          }
        }
      }
      let i = 0;
      while (i < n) {
        if (charTone(entries[i][2]) !== "↓") {
          i += 1;
          continue;
        }
        let j = i;
        while (j < n && charTone(entries[j][2]) === "↓") j += 1;
        const runLen = j - i;
        if (runLen === 2) {
          entries[i][2] = setTone(entries[i][2], "↗");
        } else if (runLen >= 3) {
          for (let k = i; k < j - 1; k++) {
            if (runLen === 3 && k === i && entries[i][0] !== entries[i + 1][0] && entries[i + 1][0] === entries[i + 2][0]) {
              continue;
            }
            if (
              runLen >= 4 && k > i && k + 2 < j &&
              entries[k][0] !== entries[k + 1][0] &&
              entries[k][0] === entries[k - 1][0] &&
              entries[k + 1][0] === entries[k + 2][0]
            ) {
              continue;
            }
            entries[k][2] = setTone(entries[k][2], "↗");
          }
        }
        i = j;
      }
      for (const [, ch, ph] of entries) units.push([ch, ph]);
    }
    return units;
  }

  /** Converts Chinese, English, or code-switching text into Chotu-TTS v0.3 IPA. */
  phonemes(rawText: string): string {
    const text = normalizeZhNumbers(rawText.trim().replace(/\s+/g, " "));
    if (!text) return "";
    if (!CJK_RE.test(text)) return this.enSentenceIpa(text);

    const units: Array<[string, string]> = [];
    let pos = 0;
    LATIN_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = LATIN_RE.exec(text)) !== null) {
      if (m.index > pos) units.push(...this.zhSandhiTokens(text.slice(pos, m.index)));
      let span = m[0];
      let tail = "";
      while (span && (span.endsWith(".") || span.endsWith("-"))) {
        tail = span.slice(-1) + tail;
        span = span.slice(0, -1);
      }
      for (const tok of span.split(/\s+/).filter(Boolean)) {
        const up = tok.toUpperCase();
        const mAlnum = tok.match(ALNUM_SPLIT_RE);
        let ipa: string;
        if (TECH_IPA[up]) ipa = TECH_IPA[up];
        else if (mAlnum) ipa = this.alnumIpa(mAlnum[1].toUpperCase(), mAlnum[2]);
        else if (isLetterAcronym(tok)) ipa = joinCompactEn([...tok].map((c) => EN_LETTERS[c]));
        else ipa = this.enWordIpa(tok);
        units.push([tok, ipa]);
      }
      if (tail) {
        const p = tail.replaceAll("-", " ").trim();
        if (p) units.push([p, p]);
      }
      pos = m.index + m[0].length;
    }
    if (pos < text.length) units.push(...this.zhSandhiTokens(text.slice(pos)));

    const parts: string[] = [];
    for (let idx = 0; idx < units.length; idx++) {
      const [surf, ipa] = units[idx];
      if (/^[,.\?!;:]$/.test(surf)) {
        parts.push(surf);
      } else {
        if (parts.length > 0 && !parts[parts.length - 1].endsWith(" ") && !/^[,.\?!;:]$/.test(parts[parts.length - 1])) {
          const prevLat = /[A-Za-z]/.test(units[idx - 1][0]);
          const curLat = /[A-Za-z]/.test(surf);
          if (prevLat || curLat) parts.push(" ");
        }
        parts.push(ipa);
      }
    }
    return mapPunct(parts.join(""))
      .replace(/\s+([,.?!;:])/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
  }

  /** Converts raw text directly into `[0, ...tokenIds, 0]` for `WasmChotuEngine.step`. */
  ids(rawText: string): G2PResult {
    const ipa = this.phonemes(rawText);
    const out = [0];
    for (const ch of ipa) {
      if (Object.prototype.hasOwnProperty.call(this.vocab, ch)) {
        out.push(this.vocab[ch]);
      }
    }
    out.push(0);
    return { ipa, ids: out };
  }
}
