"""zh-TW normalization shared by the parser text layer and the VLM output.

This lived inside the package stage and was reachable only through
``render_vlm_text``, so it never saw MinerU's own text. Live evidence
(2026-08-10, 100-document store): 849 unambiguously simplified characters
reached rag.md across 88 of the 100 documents — 税賦優惠, 脱碳, 生质甲烷,
潔淨氢 — every one of them an OCR glyph out of the parser, not the model.
"""

from __future__ import annotations

import re
from typing import Any

_OPENCC_CONVERTERS: dict[str, Any] = {}


def _get_opencc(profile: str) -> Any:
    if profile not in _OPENCC_CONVERTERS:
        try:
            from opencc import OpenCC

            _OPENCC_CONVERTERS[profile] = OpenCC(profile)
        except Exception:
            _OPENCC_CONVERTERS[profile] = None
    return _OPENCC_CONVERTERS[profile]


# VLM prose written in traditional characters still carries mainland
# vocabulary (圖標/界面/分辨率) — no simplified chars, so the opencc detection
# gate never sees it. Small, unambiguous pairs only; 界面活性劑 (chemistry)
# is spared.
_MAINLAND_VOCAB_FIXES = (
    (re.compile(r"界面(?!活性)"), "介面"),
    (re.compile(r"默認"), "預設"),
    (re.compile(r"圖標"), "圖示"),
    (re.compile(r"分辨率"), "解析度"),
    (re.compile(r"視頻"), "影片"),
    (re.compile(r"軟件"), "軟體"),
    (re.compile(r"硬盤"), "硬碟"),
    (re.compile(r"鼠標"), "滑鼠"),
)

_HAN_RE = re.compile(r"[一-鿿]")

# Hiragana and katakana. 会社/学会/実 are correct Japanese, not simplified
# Chinese; converting a cited Japanese company name to 會社 corrupts it.
_KANA_RE = re.compile(r"[぀-ヿ]")

# Variant glyphs MinerU's OCR emits from the same fonts that produce 税/脱, but
# which opencc leaves untouched, so the conversion below never sees them. They
# are traditional, just not the Taiwan standard form, so nothing downstream
# flags them either.
#
# Live evidence (2026-08-10, 167-document run), counted per line and split by
# whether the line carries kana:
#
#     凈 → 淨   51 occurrences / 30 documents — 51 Chinese,  0 Japanese
#     説 → 說   25 occurrences / 21 documents — 24 Chinese,  1 Japanese
#
# OCR noise rather than the author's spelling: one line carried both forms
# inside a single clause (「說説聽聽就好」), another spelled the same word both
# ways one sentence apart (潔淨能源的投資 … 潔凈能源投資結構), and a third put
# 小説 next to 非小說. The single Japanese-context 説 sits on a line with kana
# (…について解説！), which the guard above already covers.
#
# Deliberately NOT in this table: 経(31) 産(19) 関(14) 戦(11) 対(7). Those run
# the other way — mostly Japanese citations — and, unlike the two above, their
# kana-free occurrences are Japanese too, where the line guard cannot help:
# all three kana-free 経 lines are Japanese bibliography (就農準備資金‧経営開始
# 資金 / 経済産業省商務情報政策局), 関 and 対 have no Chinese-context
# occurrence at all, and two of the four kana-free 戦 lines quote the Japanese
# body name 「區域未來戦略本部」 inside Chinese prose. Adding them would corrupt
# citations to repair prose; the residual mis-spellings are the cheaper error.
# Re-run that Chinese/Japanese split before extending this table.
_NON_TAIWAN_VARIANT_GLYPHS = str.maketrans({"凈": "淨", "説": "說"})


def fix_mainland_vocab(text: str) -> str:
    if not text or not _HAN_RE.search(text):
        return text
    for pattern, replacement in _MAINLAND_VOCAB_FIXES:
        text = pattern.sub(replacement, text)
    return text


# opencc rewrites 台→臺, 布→佈, 占→佔, 干→幹, 了→瞭, 合→閤, 周→週 — but every
# left-hand form is standard zh-TW (台灣, 公布, 占比, 干擾, 展示了, 結合中央,
# 今周刊). They keep the author's spelling even in a line that is otherwise
# simplified: a genuinely simplified 干净 keeps 干, the safer of the two errors.
_ZH_TW_VARIANT_CHARS = frozenset("台布占干了合周")


# Big5 also codes these, as obscure characters of their own. In running text
# they are only ever the simplified form. Left out on purpose, because Taiwan
# writes them: 涂 (surname), 厘 (公厘), 蔘, 覈, 熏, 庄, 淀, 离, 羡, 棱, 鍼.
_SIMPLIFIED_IN_BIG5 = frozenset(
    "万与价优体党厂吨圣复宁岭异忏怀怜惊扰据机极构柜气泞洁洼痒确种网篱肮胜腊蜡苹茧蚕触赶踊适洒"
)


def _taiwan_glyph(char: str) -> bool:
    """Whether Taiwan writes this glyph. Big5 holds 范, 里, 娘 and 雇, which
    opencc calls simplified, and holds no 税, 户, 内 or 质."""
    if char in _SIMPLIFIED_IN_BIG5:
        return False
    try:
        char.encode("big5")
    except UnicodeEncodeError:
        return False
    return True


# One misread glyph in a short table cell (「雇主户籍」) says nothing about its
# neighbours. Simplified prose shows several different ones within a sentence.
_SIMPLIFIED_LINE_GLYPHS = 2


def _line_to_taiwan(line: str) -> str:
    to_tw, to_simplified = _get_opencc("s2tw"), _get_opencc("t2s")
    if to_tw is None or to_simplified is None:
        return line
    converted = to_tw.convert(line)
    if len(converted) != len(line):
        converted = "".join(to_tw.convert(char)[:1] or char for char in line)
    foreign = {
        src
        for src, conv in zip(line, converted, strict=True)
        if src != conv and not _taiwan_glyph(src)
    }
    if not foreign:
        return line
    # Simplified text holds no character that simplifying would change. A line
    # that does is zh-TW with misread glyphs in it.
    simplified = (
        len(foreign) >= _SIMPLIFIED_LINE_GLYPHS and to_simplified.convert(line) == line
    )
    return "".join(
        conv if src in foreign or (simplified and src not in _ZH_TW_VARIANT_CHARS) else src
        for src, conv in zip(line, converted, strict=True)
    )


def to_taiwan_traditional(text: str) -> str:
    """Convert simplified Chinese to zh-TW without touching correct zh-TW.

    Two producers feed this: MinerU's text layer, whose OCR misreads single
    glyphs (稅→税, 脫→脱), and the local VLM, which occasionally ruminates in
    simplified Chinese. Two kinds of character come out changed:

    * a glyph Taiwan does not use (税, 脱, 内, 质) — always;
    * a glyph Taiwan uses for another word (范, 里, 娘, 雇, 后, 面) — only inside a line written in simplified Chinese throughout.

    The second kind used to change whenever any part of the text looked
    simplified to opencc's s2t, and s2t counts 范, 里, 娘 and 雇 themselves as
    simplified. On 41 Taiwanese Word reports that rewrote 485 characters, nearly
    all of them correct as written: surnames, 娘家, 里長, 雇主.

    The price is a simplified fragment made only of glyphs both scripts share
    (「面包」): it stays as it is.

    s2tw, not s2twp: the phrase table rewrites correct zh-TW vocabulary
    (數據→資料, 設備→裝置, 零組件→零元件). Deliberate term localisation stays in
    the small, reviewed ``_MAINLAND_VOCAB_FIXES`` table above.
    """
    if not text or not _HAN_RE.search(text):
        return text
    # Line by line: a bibliography mixes zh-TW prose with Japanese titles, and
    # one simplified paragraph says nothing about the next.
    if "\n" in text:
        return "\n".join(to_taiwan_traditional(line) for line in text.split("\n"))
    if _KANA_RE.search(text):
        return text
    # Past the kana guard this is not Japanese, so 凈/説 are misreadings. opencc
    # maps both to themselves; nothing below would see them.
    return _line_to_taiwan(text.translate(_NON_TAIWAN_VARIANT_GLYPHS))
