"""Character- and UTF-8-byte-preserving query normalizer and tokenizer for press filter cloth queries."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from .contracts import (
    ClothQueryParseError,
    ParsedClothToken,
    QueryParseResult,
    RawTextSpan,
    TokenKind,
)

ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\ufe0e", "\ufe0f"})

SUB_SUPER_FOLD: dict[str, str] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
}

POLYMER_TOKENS = frozenset({"PP", "PET", "PA", "PTFE", "PVDF", "丙纶", "涤纶", "锦纶", "尼龙", "特氟龙", "聚丙烯", "聚酯"})
WEAVE_TOKENS = frozenset({"斜纹", "缎纹", "平纹", "双层", "TWILL", "SATIN", "PLAIN", "单丝", "复丝", "短纤"})
GRADE_TOKENS = frozenset({"750A", "750B", "750AB", "621", "108", "3927", "4212", "901", "808"})
CHEMICAL_KEYWORDS = ("H2SO4", "HNO3", "HCL", "NAOH", "HF", "王水", "硫酸", "硝酸", "盐酸", "强酸", "强碱", "耐酸", "耐碱")

MESH_RE = re.compile(r"^\d+(?:\.\d+)?目$", re.I)
MICRON_RE = re.compile(r"^\d+(?:\.\d+)?(?:μm|um|微米)$", re.I)
AIRPERM_RE = re.compile(r"^\d+(?:\.\d+)?(?:CFM|L/m2/s|L/m\^2/s|m3/m2/min)$", re.I)
PH_RE = re.compile(r"^pH\d+(?:\.\d+)?$", re.I)
TEMP_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:℃|°C|C)$", re.I)

TOKEN_EXTRACT_RE = re.compile(
    r"(?:"
    r"\d+(?:\.\d+)?(?:L/m2/s|L/m\^2/s|m3/m2/min|CFM|μm|um|微米|目|℃|°C)"
    r"|pH\d+(?:\.\d+)?"
    r"|750AB|750[AB]|621|108|3927|4212|901|808"
    r"|H2SO4|HNO3|HCL|NAOH|PTFE|PVDF|PET|PP|PA"
    r"|[\u4e00-\u9fa5]{2,}"
    r"|[A-Za-z0-9_./-]+"
    r")",
    re.I,
)


def _is_emoji_or_symbol(ch: str) -> bool:
    cp = ord(ch)
    if cp >= 0x1F000:
        return True
    cat = unicodedata.category(ch)
    return cat == "So" and cp not in {0x2103}


def _classify_token(norm_tok: str) -> TokenKind:
    upper = norm_tok.upper()
    if upper in GRADE_TOKENS:
        return TokenKind.CLOTH_GRADE
    if MESH_RE.match(norm_tok):
        return TokenKind.MESH_SPEC
    if MICRON_RE.match(norm_tok):
        return TokenKind.MICRON_SPEC
    if AIRPERM_RE.match(norm_tok):
        return TokenKind.AIRPERM_SPEC
    if PH_RE.match(norm_tok):
        return TokenKind.PH_SPEC
    if TEMP_RE.match(norm_tok):
        return TokenKind.TEMP_SPEC
    if upper in POLYMER_TOKENS or norm_tok in POLYMER_TOKENS:
        return TokenKind.POLYMER_CODE
    if upper in WEAVE_TOKENS or norm_tok in WEAVE_TOKENS:
        return TokenKind.WEAVE_PATTERN
    if any(chem in upper for chem in CHEMICAL_KEYWORDS):
        return TokenKind.CHEMICAL_AGENT
    return TokenKind.TERM


def _split_cjk_compound(chunk: str) -> list[tuple[str, int, int]]:
    """Split glued Chinese specification chunks such as '丙纶斜纹' while keeping local offsets."""
    anchors = ("丙纶", "涤纶", "锦纶", "尼龙", "特氟龙", "聚丙烯", "聚酯", "斜纹", "缎纹", "平纹", "单丝", "复丝", "短纤", "浓硫酸", "强酸", "强碱")
    if len(chunk) <= 2:
        return [(chunk, 0, len(chunk))]
    segments: list[tuple[str, int, int]] = []
    pos = 0
    while pos < len(chunk):
        matched = None
        for word in anchors:
            if chunk.startswith(word, pos):
                matched = word
                break
        if matched is not None:
            segments.append((matched, pos, pos + len(matched)))
            pos += len(matched)
        else:
            next_hit = len(chunk)
            for word in anchors:
                idx = chunk.find(word, pos + 1)
                if idx != -1 and idx < next_hit:
                    next_hit = idx
            segments.append((chunk[pos:next_hit], pos, next_hit))
            pos = next_hit
    return segments


class ClothQueryParserService:
    """Normalizes noisy engineering queries and tracks char/UTF-8 byte offsets."""

    def __init__(self, strict_empty: bool = False) -> None:
        self.strict_empty = strict_empty

    def parse(self, query_text: str) -> QueryParseResult:
        if not isinstance(query_text, str):
            raise ClothQueryParseError("INVALID_TYPE", "query_text must be a string")

        char_to_byte: list[int] = [0]
        running_bytes = 0
        for ch in query_text:
            running_bytes += len(ch.encode("utf-8"))
            char_to_byte.append(running_bytes)

        bom_stripped = query_text.startswith("\ufeff")
        zero_width_removed = 0
        combining_normalized = 0
        fullwidth_folded = 0
        emoji_sep_count = 0
        anomalies: list[str] = []
        if bom_stripped:
            anomalies.append("BOM_STRIPPED")

        cleaned_chars: list[str] = []
        norm_orig_spans: list[tuple[int, int]] = []

        for idx, ch in enumerate(query_text):
            if ch in ZERO_WIDTH_CHARS:
                zero_width_removed += 1
                continue

            cat = unicodedata.category(ch)
            if cat.startswith("M"):
                combining_normalized += 1
                if norm_orig_spans:
                    prev_start, _ = norm_orig_spans[-1]
                    norm_orig_spans[-1] = (prev_start, idx + 1)
                continue

            if _is_emoji_or_symbol(ch):
                emoji_sep_count += 1
                cleaned_chars.append(" ")
                norm_orig_spans.append((idx, idx + 1))
                continue

            if ch == "\u3000":
                fullwidth_folded += 1
                cleaned_chars.append(" ")
                norm_orig_spans.append((idx, idx + 1))
                continue

            code = ord(ch)
            if 0xFF01 <= code <= 0xFF5E:
                fullwidth_folded += 1
                cleaned_chars.append(chr(code - 0xFEE0))
                norm_orig_spans.append((idx, idx + 1))
                continue

            if ch in SUB_SUPER_FOLD:
                cleaned_chars.append(SUB_SUPER_FOLD[ch])
                norm_orig_spans.append((idx, idx + 1))
                continue

            folded = unicodedata.normalize("NFKC", ch)
            if folded != ch:
                combining_normalized += 1
            for fch in folded:
                cleaned_chars.append(fch)
                norm_orig_spans.append((idx, idx + 1))

        if zero_width_removed > 0:
            anomalies.append("ZERO_WIDTH_REMOVED")
        if combining_normalized > 0:
            anomalies.append("COMBINING_NORMALIZED")
        if fullwidth_folded > 0:
            anomalies.append("FULLWIDTH_FOLDED")
        if emoji_sep_count > 0:
            anomalies.append("EMOJI_DETECTED")

        cleaned_text = "".join(cleaned_chars)
        tokens: list[ParsedClothToken] = []

        for match in TOKEN_EXTRACT_RE.finditer(cleaned_text):
            piece = match.group(0)
            m_start, m_end = match.span()
            sub_pieces = (
                _split_cjk_compound(piece)
                if re.fullmatch(r"[\u4e00-\u9fa5]+", piece)
                else [(piece, 0, len(piece))]
            )
            for sub_text, sub_s, sub_e in sub_pieces:
                abs_s = m_start + sub_s
                abs_e = m_start + sub_e
                orig_start = norm_orig_spans[abs_s][0]
                orig_end = norm_orig_spans[abs_e - 1][1]
                byte_start = char_to_byte[orig_start]
                byte_end = char_to_byte[orig_end]
                raw_slice = query_text[orig_start:orig_end]
                flags: list[str] = []
                if raw_slice != sub_text:
                    flags.append("NORMALIZED_FROM_RAW")
                if byte_end - byte_start != orig_end - orig_start:
                    flags.append("MULTIBYTE_SPAN")
                span = RawTextSpan(
                    start_char=orig_start,
                    end_char=orig_end,
                    start_byte=byte_start,
                    end_byte=byte_end,
                    raw_slice=raw_slice,
                )
                tokens.append(
                    ParsedClothToken(
                        normalized=sub_text.upper() if sub_text.isascii() else sub_text,
                        raw_text=raw_slice,
                        kind=_classify_token(sub_text),
                        span=span,
                        flags=tuple(flags),
                    )
                )

        status_code = "OK"
        if not tokens:
            status_code = "ONLY_CONTROL_CHARS" if query_text else "EMPTY_QUERY"
            anomalies.append(status_code)
            if self.strict_empty:
                raise ClothQueryParseError(status_code, "No extractable cloth tokens found")

        digest = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()[:16]
        return QueryParseResult(
            original_text=query_text,
            cleaned_text=" ".join(cleaned_text.split()),
            tokens=tuple(tokens),
            char_to_byte_map=tuple(char_to_byte),
            anomalies=tuple(dict.fromkeys(anomalies)),
            bom_stripped=bom_stripped,
            zero_width_removed=zero_width_removed,
            combining_normalized=combining_normalized,
            fullwidth_folded=fullwidth_folded,
            digest=digest,
            status_code=status_code,
        )


def parse_cloth_query(query_text: str, strict_empty: bool = False) -> QueryParseResult:
    """Convenience entry point for standalone query parsing."""
    return ClothQueryParserService(strict_empty=strict_empty).parse(query_text)


def verify_span_roundtrip(original_text: str, token: ParsedClothToken) -> bool:
    """Verify exact recovery of raw_slice by both character index and UTF-8 byte offsets."""
    char_slice = original_text[token.span.start_char : token.span.end_char]
    raw_bytes = original_text.encode("utf-8")
    byte_slice = raw_bytes[token.span.start_byte : token.span.end_byte].decode("utf-8")
    return char_slice == token.span.raw_slice and byte_slice == token.span.raw_slice
