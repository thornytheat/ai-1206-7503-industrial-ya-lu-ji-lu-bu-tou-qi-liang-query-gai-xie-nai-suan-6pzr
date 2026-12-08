"""Explicit data contracts for industrial filter cloth query tokenization and offset tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TokenKind(str, Enum):
    """Domain classification for tokenized filter cloth specifications."""

    CLOTH_GRADE = "CLOTH_GRADE"
    MESH_SPEC = "MESH_SPEC"
    MICRON_SPEC = "MICRON_SPEC"
    AIRPERM_SPEC = "AIRPERM_SPEC"
    POLYMER_CODE = "POLYMER_CODE"
    WEAVE_PATTERN = "WEAVE_PATTERN"
    CHEMICAL_AGENT = "CHEMICAL_AGENT"
    PH_SPEC = "PH_SPEC"
    TEMP_SPEC = "TEMP_SPEC"
    TERM = "TERM"


class ClothQueryParseError(ValueError):
    """Raised when a query fails strict structural or offset validation."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class RawTextSpan:
    """Exact character and UTF-8 byte offsets in the unnormalized original query string."""

    start_char: int
    end_char: int
    start_byte: int
    end_byte: int
    raw_slice: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_char": self.start_char,
            "end_char": self.end_char,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "raw_slice": self.raw_slice,
        }


@dataclass(frozen=True)
class ParsedClothToken:
    """Normalized cloth query token anchored to its original character and UTF-8 byte span."""

    normalized: str
    raw_text: str
    kind: TokenKind
    span: RawTextSpan
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "normalized": self.normalized,
            "raw_text": self.raw_text,
            "kind": self.kind.value,
            "span": self.span.to_dict(),
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class QueryParseResult:
    """Complete query normalization and tokenization output with offset audit trail."""

    original_text: str
    cleaned_text: str
    tokens: tuple[ParsedClothToken, ...]
    char_to_byte_map: tuple[int, ...]
    anomalies: tuple[str, ...] = ()
    bom_stripped: bool = False
    zero_width_removed: int = 0
    combining_normalized: int = 0
    fullwidth_folded: int = 0
    digest: str = ""
    status_code: str = "OK"
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "original_text": self.original_text,
            "cleaned_text": self.cleaned_text,
            "tokens": [tok.to_dict() for tok in self.tokens],
            "char_to_byte_map_len": len(self.char_to_byte_map),
            "total_utf8_bytes": self.char_to_byte_map[-1] if self.char_to_byte_map else 0,
            "anomalies": list(self.anomalies),
            "bom_stripped": self.bom_stripped,
            "zero_width_removed": self.zero_width_removed,
            "combining_normalized": self.combining_normalized,
            "fullwidth_folded": self.fullwidth_folded,
            "digest": self.digest,
            "status_code": self.status_code,
        }
