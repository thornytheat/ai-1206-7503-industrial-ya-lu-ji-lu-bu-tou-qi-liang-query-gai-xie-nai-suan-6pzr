"""Unit tests for cloth_query_parser character and UTF-8 byte offset fidelity."""

from __future__ import annotations

import unittest

from filter_cloth_query.cloth_query_parser import (
    ClothQueryParseError,
    ClothQueryParserService,
    TokenKind,
    parse_cloth_query,
    verify_span_roundtrip,
)


class TestClothQueryParser(unittest.TestCase):
    """Contract and boundary tests for mixed-encoding query tokenization."""

    def test_bom_fullwidth_zerowidth_emoji_offset_roundtrip(self) -> None:
        raw = "\ufeff７５０Ｂ　丙纶\u200b斜纹 250目 18CFM 耐H₂SO₄ 🧪"
        res = parse_cloth_query(raw)
        self.assertTrue(res.bom_stripped)
        self.assertGreaterEqual(res.zero_width_removed, 1)
        self.assertGreater(res.fullwidth_folded, 0)
        self.assertIn("EMOJI_DETECTED", res.anomalies)
        for tok in res.tokens:
            self.assertTrue(
                verify_span_roundtrip(raw, tok),
                f"Span roundtrip failed for {tok.normalized}: {tok.span}",
            )
        norms = [t.normalized for t in res.tokens]
        self.assertIn("750B", norms)
        self.assertIn("丙纶", norms)
        self.assertIn("斜纹", norms)
        self.assertIn("250目", norms)
        self.assertIn("18CFM", norms)

    def test_combining_diacritics_preserve_base_span(self) -> None:
        raw = "PP pe\u0301t 120L/m2/s 🧪 400目"
        res = parse_cloth_query(raw)
        self.assertGreater(res.combining_normalized, 0)
        for tok in res.tokens:
            self.assertTrue(verify_span_roundtrip(raw, tok))
            self.assertEqual(
                raw[tok.span.start_char : tok.span.end_char],
                tok.span.raw_slice,
            )
            utf8_recovered = raw.encode("utf-8")[tok.span.start_byte : tok.span.end_byte].decode("utf-8")
            self.assertEqual(utf8_recovered, tok.span.raw_slice)

    def test_utf8_byte_offsets_across_astral_emoji(self) -> None:
        raw = "🧪⚙️ 621涤纶 75μm"
        res = parse_cloth_query(raw)
        tok_621 = next(t for t in res.tokens if t.normalized == "621")
        # Two 4-byte emojis + variation selector (3 bytes) + space (1 byte) precede '621'
        self.assertGreater(tok_621.span.start_byte, tok_621.span.start_char)
        self.assertTrue(verify_span_roundtrip(raw, tok_621))

    def test_empty_and_control_only_queries(self) -> None:
        empty_res = parse_cloth_query("")
        self.assertEqual(empty_res.status_code, "EMPTY_QUERY")
        self.assertEqual(empty_res.tokens, ())

        ctrl_res = parse_cloth_query("\ufeff\u200b\u200d")
        self.assertEqual(ctrl_res.status_code, "ONLY_CONTROL_CHARS")
        self.assertEqual(ctrl_res.tokens, ())

    def test_strict_empty_raises_structured_error(self) -> None:
        svc = ClothQueryParserService(strict_empty=True)
        with self.assertRaises(ClothQueryParseError) as ctx:
            svc.parse("\u200b\ufeff")
        self.assertEqual(ctx.exception.code, "ONLY_CONTROL_CHARS")

    def test_token_kind_classification_coverage(self) -> None:
        raw = "108 锦纶 单丝 斜纹 150目 52CFM pH1.5 85℃ H2SO4"
        res = parse_cloth_query(raw)
        kinds = {tok.normalized: tok.kind for tok in res.tokens}
        self.assertEqual(kinds["108"], TokenKind.CLOTH_GRADE)
        self.assertEqual(kinds["锦纶"], TokenKind.POLYMER_CODE)
        self.assertEqual(kinds["斜纹"], TokenKind.WEAVE_PATTERN)
        self.assertEqual(kinds["150目"], TokenKind.MESH_SPEC)
        self.assertEqual(kinds["52CFM"], TokenKind.AIRPERM_SPEC)
        self.assertEqual(kinds["PH1.5"], TokenKind.PH_SPEC)
        self.assertEqual(kinds["85°C"], TokenKind.TEMP_SPEC)
        self.assertEqual(kinds["H2SO4"], TokenKind.CHEMICAL_AGENT)
        temp_tok = next(t for t in res.tokens if t.kind == TokenKind.TEMP_SPEC)
        self.assertEqual(temp_tok.span.raw_slice, "85℃")
        self.assertTrue(verify_span_roundtrip(raw, temp_tok))


if __name__ == "__main__":
    unittest.main()
