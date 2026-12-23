# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools"]
# ///
"""Generate bibr/data/stix_two_math.json: the character of each glyph of STIX Two Math.

Springer's PDFs name the glyphs of their formulas by their numbers in this font
(see ``bibr/ocr/math_font_tables.py``). Download the font of several releases from
https://github.com/stipub/stixfonts (``OTF/STIX2Math.otf`` up to 2.0.2, after that
``fonts/static_otf/STIXTwoMath-Regular.otf``) and run::

    uv run scripts/gen_stix_two_math.py 2.0.0.otf 2.0.2.otf 2.10.otf 2.13.otf

Later releases add glyphs at the end. A number is kept if it stands for the same
character in all the fonts given.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

from fontTools.ttLib import TTFont

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "bibr" / "data" / "stix_two_math.json"


def _replacements(font: TTFont) -> list[tuple[str, str]]:
    """(glyph, glyph drawn instead of it): smaller letters, taller brackets, other shapes."""
    pairs: list[tuple[str, str]] = []
    for lookup in font["GSUB"].table.LookupList.Lookup:
        for table in lookup.SubTable:
            table = getattr(table, "ExtSubTable", table)
            if table.LookupType == 1:
                pairs += table.mapping.items()
            elif table.LookupType == 3:
                pairs += [
                    (old, new) for old, all_new in table.alternates.items() for new in all_new
                ]
    variants = font["MATH"].table.MathVariants
    for coverage, constructions in (
        (variants.VertGlyphCoverage, variants.VertGlyphConstruction),
        (variants.HorizGlyphCoverage, variants.HorizGlyphConstruction),
    ):
        for glyph, construction in zip(coverage.glyphs, constructions, strict=True):
            records = construction.MathGlyphVariantRecord
            pairs += [(glyph, record.VariantGlyph) for record in records]
    return pairs


def characters(path: str) -> dict[int, str]:
    """{glyph number: its character}, a glyph without one having that of the glyph it replaces."""
    font = TTFont(path)
    codes: dict[str, int] = {}
    for code, glyph in font.getBestCmap().items():
        codes[glyph] = min(code, codes.get(glyph, code))
    pairs = _replacements(font)
    while found := {new: codes[old] for old, new in pairs if old in codes and new not in codes}:
        codes.update(found)
    for glyph in font.getGlyphOrder():
        stem = glyph.split(".")[0]
        if glyph not in codes and stem in codes:
            codes[glyph] = codes[stem]
        elif glyph not in codes and (named := re.fullmatch(r"uni([0-9A-F]{4})", stem)):
            codes[glyph] = int(named[1], 16)
    return {
        number: chr(codes[glyph])
        for number, glyph in enumerate(font.getGlyphOrder())
        if glyph in codes and unicodedata.category(chr(codes[glyph])) != "Co"
    }


def main() -> None:
    first, *others = [characters(path) for path in sys.argv[1:]]
    runs: dict[int, str] = {}
    start = 0
    for number, character in sorted(first.items()):
        if any(other.get(number) != character for other in others):
            continue
        if not runs or number != start + len(runs[start]):
            start = number
        runs[start] = runs.get(start, "") + character
    about = "Characters of the glyphs of STIX Two Math. Each key is the number of the first glyph."
    text = json.dumps({"about": about, "glyphs": runs}, indent=1)
    OUTPUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"{sum(map(len, runs.values()))} glyphs in {len(runs)} runs: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
