"""Exercise PDF comparisons in the isolated paper environment, without application dependencies."""

import io
import unittest

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject, TextStringObject

from .__main__ import compare, render


class TestPaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = render(draft=True)

    def rewrite(self, field=None):
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(self.base)))
        page = writer.pages[0]
        fonts = page["/Resources"]["/Font"]
        embedded = [k for k, ref in fonts.items() if ref.get_object()["/Subtype"] == "/TrueType"]
        first, second = embedded[:2]
        action = page["/Annots"][0].get_object()["/A"]
        if field == "rotation":
            page.rotate(90)
        elif field == "crop":
            page.cropbox.upper_right = (200, 300)
        elif field == "metrics":
            fonts[first]["/Widths"][50] = NumberObject(2)
        elif field == "mapping":
            left, right = fonts.raw_get(first), fonts.raw_get(second)
            fonts[NameObject(first)] = right
            fonts[NameObject(second)] = left
        elif field == "destination":
            action[NameObject("/URI")] = TextStringObject("https://example.org")
        elif field == "action":
            action[NameObject("/S")] = NameObject("/GoTo")
        elif field == "glyphs":
            stream = fonts[second]["/FontDescriptor"]["/FontFile2"]
            data = stream.get_data()
            stream.set_data(data[:-4] + bytes(v ^ 32 for v in data[-4:]))
        elif field == "checkpoint":
            writer.add_metadata({"/Keywords": "stale record"})
        elif field is not None:
            self.fail(f"unknown PDF variant {field}")
        result = io.BytesIO()
        writer.write(result)
        return result.getvalue()

    def test_draft_has_no_release_marker(self):
        keywords = PdfReader(io.BytesIO(self.base)).metadata["/Keywords"]
        self.assertRegex(keywords, r"^VolatilityLab draft [0-9a-f]{64}$")
        self.assertNotIn(b"/Keywords (VolatilityLab record ", self.base)

    def test_equivalent_serialisation(self):
        rewritten = self.rewrite()
        self.assertNotEqual(rewritten, self.base)
        compare(self.base, rewritten)

    def test_appearance_links_and_identity(self):
        for field in (
            "rotation",
            "crop",
            "metrics",
            "mapping",
            "destination",
            "action",
            "glyphs",
            "checkpoint",
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "differ from fresh render"):
                compare(self.base, self.rewrite(field))
