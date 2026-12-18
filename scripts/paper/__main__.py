"""Regenerate the illustrated paper from local public evidence and the web application's font files."""

import argparse
import io
from pathlib import Path

from pypdf import PdfReader

from .evidence import followups
from .layout import ROOT, Book
from .main_study import primary
from .markets import applications
from .record import pilot, reference
from .selection import selection


def render(draft=False):
    if not __debug__:
        raise RuntimeError("paper verification requires Python assertions")
    stream = io.BytesIO()
    book = Book(stream, draft=draft)
    primary(book)
    followups(book)
    selection(book)
    applications(book)
    pilot(book, draft)
    reference(book)
    book.pdf.save()
    stream.seek(0)
    reader = PdfReader(stream)
    if len(reader.pages) != 17 or len(reader.outline) != book.page:
        raise ValueError("incomplete paper or bookmarks")
    transcript = "".join("".join(book.transcript).split())
    actual = "".join("".join(page.extract_text() for page in reader.pages).split())
    if transcript != actual:
        common = next(
            (i for i, (a, b) in enumerate(zip(transcript, actual, strict=False)) if a != b),
            min(len(transcript), len(actual)),
        )
        raise ValueError(
            f"text round-trip mismatch at {common}: {transcript[common : common + 25]!r} / {actual[common : common + 25]!r}"
        )
    print("Free points below the last line on each page:", book.bottoms)
    return stream.getvalue()


def compare(reference, rebuilt):
    """Compression can vary by zlib build. Compare the actual page programs and their text."""

    def font_signature(ref):
        # Page operators name a resource, so swapping two fonts can leave text extraction unchanged.
        face = ref.get_object()
        common = (face["/Subtype"], face["/BaseFont"])
        if face["/Subtype"] == "/Type1":
            return (*common, face["/Encoding"])
        return (
            *common,
            face["/FirstChar"],
            face["/LastChar"],
            tuple(face["/Widths"]),
            face["/ToUnicode"].get_data(),
            face["/FontDescriptor"]["/FontFile2"].get_data(),
        )

    def signature(content):
        doc = PdfReader(io.BytesIO(content), strict=True)
        headings = [(d.title, doc.get_destination_page_number(d)) for d in doc.outline]
        pages = []
        for page in doc.pages:
            links = [
                (a["/Subtype"], tuple(a["/Rect"]), a["/A"]["/S"], a["/A"]["/URI"])
                for ref in page["/Annots"]
                if (a := ref.get_object())
            ]
            fonts = {key: font_signature(ref) for key, ref in page["/Resources"]["/Font"].items()}
            pages.append(
                (
                    tuple(page.mediabox),
                    tuple(page.cropbox),
                    page.rotation,
                    page.user_unit,
                    page.get_contents().get_data(),
                    page.extract_text(),
                    links,
                    fonts,
                )
            )
        return doc.metadata, doc.root_object["/Lang"], headings, pages

    if signature(reference) != signature(rebuilt):
        raise ValueError("document metadata, bookmarks, pages, text, links or fonts differ from fresh render")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out", type=Path, default=ROOT / "artifacts" / "intraday-study.pdf")
    cmd.add_argument("--draft", action="store_true", help="allow unfinished pilot for local layout review")
    cmd.add_argument("--check", type=Path, metavar="PDF", help="compare a fresh rendering without writing")
    args = cmd.parse_args()
    content = render(args.draft)
    if args.check:
        compare(args.check.read_bytes(), content)
        print("Matched all 17 pages, bookmarks and links.")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(content)
        print("Wrote", args.out)
