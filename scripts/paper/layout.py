"""Reproducible paper layout in points. All y coordinates measure down from the top."""

from __future__ import annotations

import io
import itertools
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.ttLib import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont as CanvasFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "research" / "intraday"
SOURCE = "https://github.com/dongos-ai/volatilitylab"
RESEARCH = SOURCE + "/tree/main/research/intraday"
WEB = "https://dongos-ai.github.io/volatilitylab/"
INK, BODY, DIM = "#112C36", "#223C46", "#465D68"
TEAL, RUST, BLUE = "#006B66", "#A44316", "#2454A2"
FAINT, PALE, GRID = "#F0F5F6", "#E5F4F1", "#CBD8DC"
PW, PH = A4
L = 48
W = PW - L * 2
R = PW - L
BOTTOM = PH - 59
REG, BOLD, MONO = "Fira", "FiraBold", "Code"


def data(name):
    return json.loads((STUDY / name).read_bytes())


def signed(x, n=3):
    return f"{x:+.{n}f}" if round(x, n) else f"{0:.{n}f}"


def rate(x, n=1):
    return f"{100 * x:.{n}f}%"


def fonts():
    """Read the Latin WOFF faces from the web lockfile. Avoid substituting system fonts."""
    root = ROOT / "web/node_modules/@fontsource"
    for name, family, weight in [(REG, "fira-sans", 400), (BOLD, "fira-sans", 600), (MONO, "fira-code", 400)]:
        path = root / family / "files" / f"{family}-latin-{weight}-normal.woff"
        font = TTFont(path, recalcTimestamp=False)
        font.flavor = None
        stream = io.BytesIO()
        font.save(stream)
        stream.seek(0)
        pdfmetrics.registerFont(CanvasFont(name, stream))
    pdfmetrics.registerFontFamily(REG, normal=REG, bold=BOLD, italic=REG, boldItalic=BOLD)


class Book:
    def __init__(self, stream, draft=False):
        self.draft = draft
        self.transcript = []
        fonts()
        # A stable timestamp for a dated publication, independent of the local build clock.
        os.environ["SOURCE_DATE_EPOCH"] = "1797465600"
        self.pdf = Canvas(stream, pagesize=A4, pageCompression=1, invariant=True, lang="en")
        self.pdf.setTitle("Does a fast reversal predict calmer trading?")
        self.pdf.setAuthor("VolatilityLab")
        self.pdf.setCreator("VolatilityLab 0.4")
        self.pdf.setSubject("Hourly risk forecasts, the influence of a shock and market selection")
        self.page = 0
        self.y = 0
        self.bottoms = []
        self.chapter = ""

    def line(self, x1, y1, x2, y2, color=GRID, weight=0.65, dashed=False):
        c = self.pdf
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
        if dashed:
            c.setDash(2, 2)
        c.line(x1, PH - y1, x2, PH - y2)
        if dashed:
            c.setDash()

    def rect(self, x, top, width, height, color=FAINT):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, PH - top - height, width, height, stroke=0, fill=1)

    def dot(self, x, y, color, radius=2.8):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, PH - y, radius, stroke=0, fill=1)

    def text(self, x, y, text, size=10, color=BODY, font=REG, align="left", limit=None, url=None):
        """Position by the baseline. Fail loudly if a data value outgrows its cell."""
        c = self.pdf
        text = str(text)
        self.transcript.append(text)
        c.setFont(font, size)
        width = c.stringWidth(text, font, size)
        x -= {"left": 0, "right": width, "centre": width / 2}[align]
        if x < L - 0.1 or x + width > R + 0.1 or (limit is not None and width > limit + 0.05):
            raise ValueError(f"page {self.page}, text {text!r} width {width:.1f} at {x:.1f}, limit {limit}")
        cmap = pdfmetrics.getFont(font).face.charWidths
        if any(ord(ch) not in cmap for ch in text):
            raise ValueError(f"missing glyph in {text!r}")
        c.setFillColor(HexColor(color))
        c.drawString(x, PH - y, text)
        if url:
            c.linkURL(url, (x, PH - y - 3, x + width, PH - y + size), relative=0, thickness=0)
            self.line(x, y + 2, x + width, y + 2, color, 0.45)

    def begin(self, label, title, subtitle, *, section="forecasts", cover=False):
        self.page += 1
        self.chapter = section
        key = "p" + str(self.page)
        self.pdf.bookmarkPage(key)
        self.pdf.addOutlineEntry(title.replace("\n", " "), key)
        self.pdf.setLineJoin(1)
        points = [0, -3, 3, -8, 6, -2, 0]
        for i, (a, b) in enumerate(itertools.pairwise(points)):
            self.line(L + i * 3.8, 35 + a, L + (i + 1) * 3.8, 35 + b, TEAL, 1.6)
        self.text(L + 30, 39, "VolatilityLab", 12.8, INK, BOLD)
        self.text(R, 38, "INTRADAY RESEARCH     /     " + label.upper(), 8.55, TEAL, MONO, "right")
        self.line(L, 51, R, 51, INK, 0.9)
        self.y = 69
        if cover:
            self.text(
                L,
                81,
                (
                    "INTERIM DRAFT     /     PILOT IN PROGRESS"
                    if self.draft
                    else "RESEARCH NOTE     /     17 DECEMBER 2026     /     VERSION 0.4"
                ),
                9.1,
                TEAL,
                MONO,
            )
            self.y = 94
        size = 32.5 if cover else 23.7
        self.y = self.block(L, self.y, W, title, size, size * 1.11, INK, BOLD) + 6
        self.y = self.block(L, self.y, W, subtitle, 12.3, 16.2, DIM) + 15

    def end(self):
        bottom = round(BOTTOM - self.y, 1)
        self.bottoms.append(bottom)
        if bottom < -0.05:
            raise ValueError(f"Page {self.page} exceeds text area by {-bottom:.1f} points")
        y = PH - 45
        self.line(L, y, R, y)
        self.text(
            L, y + 18, "Interactive figures", 9, TEAL, REG, url=WEB + "#/intraday?section=" + self.chapter
        )
        self.text(L + 94, y + 18, "Replication files", 9, TEAL, REG, url=RESEARCH)
        self.text(R - 36, y + 18, "VOLATILITYLAB    /    DEC 2026", 8.15, DIM, MONO, "right")
        self.text(R, y + 18, str(self.page).zfill(2), 10.1, INK, BOLD, "right")
        self.pdf.showPage()

    def block(self, x, top, w, text, size=10.7, leading=14.65, color=BODY, font=REG):
        """Paragraph text accepts bold emphasis. All formulae and charts are typeset separately."""
        self.transcript.append(text.replace("<b>", "").replace("</b>", ""))
        style = ParagraphStyle(
            "body",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
            splitLongWords=0,
            spaceBefore=0,
            spaceAfter=0,
        )
        val = escape(text).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")
        val = val.replace("\n", "<br/>")
        for face in (font, BOLD):
            cmap = pdfmetrics.getFont(face).face.charWidths
            if any(ord(ch) not in cmap for ch in text if ch != "\n"):
                raise ValueError(f"unsupported glyph in {text!r}")
        p = Paragraph(val, style)
        _, h = p.wrap(w, PH)
        p.drawOn(self.pdf, x, PH - top - h)
        return top + h

    def para(self, text, *, after=9):
        self.y = self.block(L, self.y, W, text) + after

    def heading(self, text):
        self.text(L, self.y + 14, text, 14.4, INK, BOLD)
        self.y += 21

    def note(self, text, *, after=11):
        self.y = self.block(L, self.y, W, text, 9.1, 12.1, DIM) + after

    def caption(self, text):
        self.text(L, self.y + 9, text, 10.3, TEAL, BOLD)
        self.y += 16

    def aside(self, text):
        y = self.y
        self.y = self.block(L + 13, y + 1, W - 16, text, 10.75, 14.6, INK) + 4
        self.rect(L, y + 1, 2.6, self.y - y - 2, TEAL)
        self.y += 9

    def formula(self, *lines):
        self.rect(L, self.y, W, 15 + len(lines) * 16)
        for i, line in enumerate(lines):
            self.text(L + 13, self.y + 18 + i * 16, line, 9.9, INK, MONO)
        self.y += 25 + 16 * len(lines)

    def table(self, headers, rows, widths, *, highlight=(), height=20, size=9.15):
        if abs(sum(widths) - 1) > 1e-6:
            raise ValueError("column shares must sum to one")
        self.line(L, self.y, R, self.y, INK, 0.8)
        for i, row in enumerate([headers, *rows], -1):
            if i in highlight:
                self.rect(L, self.y, W, height, PALE)
            offset = L
            for j, (text, share) in enumerate(zip(row, widths, strict=True)):
                width = share * W
                face = BOLD if i == -1 or j == 0 else MONO
                fs = size if j > 0 else size + 0.6
                self.text(
                    offset + 6 if not j else offset + width - 6,
                    self.y + height * 0.5 + fs * 0.34,
                    text,
                    fs,
                    INK if i == -1 or i in highlight else BODY,
                    face,
                    "left" if not j else "right",
                    width - 11,
                )
                offset += width
            self.y += height
            self.line(L, self.y, R, self.y, DIM if i == -1 else GRID, 0.65 if i == -1 else 0.5)
        self.y += 8

    def link(self, text, suffix, x=L):
        self.text(
            x, self.y + 10, text, 9.7, TEAL, BOLD, url=SOURCE + "/blob/main/research/intraday/" + suffix
        )
