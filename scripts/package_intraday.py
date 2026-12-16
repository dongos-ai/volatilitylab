"""Build the portable study and, optionally, a static site in a new directory."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NAME = "VolatilityLab-Intraday"
HTML, PAPER, ZIP = NAME + ".html", NAME + ".pdf", NAME + ".zip"


def documents(html: Path, pdf: Path) -> dict[str, bytes]:
    web = html.read_bytes()
    scripts = re.findall(rb"<script>(.*?)</script>", web, re.DOTALL)
    if len(scripts) != 1:
        raise ValueError("expected a single bundled script")
    sha = base64.b64encode(hashlib.sha256(scripts[0]).digest())
    head = json.loads((ROOT / "research/intraday/pilot.json").read_bytes())["head"].encode("ascii")
    if not all(
        mark in web
        for mark in [
            b"script-src 'sha256-" + sha + b"'",
            b"connect-src 'none'",
            b"VolatilityLab-Intraday.pdf",
            b"industry.html",
            b"third-party-licenses",
            head,
        ]
    ):
        raise ValueError("check the build, content policy, pilot head and companion links")
    paper = pdf.read_bytes()
    if not paper.startswith(b"%PDF-") or b"Does a fast reversal predict calmer trading?" not in paper:
        raise ValueError("expected the intraday paper")
    # A common title alone cannot distinguish reports generated at different pilot dates.
    if b"/Keywords (VolatilityLab record " + head + b")" not in paper:
        raise ValueError("paper and explorer must use the same forecast checkpoint")
    return {
        HTML: web,
        PAPER: paper,
        "industry.html": (DOCS / "industry-study.html").read_bytes(),
        "LICENSE.txt": (ROOT / "LICENSE").read_bytes(),
    }


def package(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, payload in files.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def verify(archive: bytes, files: dict[str, bytes]):
    """Check the exact payloads, tolerating different zlib encoders across systems."""
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if z.namelist() != list(files) or z.comment:
            raise ValueError("unexpected study ZIP inventory or metadata")
        # The portable download contains only contiguous ordinary ASCII members.
        # ZipFile alone accepts a self-extracting prefix, a second ZIP and trailing data.
        end = 0
        for info in z.infolist():
            expected = files[info.filename]
            header = info.FileHeader()
            if info.header_offset != end or not archive.startswith(header, end):
                raise ValueError("unexpected data before a study ZIP member")
            start = end + len(header)
            end = start + info.compress_size
            if (
                info.compress_type != zipfile.ZIP_DEFLATED
                or info.flag_bits
                or info.create_system != 3
                or info.external_attr != 0o100644 << 16
                or info.date_time != (1980, 1, 1, 0, 0, 0)
                or info.comment
                or info.extra
                or info.file_size != len(expected)
                or z.read(info) != expected
            ):
                raise ValueError(f"{info.filename} differs from its source or release metadata")
            # A decompressor can stop before the declared end of a member.
            inflate = zlib.decompressobj(-zlib.MAX_WBITS)
            inflate.decompress(archive[start:end], len(expected) + 1)
            if not inflate.eof or inflate.unused_data or inflate.unconsumed_tail:
                raise ValueError("invalid compressed study member")
        directory_size = sum(46 + len(name.encode("ascii")) for name in files)
        # Fixed-size central directory records without comments or extra fields.
        trailer = struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, len(files), len(files), directory_size, end, 0)
        if archive[end + directory_size :] != trailer:
            raise ValueError("unexpected study ZIP trailer or directory")


def site(output: Path, files: dict[str, bytes], archive: bytes, preview: Path):
    payloads = {
        ".nojekyll": b"",
        "index.html": files[HTML],
        "paper.pdf": files[PAPER],
        "industry.html": files["industry.html"],
        "LICENSE.txt": files["LICENSE.txt"],
        "preview.png": preview.read_bytes(),
        ZIP: archive,
    }
    checksums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(payloads.items())
    )
    output.mkdir(exist_ok=False, parents=True)
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    (output / "SHA256SUMS").write_bytes(checksums.encode("ascii"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=ROOT / "artifacts/intraday-study.html")
    p.add_argument("--pdf", type=Path, default=DOCS / "intraday-study.pdf")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, default=ROOT / "artifacts" / ZIP)
    mode.add_argument("--check", type=Path, help="compare an existing ZIP with the build")
    p.add_argument("--site", type=Path, help="optionally stage the public site in a new folder")
    p.add_argument("--preview", type=Path, default=DOCS / "intraday-study.png")
    args = p.parse_args(argv)
    files = documents(args.html, args.pdf)
    archive = args.check.read_bytes() if args.check else package(files)
    verify(archive, files)
    if args.check:
        print("Matched all offline files and release metadata.")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(archive)
        print("Wrote", args.out)
    if args.site:
        site(args.site, files, archive, args.preview)
        print("Staged static files in", args.site)


if __name__ == "__main__":
    main()
