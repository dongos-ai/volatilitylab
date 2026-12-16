"""An offline download must use the same contents as the static site and include no local metadata."""

import base64
import hashlib
import io
import json
import zipfile

import pytest

from scripts import package_intraday as pack


def test_fixed_zip_and_staged_site(tmp_path):
    files = {
        pack.HTML: b"portable",
        pack.PAPER: b"paper",
        "industry.html": b"companion",
        "LICENSE.txt": b"rights",
    }
    zip_bytes = pack.package(files)
    assert pack.package(files) == zip_bytes
    pack.verify(zip_bytes, files)
    other = files | {pack.PAPER: b"wrong"}
    with pytest.raises(ValueError, match="differs"):
        pack.verify(zip_bytes, other)
    changed = io.BytesIO(zip_bytes)
    with zipfile.ZipFile(changed, "a") as bundle:
        bundle.writestr("cache/item.csv", b"irrelevant")
    with pytest.raises(ValueError, match="inventory"):
        pack.verify(changed.getvalue(), files)
    folder = tmp_path / "web"
    preview = tmp_path / "preview.png"
    preview.write_bytes(b"image")
    pack.site(folder, files, zip_bytes, preview)
    expected = {
        ".nojekyll": b"",
        "index.html": b"portable",
        "paper.pdf": b"paper",
        pack.ZIP: zip_bytes,
        "preview.png": b"image",
        "industry.html": b"companion",
        "LICENSE.txt": b"rights",
    }
    assert {f.name for f in folder.iterdir()} == set(expected) | {"SHA256SUMS"}
    entries = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    assert len(entries) == len(expected)
    for line in entries:
        sha, name = line.split("  ")
        assert (folder / name).read_bytes() == expected[name]
        assert sha == hashlib.sha256(expected[name]).hexdigest()
    with pytest.raises(FileExistsError):
        pack.site(folder, files, zip_bytes, preview)


@pytest.mark.parametrize("bad", ["prefix", "suffix", "second", "store"])
def test_no_hidden_members_or_unexpected_compression(bad):
    files = {pack.HTML: b"html", pack.PAPER: b"report"}
    archive = pack.package(files)
    stored = io.BytesIO()
    with zipfile.ZipFile(stored, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)
    changed = {
        "prefix": b"not part of the release" + archive,
        "suffix": archive + b"more than just the release",
        "second": archive + archive,
        "store": stored.getvalue(),
    }[bad]
    with pytest.raises(ValueError):
        pack.verify(changed, files)


def test_reject_stale_script_or_wrong_report(tmp_path):
    page = tmp_path / "sample.html"
    page.write_text("<script>invalid()</script>", encoding="utf-8")
    with pytest.raises(ValueError, match="content policy"):
        pack.documents(page, tmp_path / "paper.pdf")


def test_require_paper_from_the_same_publication_checkpoint(tmp_path):
    head = json.loads((pack.ROOT / "research/intraday/pilot.json").read_bytes())["head"]
    script = b"console.log(0)"
    sha = base64.b64encode(hashlib.sha256(script).digest()).decode()
    html = tmp_path / "page.html"
    html.write_text(
        f"""<meta content="script-src 'sha256-{sha}'; connect-src 'none'">
        <script>{script.decode()}</script>VolatilityLab-Intraday.pdf
        industry.html third-party-licenses {head}""",
        encoding="utf-8",
    )
    pdf = tmp_path / "page.pdf"

    # Only exercise the packager's release marker here. The paper job checks actual PDF structure.
    def write(marker):
        pdf.write_bytes(b"%PDF-1.4\n/Title (Does a fast reversal predict calmer trading?)\n" + marker)

    write(b"/Keywords (VolatilityLab record " + b"0" * 64 + b")")
    with pytest.raises(ValueError, match="checkpoint"):
        pack.documents(html, pdf)
    write(b"/Keywords (VolatilityLab draft " + head.encode("ascii") + b")")
    with pytest.raises(ValueError, match="checkpoint"):
        pack.documents(html, pdf)
    write(b"/Keywords (VolatilityLab record " + head.encode("ascii") + b")")
    assert pack.documents(html, pdf)[pack.PAPER] == pdf.read_bytes()
