"""An offline download must use the same contents as the static site and include no local metadata."""

import hashlib
import io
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
