"""Build the two-file reviewer download from the checked-in offline report."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

DOCS = Path(__file__).resolve().parents[1] / "docs"


def package() -> bytes:
    """Use fixed metadata so local paths and timestamps never enter the release."""
    data = BytesIO()
    with ZipFile(data, "w") as bundle:
        for ext in ("html", "pdf"):
            info = ZipInfo(f"VolatilityLab-Study.{ext}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            content = (DOCS / f"industry-study.{ext}").read_bytes()
            bundle.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    return data.getvalue()


if __name__ == "__main__":
    (DOCS / "VolatilityLab-Study.zip").write_bytes(package())
