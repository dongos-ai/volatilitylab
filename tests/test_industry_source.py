"""The market inputs must be complete, correctly scaled and traceable to one vintage."""

import hashlib
import io
import zipfile
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.industry.source import Study, load_archive, parse_archive, peer_returns

HEADERS = ",NoDur,Durbl,Manuf,Enrgy,HiTec,Telcm,Shops,Hlth ,Utils,Other"
DATA = "19900102,1,-2,3,4,5,6,7,8,9,10\n20241231,0,1,2,3,4,5,6,7,8,9"


def _archive(returns=DATA, other=None, header=HEADERS, extra=False):
    text = (
        f"metadata\n  Average Value Weighted Returns -- Daily\n{header}\n{returns}\n\n"
        f"  Average Equal Weighted Returns -- Daily\n{HEADERS}\n{other or returns}\n\nCopyright"
    )
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("10_Industry_Portfolios_Daily.csv", text)
        if extra:
            z.writestr("unexpected.csv", "")
    raw = stream.getvalue()
    return raw, replace(Study.load(), sha256=hashlib.sha256(raw).hexdigest())


def test_protocol_and_both_tables() -> None:
    p = Study.load()
    assert p.horizons == (5, 20) and len(p.models) == 9 and len(p.members) == 10
    assert p.primary.comparators == ("own", "gjr")
    raw, plan = _archive(other=DATA.replace("-2", "-4"))
    panels = parse_archive(raw, plan)
    assert list(panels) == ["value", "equal"]
    assert list(panels["value"].columns) == list(p.members)
    assert panels["value"].iloc[0, 1] == -0.02
    assert panels["equal"].iloc[0, 1] == -0.04
    assert panels["value"].index[0] == pd.Timestamp("1990-01-02")
    assert panels["value"].columns[7] == "Hlth"


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"returns": DATA.replace("-2", "-99.99")}, "missing"),
        ({"returns": DATA.replace("-2", "-999")}, "missing"),
        ({"returns": DATA.replace("-2", "nan")}, "missing"),
        ({"returns": DATA.replace("-2", "-100")}, "invalid"),
        ({"returns": DATA.replace("19900102", "20241231")}, "dates"),
        ({"returns": "\n".join(reversed(DATA.splitlines()))}, "dates"),
        ({"returns": DATA.replace("19900102", "1990010x")}, "date"),
        ({"returns": DATA.replace(",1,-2", ",1")}, "columns"),
        ({"other": DATA.replace("19900102", "19900103")}, "calendar"),
        ({"header": HEADERS.replace("Manuf", "Fake")}, "industries"),
        ({"extra": True}, "CSV"),
    ],
)
def test_damaged_panel_never_silently_changes_universe(kwargs, reason) -> None:
    raw, plan = _archive(**kwargs)
    with pytest.raises(ValueError, match=reason):
        parse_archive(raw, plan)


def test_integrity_checked_before_parse_or_cache(tmp_path) -> None:
    raw, plan = _archive()
    with pytest.raises(ValueError, match="SHA-256"):
        parse_archive(raw[:-2], plan)
    path = tmp_path / "archive.zip"
    with pytest.raises(FileNotFoundError, match="download"):
        load_archive(plan, path, download=False)
    with (
        patch("src.industry.source.urlopen", return_value=io.BytesIO(b"bad")),
        pytest.raises(ValueError, match="SHA-256"),
    ):
        load_archive(plan, path, download=True)
    assert not path.exists()
    with patch("src.industry.source.urlopen", return_value=io.BytesIO(raw)):
        panels = load_archive(plan, path, download=True)
    assert path.read_bytes() == raw
    with patch("src.industry.source.urlopen", side_effect=AssertionError("offline")):
        pd.testing.assert_frame_equal(load_archive(plan, path, download=False)["value"], panels["value"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_archive(plan, path, download=True)
    assert path.read_bytes() == b"changed"


def test_exclusion_is_exact_and_precedes_log_transform() -> None:
    x = pd.DataFrame({"A": [0.10, -0.10], "B": [0.1, -0.3], "C": [0.3, 0.3]})
    original = peer_returns(x, "A")
    np.testing.assert_allclose(original, np.log1p([0.2, 0.0]))
    x["A"] = 100
    pd.testing.assert_series_equal(original, peer_returns(x, "A"))
    x.loc[1, "B"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        peer_returns(x, "A")
