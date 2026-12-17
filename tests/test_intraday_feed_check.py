"""Small feed and bar fixtures. No provider data needed."""

import gzip
import hashlib
import io
import zipfile
from datetime import date

import numpy as np
import pytest

from src.intraday import feed_check as f


def test_half_open_minutes_and_exchange_ties():
    start, m = 10 * f.DAY, f.MINUTE
    # The first and last prints refer to different UTC days on the two clocks.
    fields = [
        (-1, 0, 10, 30),
        (m - 1, m, 11, 50),
        (m, m, 13, 20),
        (m, m, 12, 40),
        (2 * m - 1, 2 * m, 14, 10),
        (f.DAY, f.DAY - 1, 15, 60),
    ]
    text = (
        ",".join(f.TICK)
        + "\n"
        + "".join(
            f"binance,BTCUSDT,{start + ex},{start + rx},{i},buy,{price},1\n" for ex, rx, i, price in fields
        )
    )
    ex, rx, ids, price = f.trades(gzip.compress(text.encode()), "BTCUSDT", start)
    event = f.reconstruct(ex, price, ids)
    local = f.reconstruct(rx, price)
    unit = 10**8
    np.testing.assert_array_equal(event[:2, 1:], np.array([[50] * 4, [40, 40, 10, 10]]) * unit)
    np.testing.assert_array_equal(local[1, 1:], np.array([50, 50, 20, 40]) * unit)
    assert event[:, 0].sum() == 4 and local[:, 0].sum() == 6
    assert event[-1, 0] == 0 and local[-1, 0] == 1


@pytest.mark.parametrize("year, factor", [(2024, 1000), (2025, 1)])
def test_archive_unit_missing_short_flat_and_exact_decimal(year, factor):
    midnight = (date(year, 1, 1) - date(1970, 1, 1)).days * f.DAY
    name = f"ETHUSDT-1m-{year}-01.zip"
    raw = io.BytesIO()

    def row(i, count, short=0):
        start = (midnight + i * f.MINUTE) // factor
        end = start + f.MINUTE // factor - 1 - short
        last = "1.00000001" if count > 1 else "1"
        return f"{start},1,{last},1,{last},{count},{end},{count},{count},0,0,0\n"

    with zipfile.ZipFile(raw, "w") as z:
        z.writestr(name[:-4] + ".csv", row(0, 2) + row(1, 0) + row(3, 1, 1) + row(4, 2))
    reference = f.archive(raw.getvalue(), name, midnight, year)
    np.testing.assert_array_equal(reference[:5, 0], [2, 0, -1, -1, 2])
    observed = f.reconstruct(np.array([0, 1]), np.full(2, 100000000))
    report = f.compare(observed[:5], reference[:5])
    assert report["archive_unavailable"] == 2 and report["archive_zero"] == 1
    assert report["tape_empty"] == 4 and report["both_empty"] == 1
    assert report["price_comparable"] == 1 and report["empty_but_reported"] == 1
    assert report["open_equal"] == 1 and report["close_equal"] == 0
    assert report["count_equal"] == 2 and report["all_equal"] == 0
    assert report["shortfall"] == 2 and report["excess"] == 0


def test_skipped_ids_are_constrained_by_minute_counts_not_just_the_day_total():
    ex = np.array([-1, 0, 1, f.MINUTE, f.MINUTE + 1, 2 * f.MINUTE])
    rx = np.maximum(ex, 0)
    ids = np.array([0, 1, 2, 4, 5, 6])
    good = f.diagnostics(ex, rx, ids, np.array([2, 3, 1]))
    assert good["id_holes"] == good["ids_missing"] == good["holes_crossing_minutes"] == 1
    assert good["rank_tested"] == 5 and good["rank_disagreements"] == 0
    assert good["exchange_before_day"] == 1 and good["crossed_minute"] == 1
    bad = f.diagnostics(ex, rx, ids, np.array([2, 2, 2]))
    assert bad["rank_disagreements"] == 1
    corrupt = f.diagnostics(ex, rx, np.array([0, 1, 2, 4, 2, 6]), np.array([2, 3, 1]))
    assert corrupt["id_duplicates"] == corrupt["id_reversals"] == 1
    assert corrupt["rank_tested"] == 0


def test_check_bytes_before_parsing(tmp_path):
    fpath = tmp_path / "sample"
    fpath.write_bytes(b"first")
    pin = hashlib.sha256(b"first").hexdigest()
    assert f.checked(fpath, pin) == b"first"
    fpath.write_bytes(b"other")
    with pytest.raises(ValueError, match="checksum"):
        f.checked(fpath, pin)
