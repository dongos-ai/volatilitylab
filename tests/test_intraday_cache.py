"""Cold-cache and integrity tests. No provider connection or archived market bytes."""

import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError

import pytest

from scripts import cache_intraday as cache

DATA = b"archive"
SHA = hashlib.sha256(DATA).hexdigest()


def item(name, folder="intraday"):
    return cache.Item(folder, cache.sources.ARCHIVE + name, SHA, len(DATA))


def response(data=DATA):
    stream = io.BytesIO(data)
    stream.status = 200
    stream.headers = {"Content-Length": str(len(data))}
    return stream


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(cache, "urlopen", blocked)
    monkeypatch.setattr(cache, "build_opener", blocked)


def test_inventory_covers_each_replay_directory_and_skips_unlisted_months():
    primary = list(cache.inventory())
    full = list(cache.inventory(True))
    assert len(primary) == 236 and set(primary) <= set(full)
    assert {i.url for i in primary} == set(cache.sources.months())
    assert len({i.path for i in full}) == len(full) == 2901
    assert Counter(i.folder for i in full) == {
        "intraday": 364,
        "intraday/depth": 128,
        "quotes": 60,
        "universe": 975,
        "replication": 705,
        "constraint": 413,
        "venue": 17,
        "hourly": 239,
    }
    assert all(len(bytes.fromhex(i.sha256)) == 32 for i in full)
    (checksum,) = (i for i in full if i.path.suffix == ".CHECKSUM")
    assert checksum.path.name == cache.influence.TRADES + ".CHECKSUM" and checksum.limit == 512
    assert {i.url for i in full if i.folder == "venue"} == {
        cache.venue_sources.ARCHIVE + name for name in cache.venue_sources.pins()
    }
    _, daily, minutes = cache.universe_sources._manifests()
    expected = {n for n, row in daily.items() if row["sha256"]} | {n for n, sha in minutes.items() if sha}
    assert {i.path.name for i in full if i.folder == "universe"} == expected


def test_offline_by_default_and_one_bad_archive_blocks_all_downloads(tmp_path, monkeypatch, capsys):
    first, last = item("first"), item("last")
    monkeypatch.setattr(cache, "inventory", lambda _: [first, last])
    args = ["--cache", str(tmp_path)]
    assert cache.main(args) == 1 and not list(tmp_path.iterdir())
    path = tmp_path / last.path
    path.parent.mkdir()
    path.write_bytes(b"corrupt")
    assert cache.main([*args, "--download"]) == 1
    assert "Missing 1. Corrupt 1." in capsys.readouterr().out
    assert path.read_bytes() == b"corrupt" and not (tmp_path / first.path).exists()
    assert cache.main(["--cache", str(cache.ROOT / "research" / "bad"), "--download"]) == 1


def test_daily_ranking_must_pass_before_universe_minutes_and_warm_cache_never_fetches(tmp_path, monkeypatch):
    daily = item("ABCUSDT-1d-2022-11.zip", "universe")
    minute = item("ABCUSDT-1m-2022-11.zip", "universe")
    monkeypatch.setattr(cache, "inventory", lambda _: [minute, daily])
    requested = []

    def open_archive(url):
        requested.append(url)
        return response()

    def check(root):
        assert (root / daily.path).read_bytes() == DATA
        raise ValueError("changed ranking")

    monkeypatch.setattr(cache, "open_archive", open_archive)
    monkeypatch.setattr(cache, "check_ranking", check)
    args = ["--cache", str(tmp_path), "--extensions", "--download"]
    assert cache.main(args) == 1 and requested == [daily.url]
    monkeypatch.setattr(cache, "check_ranking", lambda _: None)
    assert cache.main(args) == cache.main(args) == 0
    assert requested == [daily.url, minute.url]


@pytest.mark.parametrize("mode", ["ok", "checksum", "oversize", "race"])
def test_closed_before_hash_link_or_cleanup_and_never_overwrite(tmp_path, monkeypatch, mode):
    target = item("file.zip")
    body = {"checksum": b"revised", "oversize": DATA + b"!"}.get(mode, DATA)
    monkeypatch.setattr(cache, "open_archive", lambda _: response(body))
    writer = None
    original, link, unlink = Path.open, os.link, os.unlink

    def tracked(path, *args, **kwargs):
        nonlocal writer
        handle = original(path, *args, **kwargs)
        if path.name == "part":
            if args[0] == "wb":
                writer = handle
            else:
                assert writer.closed
        return handle

    def publish(src, dest):
        assert writer.closed
        if mode == "race":
            dest.write_bytes(b"concurrent")
        link(src, dest)

    def remove(path, *args, **kwargs):
        if Path(path).name == "part":
            assert writer.closed
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)
    monkeypatch.setattr(os, "link", publish)
    monkeypatch.setattr(os, "unlink", remove)
    if mode == "ok":
        assert cache.fetch(tmp_path, target) == len(DATA)
    else:
        with pytest.raises(ValueError):
            cache.fetch(tmp_path, target)
    final = tmp_path / target.path
    if mode in ("ok", "race"):
        assert final.read_bytes() == (DATA if mode == "ok" else b"concurrent")
    else:
        assert not final.exists()
    assert not any(d.is_dir() for d in final.parent.iterdir())


def test_retry_truncates_partial_download_and_permanent_failure_stops_the_queue(tmp_path, monkeypatch):
    delays = []
    monkeypatch.setattr(cache.time, "sleep", delays.append)
    truncated = response(DATA[:2])
    truncated.headers["Content-Length"] = str(len(DATA))
    replies = iter([truncated, response()])
    monkeypatch.setattr(cache, "open_archive", lambda _: next(replies))
    cache.fetch(tmp_path, item("retry"))
    assert delays == [1]
    attempts = []

    def fail(url):
        attempts.append(url)
        raise HTTPError(url, 403, "private redirect", {}, None)

    monkeypatch.setattr(cache, "open_archive", fail)
    with pytest.raises(ValueError, match="HTTPError") as error:
        cache.retrieve(tmp_path, [item(str(i)) for i in range(50)])
    assert len(attempts) <= 2 and delays == [1] and "private redirect" not in str(error.value)


def test_bybit_cannot_redirect_or_use_a_proxy(monkeypatch):
    def opener(proxy, direct):
        assert proxy.proxies == {}
        direct.redirect_request()

    monkeypatch.setattr(cache, "build_opener", opener)
    with pytest.raises(ValueError, match="Bybit redirect"):
        cache.open_archive(cache.venue_sources.ARCHIVE + "test")
    with pytest.raises(ValueError, match="provider"):
        cache.open_archive("https://invalid.example/archive")


def test_directory_in_place_of_a_file_blocks_retrieval(tmp_path, monkeypatch):
    first, second = item("file.zip"), item("next.zip")
    monkeypatch.setattr(cache, "inventory", lambda _: [first, second])
    (tmp_path / first.path).mkdir(parents=True)
    assert cache.preflight(tmp_path, download=True) == 1
    assert not (tmp_path / second.path).exists()
