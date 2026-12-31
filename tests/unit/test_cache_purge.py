"""``eval:cache-purge`` tests: it deletes entries of proxied services from the local file (§5.5)."""

from __future__ import annotations

import contextlib
import math
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.cache import DiskCache, Namespace
from scripts import cache_purge

_MARK = "PURGE-ME-0123456789"


@pytest.fixture(autouse=True)
def _no_log_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The script sets up logging to ``logs/`` under the current directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cache_purge, "setup_logging", lambda **kwargs: None)


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "cache"
    with contextlib.closing(DiskCache(str(directory))) as store:
        store.set_many({"direct": "kept"})
        for layer, epoch in [("ly_a", "e1"), ("ly_a", "e2"), ("ly_b", "e1")]:
            namespace = Namespace("http://p", layer, epoch)
            store.set_many({"k": _MARK + layer}, namespace=namespace, expiries={"k": math.inf})
        store.apply_state("http://p", {"d1": ("ly_a", "e2"), "d2": ("ly_b", "e1")})
    return directory


def _rows(directory: Path, table: str) -> list[tuple[Any, ...]]:
    with contextlib.closing(sqlite3.connect(directory / "inference.sqlite")) as conn:
        return conn.execute(f"SELECT * FROM {table}").fetchall()


def _purge(directory: Path, *action: str) -> int:
    return cache_purge.main(["--dir", str(directory), *action])


def test_list_changes_nothing(cache_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    before = [_rows(cache_dir, t) for t in ("kv", "proxied", "proxy_state")]
    assert _purge(cache_dir, "--list") == 0
    assert [_rows(cache_dir, t) for t in ("kv", "proxied", "proxy_state")] == before
    assert "ly_a" in caplog.text and "ly_b" in caplog.text and _MARK not in caplog.text


def test_list_leaves_an_old_file_as_it_is(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    with contextlib.closing(sqlite3.connect(tmp_path / "inference.sqlite")) as conn, conn:
        conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT NOT NULL) WITHOUT ROWID")
    before = (tmp_path / "inference.sqlite").read_bytes()
    assert _purge(tmp_path, "--list") == 0
    assert (tmp_path / "inference.sqlite").read_bytes() == before
    assert "0 proxied namespace(s)" in caplog.text


def test_layer_deletes_every_epoch_and_its_state_rows(cache_dir: Path) -> None:
    assert _purge(cache_dir, "--layer", "ly_a") == 0
    assert [row[1] for row in _rows(cache_dir, "proxied")] == ["ly_b"]
    assert [row[2] for row in _rows(cache_dir, "proxy_state")] == ["ly_b"]
    assert len(_rows(cache_dir, "kv")) == 1


def test_all_keeps_direct_entries(cache_dir: Path) -> None:
    assert _purge(cache_dir, "--all") == 0
    assert _rows(cache_dir, "proxied") == [] and _rows(cache_dir, "proxy_state") == []
    assert len(_rows(cache_dir, "kv")) == 1


def test_purge_needs_no_network_and_no_key_variables(cache_dir: Path, repo_root: Path) -> None:
    probe = (
        "import socket, sys\n"
        "def refuse(*a, **k): raise AssertionError('network')\n"
        "socket.socket.connect = refuse\n"
        "from scripts import cache_purge\n"
        f"code = cache_purge.main(['--dir', {str(cache_dir)!r}, '--all'])\n"
        "assert not [m for m in sys.modules if m.startswith('benchmark.providers')]\n"
        "sys.exit(code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=Path.cwd(), env={"PYTHONPATH": str(repo_root)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_purged_bytes_are_gone_from_the_file(cache_dir: Path) -> None:
    def _all_bytes() -> bytes:
        return b"".join(path.read_bytes() for path in cache_dir.iterdir())

    # A second connection that has read before the entries are written: it keeps the write-ahead log
    # from being folded in and removed when the writer and the purge close.
    with contextlib.closing(sqlite3.connect(cache_dir / "inference.sqlite")) as idle:
        idle.execute("SELECT COUNT(*) FROM proxied").fetchall()
        with contextlib.closing(DiskCache(str(cache_dir))) as store:
            items = {f"k{i}": _MARK * 20 for i in range(200)}
            store.set_many(
                items,
                namespace=Namespace("http://p", "ly_a", "e2"),
                expiries=dict.fromkeys(items, math.inf),
            )
        assert _MARK.encode() in _all_bytes()
        assert _purge(cache_dir, "--all") == 0
        assert _MARK.encode() not in _all_bytes()


def test_layer_covers_every_proxy_of_the_directory(cache_dir: Path) -> None:
    with contextlib.closing(DiskCache(str(cache_dir))) as store:
        namespace = Namespace("http://second", "ly_a", "e1")
        store.set_many({"k": 1}, namespace=namespace, expiries={"k": math.inf})
    assert _purge(cache_dir, "--layer", "ly_a") == 0
    assert [row[1] for row in _rows(cache_dir, "proxied")] == ["ly_b"]


def test_missing_cache_file_is_exit_1(tmp_path: Path) -> None:
    assert _purge(tmp_path / "nothing", "--all") == 1
    assert not (tmp_path / "nothing").exists()


@pytest.mark.parametrize("action", [(), ("--list", "--all"), ("--all", "--layer", "ly_a")])
def test_exactly_one_action_required(cache_dir: Path, action: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _purge(cache_dir, *action)
    assert excinfo.value.code == 2
