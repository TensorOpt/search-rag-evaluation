"""The entry points' handling of ``--offline`` and of a failed cache state check (§5.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmark import config
from benchmark.common.cache import CacheStateError, DiskCache
from benchmark.runner import ExperimentRunner
from scripts import index as index_script
from scripts import run as run_script
from scripts import sweep as sweep_script
from tests.unit.test_runner import _config, patch_runner_factories

_ENTRY_POINTS = [
    (index_script, []),
    (run_script, []),
    (sweep_script, ["--axis", "rrf_k"]),
    (sweep_script, ["--axis", "bm25_k1_b"]),
]


@pytest.fixture(autouse=True)
def _fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    patch_runner_factories(monkeypatch)
    for script in (index_script, run_script, sweep_script):
        monkeypatch.setattr(script, "load_config", lambda path: _config(variants=[], timestamp="t"))
        monkeypatch.setattr(script, "setup_logging", lambda **kwargs: None)


@pytest.mark.parametrize(("script", "argv"), _ENTRY_POINTS)
def test_cache_state_error_is_exit_1(
    monkeypatch: pytest.MonkeyPatch, script: Any, argv: list[str]
) -> None:
    def _fail(*args: Any, **kwargs: Any) -> None:
        raise CacheStateError("state call failed")

    monkeypatch.setattr(config, "open_cache", _fail)
    assert script.main(argv) == 1


@pytest.mark.parametrize(("script", "argv"), _ENTRY_POINTS)
def test_offline_flag_reaches_the_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: Any, argv: list[str]
) -> None:
    opened: list[bool] = []

    def _open(cache_cfg: Any, services: Any = None, *, offline: bool = False) -> DiskCache:
        opened.append(offline)
        raise CacheStateError("stop here")

    monkeypatch.setattr(config, "open_cache", _open)
    assert script.main([*argv, "--offline"]) == 1
    assert script.main(argv) == 1
    assert opened == [True, False]


@pytest.mark.parametrize("axis", ["rrf_k", "bm25_k1_b"])
def test_a_sweep_opens_the_cache_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, axis: str) -> None:
    opened: list[Any] = []

    def _open(cache_cfg: Any, services: Any = None, *, offline: bool = False) -> DiskCache:
        opened.append(DiskCache(str(tmp_path / "cache")))
        return opened[-1]

    monkeypatch.setattr(config, "open_cache", _open)
    sweep_script.run_sweep(_config(variants=[], timestamp="t"), axis, output_dir=str(tmp_path))
    assert len(opened) == 1


def test_dry_run_makes_no_state_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("--dry-run opened the cache")

    monkeypatch.setattr(config, "open_cache", _boom)
    monkeypatch.setattr(ExperimentRunner, "run", _boom)
    assert run_script.main(["--dry-run", "--offline"]) == 0
