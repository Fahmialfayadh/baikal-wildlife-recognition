"""Tests for config loading, env resolution, and deterministic hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.config import DEFAULT_DATA_DIR, ConfigError, config_snapshot, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "preprocess_v1.yaml"


def test_loads_repo_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAIKAL_DATA_DIR", raising=False)

    cfg = load_config(CONFIG_PATH)

    assert len(cfg.config_hash) == 8
    assert cfg.paths.data_dir == DEFAULT_DATA_DIR
    assert cfg.classes[0] == "badger"
    assert cfg.classes[-1] == "wolf"
    assert cfg.geometry.output_size == 384
    assert cfg.geometry.resize_mode.path_a == "letterbox"


def test_env_override_changes_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAIKAL_DATA_DIR", "/tmp/shared-baikal")

    cfg = load_config(CONFIG_PATH)

    assert cfg.paths.data_dir == "/tmp/shared-baikal"


def test_hash_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAIKAL_DATA_DIR", "/tmp/a")
    first = load_config(CONFIG_PATH).config_hash

    monkeypatch.setenv("BAIKAL_DATA_DIR", "/tmp/b")
    second = load_config(CONFIG_PATH).config_hash

    assert first == second


def test_snapshot_contains_hash_and_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAIKAL_DATA_DIR", raising=False)

    snapshot = config_snapshot(load_config(CONFIG_PATH))

    assert snapshot["config_hash"]
    assert snapshot["classes"][0] == "badger"
    assert snapshot["geometry"]["path_a_margin"] == 0.18
    assert snapshot["features"]["sharpness_size"] == 256


def test_missing_config_file_raises() -> None:
    with pytest.raises(ConfigError):
        load_config("/tmp/does-not-exist-preprocess.yaml")
