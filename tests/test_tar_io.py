"""Tests for streaming tar reads, missing members, and local fallback."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

import src.data.tar_io as tar_io
from src.data.tar_io import TarStreamError, for_each_member
from tests.fixtures.make_fixture import build_fixture_tar


def test_reads_only_requested_members(tmp_path: Path) -> None:
    tar_path = tmp_path / "deer.tar"
    names = build_fixture_tar(tar_path)

    collected: dict[str, bytes] = {}
    stats = for_each_member(
        tar_path,
        {names[0], names[2]},
        lambda name, data: collected.__setitem__(name, data),
    )

    assert stats.requested == 2
    assert stats.yielded == 2
    assert stats.missing == []
    assert set(collected) == {names[0], names[2]}
    assert all(payload.startswith(b"\xff\xd8") for payload in collected.values())


def test_reports_missing_members(tmp_path: Path) -> None:
    tar_path = tmp_path / "hare.tar"
    names = build_fixture_tar(tar_path)

    stats = for_each_member(tar_path, {names[1], "hare/does-not-exist.jpg"}, lambda *_: None)

    assert stats.yielded == 1
    assert stats.missing == ["hare/does-not-exist.jpg"]


def test_empty_request_returns_immediately(tmp_path: Path) -> None:
    tar_path = tmp_path / "boar.tar"
    build_fixture_tar(tar_path)

    stats = for_each_member(tar_path, set(), lambda *_: None)

    assert stats.requested == 0
    assert stats.yielded == 0
    assert stats.missing == []


def test_corrupt_tar_raises_without_fallback(tmp_path: Path) -> None:
    bad_tar = tmp_path / "corrupt.tar"
    bad_tar.write_bytes(b"this is not a tar archive")

    with pytest.raises(TarStreamError):
        for_each_member(bad_tar, {"anything.jpg"}, lambda *_: None)


def test_fallback_copies_tar_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tar_path = tmp_path / "wolf.tar"
    names = build_fixture_tar(tar_path)
    fallback_dir = tmp_path / "fallback"

    real_open = tar_io.tarfile.open
    state = {"failed": False}

    def flaky_open(path, *args, **kwargs):
        if not state["failed"] and Path(path) == tar_path:
            state["failed"] = True
            raise tarfile.ReadError("simulated FUSE read error")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(tar_io.tarfile, "open", flaky_open)

    collected: list[str] = []
    stats = for_each_member(
        tar_path,
        set(names),
        lambda name, _data: collected.append(name),
        local_fallback_dir=fallback_dir,
    )

    assert stats.used_local_copy is True
    assert stats.yielded == len(names)
    assert stats.missing == []
    assert sorted(collected) == sorted(names)
    assert (fallback_dir / tar_path.name).is_file()


def test_mid_stream_failure_skips_already_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tar_path = tmp_path / "bear.tar"
    names = build_fixture_tar(tar_path)
    fallback_dir = tmp_path / "fallback"

    real_stream = tar_io._stream_members
    calls = {"count": 0}

    def flaky_stream(path, wanted):
        if calls["count"] == 0:
            calls["count"] += 1

            def generator():
                for name, data in real_stream(path, wanted):
                    yield name, data
                    raise tar_io._TarReadError("simulated mid-stream failure")

            return generator()
        return real_stream(path, wanted)

    monkeypatch.setattr(tar_io, "_stream_members", flaky_stream)

    collected: list[str] = []
    stats = for_each_member(
        tar_path,
        set(names),
        lambda name, _data: collected.append(name),
        local_fallback_dir=fallback_dir,
    )

    assert stats.yielded == len(names)
    assert len(collected) == len(set(collected)) == len(names)
