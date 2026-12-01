"""Exercise the real C++ adapter's binary pipes, map geometry and update ages."""

import struct
import os
import subprocess

import numpy as np
import pytest
from robot_mapping import ROOT, fastdem_binary

try:
    EXE = fastdem_binary(os.environ.get("FASTDEM_EXE"))
except FileNotFoundError:
    EXE = None


def test_adapter_discovery_prefers_cache_and_preserves_existing_builds(tmp_path, monkeypatch):
    import robot_mapping

    monkeypatch.setattr(robot_mapping, "ROOT", tmp_path)
    monkeypatch.delenv("FASTDEM_EXE", raising=False)
    relative = "build-mingw/fastdem_replay.exe" if os.name == "nt" else "build/fastdem_replay"
    repo = tmp_path / "robot"
    adapter = repo / "native_stack/tools/heightmap_bench" / os.path.basename(relative)
    adapter.parent.mkdir(parents=True)
    adapter.touch()
    monkeypatch.setenv("KAIVURI_REPO", str(repo))
    assert fastdem_binary() == adapter.resolve()
    with pytest.raises(FileNotFoundError, match="FastDEM not found"):
        fastdem_binary(repo=tmp_path / "different-checkout")
    legacy = tmp_path / "logs/fastdem" / relative
    cached = tmp_path / ".cache/fastdem" / relative
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert fastdem_binary() == legacy.resolve()
    cached.parent.mkdir(parents=True)
    cached.touch()
    assert fastdem_binary() == cached.resolve()
    assert fastdem_binary(legacy) == legacy.resolve()
    monkeypatch.setenv("FASTDEM_EXE", str(legacy))
    assert fastdem_binary() == legacy.resolve()
    assert fastdem_binary(cached) == cached.resolve()
    # An explicit typo must fail instead of silently selecting a different binary.
    with pytest.raises(FileNotFoundError, match="FastDEM not found"):
        fastdem_binary(tmp_path / "missing")


def test_named_checkout_builds_from_pin_without_changing_user_checkout(tmp_path, monkeypatch):
    import mapping_sources

    monkeypatch.delenv("FASTDEM_REPO", raising=False)
    source = tmp_path / "FastDEM"
    (source / "fastdem").mkdir(parents=True)
    project = source / "fastdem/CMakeLists.txt"
    project.write_text("reviewed fork")

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-C", str(source), *args], text=True
        ).strip()

    git("init", "--quiet")
    git("add", ".")
    git("commit", "--quiet", "-m", "pin")
    monkeypatch.setattr(mapping_sources, "FASTDEM_REVISION", git("rev-parse", "HEAD"))
    project.write_text("later commit")
    git("commit", "-qam", "later")
    project.write_text("local work")
    work = tmp_path / "cache"
    prepared = mapping_sources.prepare_fastdem(work, near=tmp_path)
    assert (prepared / "fastdem/CMakeLists.txt").read_text() == "reviewed fork"
    assert project.read_text() == "local work"
    assert mapping_sources.prepare_fastdem(work, near=tmp_path) == prepared
    monkeypatch.setenv("FASTDEM_REPO", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="FastDEM source not found"):
        mapping_sources.prepare_fastdem(work)
    assert mapping_sources.prepare_fastdem(work, source=source) == prepared


@pytest.mark.skipif(EXE is None, reason="Build the pinned FastDEM adapter first")
def test_flat_ground_binary_round_trip_and_persistent_age():
    # Optical +Z points down; the sensor is half a metre above a flat surface.
    x, y = np.meshgrid(np.arange(0.205, 0.606, 0.01), np.arange(-0.195, 0.196, 0.01))
    optical = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.5)))
    pose = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.5]])
    # First update carries one calibrated scan. The second ages the map with zero scans.
    request = (struct.pack("<II", 1, len(optical)) + pose.astype("<f8").tobytes()
               + optical.astype("<f4").tobytes() + struct.pack("<I", 0))
    result = subprocess.run(
        [str(EXE), str(ROOT / "config/heightmaps/fastdem.yaml")],
        input=request,
        capture_output=True,
        timeout=30,
        check=True,
    )
    size = 160 * 160
    response = size * 6
    assert len(result.stdout) == 2 * response, result.stderr.decode(errors="replace")
    first = np.frombuffer(result.stdout, "<f4", size)
    second = np.frombuffer(result.stdout, "<f4", size, response)
    age_first = np.frombuffer(result.stdout, "<u2", size, size * 4)
    age_second = np.frombuffer(result.stdout, "<u2", size, response + size * 4)
    observed = np.isfinite(first)
    assert observed.sum() > 1000
    np.testing.assert_allclose(first[observed], 0, atol=1e-6)
    np.testing.assert_allclose(second, first, equal_nan=True)
    assert np.all(age_first[observed] == 0)
    assert np.all(age_second[observed] == 1)
    assert np.all(age_second[~observed] == 65535)
