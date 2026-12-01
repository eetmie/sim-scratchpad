"""Locate the robot mapper and prepare the pinned FastDEM fork used by both demo builds."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FASTDEM_URL = "https://github.com/eetmie/FastDEM.git"
FASTDEM_REVISION = "45d8aadbbaab91669bde92771ba1e831d6294518"


def named_checkouts(name, *, near):
    home = Path.home()
    return [
        parent / name for parent in (near, home / "GitHub", home / "Documents/GitHub", home / "Documents")
    ]


def robot_source(path=None, *, near):
    requested = path or os.environ.get("KAIVURI_REPO")
    candidates = [Path(requested).expanduser()] if requested else named_checkouts("kaivuriprokkis", near=near)
    for candidate in candidates:
        if (candidate / "native_stack/tools/heightmap_bench/mapper.py").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Robot mapper not found in {', '.join(map(str, candidates))}. "
        "Clone eetmie/kaivuriprokkis or pass --robot-repo PATH / set KAIVURI_REPO."
    )


def prepare_fastdem(work, source=None, *, near=None):
    """Use exactly the reviewed commit, leaving user checkouts and legacy patched clones untouched."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    target = work / f"FastDEM-{FASTDEM_REVISION[:12]}"
    requested = source or os.environ.get("FASTDEM_REPO")
    if requested:
        source = Path(requested).expanduser().resolve()
        if not (source / "fastdem/CMakeLists.txt").is_file():
            raise FileNotFoundError(
                f"FastDEM source not found in {source}. Set FASTDEM_REPO to the fork checkout."
            )
        if subprocess.run(
            ["git", "-C", str(source), "cat-file", "-e", f"{FASTDEM_REVISION}^{{commit}}"],
            capture_output=True,
        ).returncode:
            raise ValueError(f"{source} does not contain eetmie/FastDEM revision {FASTDEM_REVISION}.")
    if not target.is_dir():
        if not requested:
            source = FASTDEM_URL
            for candidate in named_checkouts("FastDEM", near=near or ROOT.parent):
                if (candidate / "fastdem/CMakeLists.txt").is_file() and subprocess.run(
                    ["git", "-C", str(candidate), "cat-file", "-e", f"{FASTDEM_REVISION}^{{commit}}"],
                    capture_output=True,
                ).returncode == 0:
                    source = candidate
                    break
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            clone = Path(temporary) / "FastDEM"
            subprocess.run(["git", "clone", "--quiet", "--no-checkout", str(source), str(clone)], check=True)
            subprocess.run(
                ["git", "-C", str(clone), "checkout", "--quiet", "--detach", FASTDEM_REVISION], check=True
            )
            try:
                clone.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if (
        head != FASTDEM_REVISION
        or subprocess.run(["git", "-C", str(target), "diff", "--quiet", "HEAD"]).returncode
    ):
        raise ValueError(
            f"Cached FastDEM sources differ from the pin in {target}. Choose a clean --work directory."
        )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare the same FastDEM source tree for the ROS colcon build."
    )
    parser.add_argument("--work", type=Path, default=ROOT / ".cache/fastdem")
    parser.add_argument("--fastdem-repo", type=Path)
    args = parser.parse_args()
    print(prepare_fastdem(args.work, args.fastdem_repo))
