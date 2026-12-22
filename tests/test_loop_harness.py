"""The loop's own machinery on a small copy of the repository: no simulator, no GPU."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.kitless

EXPERT = '''RANGES = {"yaw": (-6.0, 6.0)}
DEPTH = 0.045


class DigExpert:
    def randomize(self):
        return RANGES
'''
LOCKED = """soil.py
config/sand.json
dig_expert.py::RANGES
dig_expert.py::DigExpert.randomize
actuator:models/slew/x_mean.npy
"""
# Stands in for dig_test.py and report.py: writes down what it was asked, and makes the results folder.
RUNNER = """import json, sys
from pathlib import Path
if "--out" in sys.argv:
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    out.mkdir(parents=True)
    (out / "argv.json").write_text(json.dumps(sys.argv[1:]))
"""


def git(repo, *words):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *words], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo, valves = tmp_path / "repo", tmp_path / "Isaac-hydraulic-actuator-load-gate"
    for folder in (repo / "loop/tools", repo / "loop/proposals", repo / "training", repo / "config",
                   valves / "actuators", valves / "models/slew"):
        folder.mkdir(parents=True)
    for name in ("check_locked.py", "enqueue.py", "eval.py", "preflight.py", "suites.json"):
        shutil.copy(ROOT / "loop" / name, repo / "loop" / name)
    shutil.copy(ROOT / "actuator_repo.py", repo)
    shutil.copy(ROOT / "training/run_queue.sh", repo / "training")
    task = json.loads((ROOT / "loop/task.json").read_text())
    task["test"]["python"], task["report"] = sys.executable, "training/dig_test.py"
    (repo / "loop/task.json").write_text(json.dumps(task))
    (repo / "loop/takeover.json").write_text("{}\n")
    (repo / "loop/LEDGER.md").write_text("## it000 baseline\n\n## it009 (kept)\n")
    (repo / "loop/tools/probe.py").write_text("")
    (repo / "loop/locked.txt").write_text(LOCKED)
    (repo / "training/dig_test.py").write_text(RUNNER)
    (repo / "dig_expert.py").write_text(EXPERT)
    (repo / "soil.py").write_text("GRAVITY = 9.81\n")
    (repo / "config/sand.json").write_text("{}\n")
    (repo / ".gitignore").write_text("logs/\n__pycache__/\n")
    (valves / "actuators/hydraulic_actuator.py").write_text("")
    (valves / "models/slew/x_mean.npy").write_bytes(b"\x93NUMPY\xff")
    # A computer that is ready, whatever this one is doing.
    with open(repo / "loop/preflight.py", "a") as file:
        file.write("\n\ndef check():\n    return [], json.loads((ROOT / 'busy.json').read_text()) "
                   "if (ROOT / 'busy.json').exists() else []\n")
    text = (repo / "loop/preflight.py").read_text().replace("import shutil\n", "import json\nimport shutil\n", 1)
    (repo / "loop/preflight.py").write_text(text)
    monkeypatch.delenv("HYDRAULIC_ACTUATOR_REPO", raising=False)
    assert run(repo, "loop/check_locked.py", "--record").returncode == 0
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "start")
    return repo


def run(repo, script, *words):
    return subprocess.run([sys.executable, script, *words], cwd=repo, capture_output=True, text=True, timeout=60)


def edit(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_lock_covers_scene_ranges_sim_files_and_valve_models(repo):
    assert run(repo, "loop/check_locked.py").returncode == 0
    edit(repo / "dig_expert.py", "DEPTH = 0.045", "DEPTH = 0.075")
    assert run(repo, "loop/check_locked.py").returncode == 0  # the expert's planning stays open
    edit(repo / "dig_expert.py", "(-6.0, 6.0)", "(0.0, 0.0)")
    (repo / "soil.py").write_text("GRAVITY = 1.0\n")
    (repo.parent / "Isaac-hydraulic-actuator-load-gate/models/slew/x_mean.npy").unlink()
    result = run(repo, "loop/check_locked.py")
    assert result.returncode == 1
    assert {"dig_expert.py::RANGES", "soil.py", "actuator:models/slew/x_mean.npy"} <= set(result.stderr.split())


def test_lock_sees_a_second_definition(repo):
    with open(repo / "dig_expert.py", "a") as file:
        file.write("\nRANGES = {}\n")
    assert "dig_expert.py::RANGES" in run(repo, "loop/check_locked.py").stderr


def test_fixed_suites_refuse_a_seed_and_repeat_runs_other_scenes(repo):
    refused = run(repo, "loop/eval.py", "expert_clean", "it010", "--seed", "901000")
    assert refused.returncode == 2 and "--repeat" in refused.stderr
    assert run(repo, "loop/eval.py", "expert_clean", "it010").returncode == 0
    assert run(repo, "loop/eval.py", "expert_clean", "it010", "--repeat").returncode == 0
    seeds = []
    for name in ("expert_clean", "expert_clean_repeat"):
        argv = json.loads((repo / "logs/loop/results/it010" / name / "argv.json").read_text())
        seeds.append(argv[argv.index("--seed") + 1])
    assert seeds == ["900000", "920000"]


def test_results_are_kept_and_name_their_code(repo):
    assert run(repo, "loop/eval.py", "expert_clean", "it010").returncode == 0
    folder = repo / "logs/loop/results/it010"
    (folder / "expert_clean.log").write_text("the first run")
    assert run(repo, "loop/eval.py", "expert_clean", "it010").returncode == 1
    assert (folder / "expert_clean.log").read_text() == "the first run"
    version = json.loads((folder / "expert_clean.version.json").read_text())
    assert len(version["commit"]) == 40 and not version["uncommitted"]
    edit(repo / "dig_expert.py", "DEPTH = 0.045", "DEPTH = 0.075")  # it007: edited between its two suites
    mixed = run(repo, "loop/eval.py", "expert_long", "it010")
    assert mixed.returncode == 1 and "dig_expert.py" in mixed.stderr
    assert not (folder / "expert_long").exists()


def test_a_busy_computer_stops_the_suite(repo):
    (repo / "busy.json").write_text('["GPU in use: 99 % load"]')
    result = run(repo, "loop/eval.py", "expert_clean", "it010")
    assert result.returncode == 1 and "GPU in use" in result.stderr
    assert not (repo / "logs/loop/results/it010").exists()


def test_next_id_follows_the_ledger_and_the_results(repo):
    assert run(repo, "loop/enqueue.py", "next-id").stdout.strip() == "it010"
    (repo / "logs/loop/results/it012").mkdir(parents=True)
    assert run(repo, "loop/enqueue.py", "next-id").stdout.strip() == "it013"


def test_a_change_is_queued_only_when_reverting_it_keeps_the_ledger(repo):
    edit(repo / "dig_expert.py", "DEPTH = 0.045", "DEPTH = 0.075")
    assert "commit the change first" in run(repo, "loop/enqueue.py", "eval", "expert_clean", "it010").stderr
    edit(repo / "loop/LEDGER.md", "(kept)", "(kept)\n\n## it010 hypothesis")
    git(repo, "commit", "-qam", "both")
    assert "on its own" in run(repo, "loop/enqueue.py", "eval", "expert_clean", "it010").stderr
    git(repo, "reset", "-q", "HEAD~1")
    git(repo, "commit", "-qm", "ledger", "loop/LEDGER.md")
    git(repo, "commit", "-qm", "change", "dig_expert.py")
    queued = run(repo, "loop/enqueue.py", "eval", "expert_clean", "it010", "--repeat")
    assert queued.returncode == 0 and "--wait 12 --repeat" in queued.stdout
    git(repo, "revert", "--no-edit", "HEAD")
    assert "## it010" in (repo / "loop/LEDGER.md").read_text()


def test_queue_goes_on_after_a_restart(repo):
    queue, ran = repo / "logs/queue.txt", repo / "logs/ran.txt"
    queue.parent.mkdir()

    def work():
        return subprocess.run(["bash", str(repo / "training/run_queue.sh"), str(queue)], capture_output=True, text=True,
                              timeout=30)

    queue.write_text(f"a\techo a >> {ran}\nEND")
    assert work().returncode == 0
    with open(queue, "a") as file:
        file.write(f"\nb\techo b >> {ran}\nEND\n")
    assert work().returncode == 0
    assert ran.read_text().split() == ["a", "b"]
    edit(queue, "echo a", "echo c")
    changed = work()
    assert changed.returncode == 1 and "have changed since" in changed.stderr
    assert ran.read_text().split() == ["a", "b"]
