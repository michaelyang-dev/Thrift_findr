"""scripts/run_queue.py, the unattended experiment queue, run as a subprocess on job files whose commands are
small `python -c` scripts that record that they ran and write their output file.

run_queue.py keeps its logs and status.json in <its repository>/outputs/logs/queue, where the real queue is
running, so each test runs a byte-for-byte copy of the script placed in a temporary repository (REPO then
resolves to tmp_path). Job outputs are absolute paths, which REPO / path leaves unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from thriftfindr import paths

SCRIPT = paths.REPO_ROOT / "scripts" / "run_queue.py"
EXPERIMENTS = paths.REPO_ROOT / "configs" / "final_experiments.yaml"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", paths.REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Queue:
    """A temporary repository with a copy of run_queue.py, a job file and a record of the jobs that ran."""

    def __init__(self, root: Path):
        self.root = root
        (root / "scripts").mkdir()
        shutil.copyfile(SCRIPT, root / "scripts" / "run_queue.py")
        (root / "out").mkdir()
        self.jobs_file = root / "jobs.yaml"
        self.ran_file = root / "ran.txt"
        self.log_dir = root / "outputs" / "logs" / "queue"

    def output(self, name: str) -> Path:
        return self.root / "out" / f"{name}.txt"

    def job(self, name: str, *, writes: bool = True, requires=(), then: str = "") -> dict:
        """Records that it ran, runs the code `then`, then writes its output (unless writes=False)."""
        code = [f"with open({str(self.ran_file)!r}, 'a') as f: f.write({name!r} + '\\n')", then,
                f"open({str(self.output(name))!r}, 'w').write('ok')" if writes else ""]
        job = {"name": name, "cmd": ["-c", "\n".join(c for c in code if c)], "outputs": [str(self.output(name))]}
        return {**job, "requires": list(requires)} if requires else job

    def write(self, *jobs: dict) -> None:
        self.jobs_file.write_text(yaml.safe_dump({"jobs": list(jobs)}, sort_keys=False))

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.root / "scripts" / "run_queue.py"), "--jobs",
                               str(self.jobs_file), *args], capture_output=True, text=True, timeout=120, cwd=self.root)

    def ran(self) -> list[str]:
        return self.ran_file.read_text().split() if self.ran_file.exists() else []

    def status(self) -> dict:
        return json.loads((self.log_dir / "status.json").read_text())

    def states(self) -> dict[str, str]:
        return {name: s["state"] for name, s in self.status().items()}


def listed(stdout: str) -> list[tuple[str, str]]:
    """(state, job) per job of a --dry-run listing (a job's multi-line command spans several lines)."""
    return re.findall(r"^(done|pending|running|failed) +(\S+) ", stdout, flags=re.M)


@pytest.fixture
def queue(tmp_path) -> Queue:
    return Queue(tmp_path)


def test_dry_run_reports_each_state_and_runs_nothing(queue):
    queue.output("finished").write_text("ok")
    queue.write(queue.job("finished"), queue.job("pending"), queue.job("failed_before"),
                queue.job("child", requires=["pending"]))
    queue.log_dir.mkdir(parents=True)
    earlier = {"failed_before": {"state": "failed", "returncode": 1}}
    (queue.log_dir / "status.json").write_text(json.dumps(earlier))

    r = queue.run("--dry-run")
    assert r.returncode == 0, r.stderr
    assert listed(r.stdout) == [("done", "finished"), ("pending", "pending"), ("failed", "failed_before"),
                                ("pending", "child")]
    assert queue.ran() == [] and queue.status() == earlier
    assert list(queue.log_dir.iterdir()) == [queue.log_dir / "status.json"]  # no logs, status untouched
    assert listed(queue.run("--dry-run", "--only", "child").stdout) == [("pending", "child")]


def test_runs_pending_jobs_in_file_order_and_skips_finished_ones(queue):
    queue.output("first").write_text("ok")  # finished in an earlier invocation
    snapshot = queue.root / "out" / "status_while_running.json"
    copy_status = f"import shutil; shutil.copy({str(queue.log_dir / 'status.json')!r}, {str(snapshot)!r})"
    queue.write(queue.job("first"), queue.job("second", requires=["first"], then=copy_status),
                queue.job("third", requires=["second"]), queue.job("fourth"))
    r = queue.run()
    assert r.returncode == 0, r.stderr
    assert queue.ran() == ["second", "third", "fourth"]  # requires: third waits for second, fourth comes last
    assert "queue finished: 4 done, failed [], blocked []" in r.stdout
    assert queue.states() == dict.fromkeys(["first", "second", "third", "fourth"], "done")

    second = queue.status()["second"]
    assert second["returncode"] == 0 and second["log"] == "outputs/logs/queue/second.log"
    assert {"started", "finished", "minutes", "cmd"} <= set(second)
    assert json.loads(snapshot.read_text())["second"]["state"] == "running"  # recorded before the job starts
    assert (queue.log_dir / "second.log").read_text().startswith("\n===== ")

    r = queue.run()  # restarting a finished queue runs nothing again
    assert queue.ran() == ["second", "third", "fourth"] and "queue finished: 4 done" in r.stdout


def test_failed_job_is_not_retried_and_blocks_its_dependents(queue):
    broken = queue.root / "broken"
    broken.write_text("")
    fail_if_broken = (f"import os, sys\nif os.path.exists({str(broken)!r}): "
                      "print('bo' + 'om', file=sys.stderr); sys.exit(3)")  # 'boom' only in the output, not the cmd
    queue.write(queue.job("bad", then=fail_if_broken), queue.job("child", requires=["bad"]),
                queue.job("silent", writes=False),  # exits 0 but never writes its output: failed as well
                queue.job("oom_killed", then="import os, signal; os.kill(os.getpid(), signal.SIGKILL)"),
                queue.job("after"))
    r = queue.run()
    assert r.returncode == 0, r.stderr
    assert queue.ran() == ["bad", "silent", "oom_killed", "after"]  # each failure ran once; the rest went on
    assert "queue finished: 1 done, failed ['bad', 'oom_killed', 'silent'], blocked ['child']" in r.stdout
    st = queue.status()
    assert (st["bad"]["state"], st["bad"]["returncode"]) == ("failed", 3)
    assert (st["silent"]["state"], st["silent"]["returncode"]) == ("failed", 0)
    assert (st["oom_killed"]["state"], st["oom_killed"]["returncode"]) == ("failed", -9)  # killed by a signal
    assert st["after"]["state"] == "done" and "child" not in st
    assert "boom" in (queue.log_dir / "bad.log").read_text()  # stderr goes to the job's log

    broken.unlink()  # fixed: a new invocation retries the failed jobs and unblocks the dependent
    r = queue.run()
    assert queue.ran()[4:] == ["bad", "child", "silent", "oom_killed"]
    assert "queue finished: 3 done, failed ['oom_killed', 'silent'], blocked []" in r.stdout
    assert (queue.log_dir / "bad.log").read_text().count("\n===== ") == 2  # each attempt appends to the log


def test_job_appended_while_the_queue_runs_is_picked_up(queue):
    new_job = queue.job("appended", requires=["first"])
    append = (f"import yaml\np = {str(queue.jobs_file)!r}\njobs = yaml.safe_load(open(p))\n"
              f"jobs['jobs'].append({new_job!r})\nopen(p, 'w').write(yaml.safe_dump(jobs))")
    queue.write(queue.job("first", then=append))
    r = queue.run()
    assert r.returncode == 0, r.stderr
    assert queue.ran() == ["first", "appended"] and queue.states() == {"first": "done", "appended": "done"}
    assert "queue finished: 2 done" in r.stdout


def test_only_runs_the_named_jobs(queue):
    queue.write(queue.job("a"), queue.job("b"), queue.job("c"))
    assert queue.run("--only", "c", "b").returncode == 0
    assert queue.ran() == ["b", "c"]  # in file order


def test_job_files_that_could_never_finish_are_rejected_before_anything_runs(queue):
    ok = queue.job("ok")
    for jobs, message in (([ok, {"name": "x", "cmd": ["-c", "pass"], "outputs": []}], "job x lists no outputs"),
                          ([ok, {"name": "x", "cmd": ["-c", "pass"]}], "job x lists no outputs"),
                          ([ok, queue.job("ok")], "duplicate job names")):
        queue.write(*jobs)
        r = queue.run()
        assert r.returncode == 1 and message in r.stderr
        assert queue.ran() == []


def test_only_runs_a_job_whose_requirement_is_already_done(queue):
    queue.output("train").write_text("ok")
    queue.write(queue.job("train"), queue.job("export", requires=["train"]))
    r = queue.run("--only", "export")
    assert queue.ran() == ["export"], r.stdout


def test_a_malformed_edit_of_the_job_file_does_not_stop_the_queue(queue):
    typo = f"open({str(queue.jobs_file)!r}, 'a').write('- name: [unclosed\\n')"
    queue.write(queue.job("first", then=typo), queue.job("second"))
    r = queue.run()
    assert queue.states()["first"] == "done"  # saved before the file was re-read
    assert queue.ran() == ["first", "second"], r.stderr[-300:]


def test_experiment_file_lists_the_outputs_its_jobs_write(monkeypatch):
    """The real job file (only read): a fine-tuning job's output must be the results file of the run its flags
    name, and its export job must read that run's checkpoint and write its scores. Otherwise the queue marks
    hours of finished training as failed and blocks the export, or never notices a missing export."""
    jobs = load_script("run_queue").load_jobs(EXPERIMENTS)
    finetune_script, configs = load_script("finetune"), []
    monkeypatch.setattr(finetune_script, "train", lambda cfg: configs.append(cfg) or
                        {"best_epoch": 0, "classes": {}, "regress": {}, "test": {}})
    names, runs = {j["name"] for j in jobs}, {}
    for j in jobs:
        cmd = list(map(str, j["cmd"]))
        assert (paths.REPO_ROOT / cmd[0]).is_file() and set(j.get("requires", [])) <= names, j["name"]
        if cmd[0] == "scripts/finetune.py":
            monkeypatch.setattr(sys, "argv", cmd)
            finetune_script.main()  # the script's own argument parsing, with training stubbed out
            cfg = runs[j["name"]] = configs[-1]
            assert j["outputs"] == [f"outputs/results/{cfg.dataset}/finetune_{cfg.run_name}.json"], j["name"]
            assert cfg.batch_size % cfg.grad_accum == 0, j["name"]
    for j in jobs:
        cmd = list(map(str, j["cmd"]))
        if cmd[0] == "scripts/export_predictions.py":
            trained = [runs[r] for r in j.get("requires", []) if r in runs]
            assert len(trained) == 1, f"{j['name']} must require the fine-tuning job that writes its checkpoint"
            cfg = trained[0]
            assert [a for a in cmd if a.endswith(".pt")] == [f"outputs/checkpoints/{cfg.dataset}/{cfg.run_name}.pt"]
            assert j["outputs"] == [f"outputs/scores/{cfg.dataset}/{cfg.run_name}.npz"], j["name"]
    assert runs, "no fine-tuning jobs found"
