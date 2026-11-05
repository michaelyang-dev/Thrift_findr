"""Run the experiments listed in a YAML job file one after another (one GPU job at a time).

python scripts/run_queue.py [--jobs configs/final_experiments.yaml] [--only NAME ...] [--dry-run]

Each job is a script invocation plus the files it produces; a job whose outputs all exist is done and
skipped, so the queue can be stopped and restarted at any time (fine-tuning also resumes mid-run from
its last finished epoch). The job file is re-read after every job, so jobs can be appended while the
queue runs. Per-job logs go to outputs/logs/queue/<name>.log and the queue state to
outputs/logs/queue/status.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def load_jobs(path: Path) -> list[dict]:
    jobs = yaml.safe_load(path.read_text())["jobs"]
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate job names in {path}")
    for j in jobs:
        if not j.get("outputs"):
            raise SystemExit(f"job {j['name']} lists no outputs, so the queue could never mark it done")
    return jobs


def is_done(job: dict) -> bool:
    return all((REPO / o).exists() for o in job["outputs"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, default=REPO / "configs" / "final_experiments.yaml")
    parser.add_argument("--only", nargs="*", help="run only these jobs (still skipping finished ones)")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and their state, run nothing")
    args = parser.parse_args()

    log_dir = REPO / "outputs" / "logs" / "queue"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = log_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    failed: set[str] = set()  # failed in this invocation: not retried until the queue is restarted
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}

    def save() -> None:
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(status_path)

    all_jobs = None
    while True:
        try:
            all_jobs = load_jobs(args.jobs)
        except (yaml.YAMLError, KeyError, TypeError, SystemExit) as e:
            if all_jobs is None:
                raise
            # A half-saved or mistyped edit must not end an unattended queue: keep the last good list.
            print(f"[{time.strftime('%H:%M:%S')}] cannot re-read {args.jobs} ({e}); keeping the previous job list",
                  flush=True)
        jobs = [j for j in all_jobs if not args.only or j["name"] in args.only]
        if args.dry_run:
            for j in jobs:
                state = "done" if is_done(j) else status.get(j["name"], {}).get("state", "pending")
                print(f"{state:8s} {j['name']:32s} {' '.join(map(str, j['cmd']))}")
            return
        # Requirements may be satisfied by jobs outside --only, so "done" looks at the whole file.
        done = {j["name"] for j in all_jobs if is_done(j)}
        for j in jobs:
            if j["name"] in done and status.get(j["name"], {}).get("state") != "done":
                status[j["name"]] = {**status.get(j["name"], {}), "state": "done"}
        ready = [j for j in jobs if j["name"] not in done and j["name"] not in failed
                 and all(r in done for r in j.get("requires", []))]
        blocked = [j["name"] for j in jobs if j["name"] not in done and j["name"] not in failed and j not in ready]
        if not ready:
            save()
            print(f"queue finished: {len(done)} done, failed {sorted(failed)}, blocked {blocked}", flush=True)
            return

        job = ready[0]
        log = log_dir / f"{job['name']}.log"
        cmd = [sys.executable, *map(str, job["cmd"])]
        start = time.time()
        status[job["name"]] = {"state": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "cmd": " ".join(cmd[1:]), "log": str(log.relative_to(REPO))}
        save()
        print(f"[{time.strftime('%H:%M:%S')}] start {job['name']}: {' '.join(cmd[1:])}", flush=True)
        with open(log, "a") as fh:
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            fh.flush()
            code = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env)
        minutes = round((time.time() - start) / 60, 1)
        ok = code == 0 and is_done(job)
        status[job["name"]].update(state="done" if ok else "failed", returncode=code, minutes=minutes,
                                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        save()
        print(f"[{time.strftime('%H:%M:%S')}] {'done' if ok else 'FAILED'} {job['name']} "
              f"(exit {code}, {minutes} min)", flush=True)
        if not ok:
            failed.add(job["name"])


if __name__ == "__main__":
    main()
