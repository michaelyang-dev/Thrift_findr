"""Refresh every generated number, table and figure of the final report after a run finishes, then rebuild the
report, the slides and the webpage (CPU, a few minutes; idempotent).

python scripts/refresh_report.py [--marker PATH] [--no-latex]

Runs, in this order: price_retrieval.py, twin_analysis.py, make_final_assets.py, pose_analysis.py, zero_shot.py --reuse-zero-shot,
make_report_numbers.py, make_slide_figures.py, latexmk on reports/final/final.tex and the slides and speaker notes,
then make_webpage.py and update_readme.py (last: it refuses to write a page that would show a missing number, which must not keep the
report from compiling). Every step runs on the CPU (THRIFTFINDR_DEVICE=cpu), so this can run while the GPU trains. A
failing step is reported (with the tail of its output) and the remaining steps still run; the exit code is 1 if any
step failed. With --marker it writes that file (JSON: the steps, their durations and the macros still missing) only
when every step succeeded: the done marker of a queue job.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
SCRIPTS = [
    ["scripts/price_retrieval.py"],
    ["scripts/twin_analysis.py"],
    ["scripts/make_final_assets.py"],
    ["scripts/pose_analysis.py"],
    ["scripts/zero_shot.py", "--reuse-zero-shot"],
    ["scripts/make_report_numbers.py"],
    ["scripts/make_slide_figures.py"],
]
LAST = [["scripts/make_webpage.py"], ["scripts/update_readme.py"]]
LATEX = [("reports/final", "final.tex"), ("reports/final/slides", "slides.tex"), ("reports/final/slides", "slides_notes.tex")]


def run(cmd: list[str], cwd: Path, env: dict) -> tuple[int, str, float]:
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout, time.time() - t


def missing_macros() -> list[str]:
    """Macros of numbers.tex that are still a bold ?? (results not there yet)."""
    text = (REPO / "reports" / "final" / "numbers.tex").read_text()
    return re.findall(r"\\newcommand\{\\(\w+)\}\{\\textbf\{\?\?\}\}", text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marker", type=Path, help="write this file when every step succeeded")
    parser.add_argument("--no-latex", action="store_true", help="skip compiling the report and the slides")
    args = parser.parse_args(argv)
    env = {**os.environ, "THRIFTFINDR_DEVICE": "cpu"}
    steps = [([PY, *s], REPO, " ".join(s)) for s in SCRIPTS]
    if not args.no_latex:
        steps += [(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex], REPO / d, f"latexmk {d}/{tex}")
                  for d, tex in LATEX]
    steps += [([PY, *s], REPO, " ".join(s)) for s in LAST]
    done, failed = [], []
    for cmd, cwd, name in steps:
        code, out, secs = run(cmd, cwd, env)
        print(f"[{'ok' if code == 0 else 'FAILED'}] {name} ({secs:.0f} s)", flush=True)
        if code != 0:
            print("\n".join(out.splitlines()[-40:]), flush=True)
            failed.append(name)
        done.append({"step": name, "seconds": round(secs, 1), "ok": code == 0})
    missing = missing_macros()
    print(f"{len(missing)} macros still missing" + (f": {', '.join(missing)}" if missing else ""), flush=True)
    if failed:
        print("FAILED steps: " + ", ".join(failed), flush=True)
        return 1
    if args.marker:
        marker = args.marker if args.marker.is_absolute() else REPO / args.marker
        marker.parent.mkdir(parents=True, exist_ok=True)
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(json.dumps({"steps": done, "missing_macros": missing, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
                                  indent=2) + "\n")
        tmp.replace(marker)
        print("wrote", marker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
