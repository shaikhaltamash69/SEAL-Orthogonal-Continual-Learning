"""
tools/archive_runs.py

WP1: Classify and archive invalid/obsolete run folders from results/.

Categories
----------
  valid           end_time present AND step count == expected pool size
                  (protocol-aware: v1=19 facts, v2=15 facts).
  aborted         end_time missing OR step count < expected pool size.
  broken_selection dated 20260901 or 20260902 (self-selection always fell back;
                  the planned C3 run from that date was also valid but is
                  superseded by the Oct run).
  smoke           name starts with SMOKE_TEST.

Non-valid runs are moved with `git mv` to results/archive/<category>/ and
MANIFEST.md is updated.

Usage (dry-run, default):
    python tools/archive_runs.py

Usage (apply moves):
    python tools/archive_runs.py --apply

Anything ambiguous is printed but NOT moved -- inspect manually.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ARCHIVE = RESULTS / "archive"
POOL_V1_PATH = ROOT / "data" / "fact_pool_original_19.json"
POOL_V2_PATH = ROOT / "data" / "fact_pool.json"

# Date stamps whose self-generated selection always fell back
BROKEN_SELECTION_DATES = {"20260901", "20260902"}


def get_expected_steps(run_log: dict) -> int:
    """
    Return expected step count based on protocol_version in run_log["config"].
    Protocol 1 (or absent) -> 19 facts
    Protocol 2, 3, or 4 -> 15 facts
    """
    protocol = run_log.get("config", {}).get("protocol_version", 1)
    if protocol in (2, 3, 4):
        with open(POOL_V2_PATH) as f:
            return len(json.load(f))
    else:
        with open(POOL_V1_PATH) as f:
            return len(json.load(f))


def classify_run(run_dir: Path) -> tuple[str, str]:
    """
    Return (category, reason) for a run folder.
    category ∈ {valid, aborted, broken_selection, smoke, ambiguous, skip}
    """
    name = run_dir.name

    # smoke
    if name.startswith("SMOKE_TEST"):
        return "smoke", "Name starts with SMOKE_TEST"

    # broken selection — check date stamp in the folder name
    parts = name.split("_")
    for part in parts:
        if len(part) == 8 and part.isdigit() and part[:6] in {d[:6] for d in BROKEN_SELECTION_DATES}:
            date_part = part
            if date_part in BROKEN_SELECTION_DATES:
                return "broken_selection", f"Dated {date_part}: self-selection always fell back"

    log_path = run_dir / "run_log.json"
    if not log_path.exists():
        # Skip non-run folders (e.g., plasticity probe outputs)
        return "skip", "run_log.json missing (not a run folder)"

    try:
        with open(log_path) as f:
            log = json.load(f)
    except json.JSONDecodeError as e:
        return "ambiguous", f"run_log.json is malformed: {e}"

    # Determine expected step count based on protocol version
    protocol = log.get("config", {}).get("protocol_version", 1)
    expected_steps = get_expected_steps(log)
    
    has_end = "end_time" in log
    n_steps = len(log.get("steps", {}))

    if has_end and n_steps == expected_steps:
        return "valid", f"Complete: {n_steps}/{expected_steps} steps with end_time (protocol {protocol})"
    elif has_end and n_steps != expected_steps:
        return "aborted", f"end_time present but only {n_steps}/{expected_steps} steps (protocol {protocol})"
    else:
        return "aborted", f"No end_time, {n_steps}/{expected_steps} steps (protocol {protocol})"


def git_mv(src: Path, dst: Path, dry_run: bool) -> bool:
    """Run `git mv src dst`. Returns True on success."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "mv", str(src), str(dst)]
    if dry_run:
        print(f"  [DRY-RUN] {' '.join(cmd)}")
        return True
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] git mv failed: {result.stderr.strip()}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="WP1: classify and archive invalid SEAL run folders."
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Actually perform git mv moves. Default is dry-run (prints only).",
    )
    parser.add_argument(
        "--results-dir", default=str(RESULTS),
        help="Path to results/ directory.",
    )
    args = parser.parse_args()
    dry_run = not args.apply
    results_dir = Path(args.results_dir)

    print(f"[Archive] Protocol 1 pool: {POOL_V1_PATH.name} (19 facts)")
    print(f"[Archive] Protocol 2/3/4 pool: {POOL_V2_PATH.name} (15 facts)")
    print(f"[Archive] Dry-run: {dry_run} (pass --apply to move files)")
    print()

    run_dirs = sorted(
        [d for d in results_dir.iterdir() if d.is_dir() and d.name != "archive"],
    )

    categories: dict[str, list[dict]] = {
        "valid": [], "aborted": [], "broken_selection": [], "smoke": [], "ambiguous": [], "skip": [],
    }

    for run_dir in run_dirs:
        cat, reason = classify_run(run_dir)
        categories[cat].append({"run_id": run_dir.name, "reason": reason})

    # Print summary
    for cat in ["valid", "aborted", "broken_selection", "smoke", "ambiguous", "skip"]:
        items = categories[cat]
        print(f"[{cat.upper()}] ({len(items)} runs)")
        for item in items:
            print(f"  {item['run_id']:<50}  {item['reason']}")
        print()

    # Move non-valid runs (skip valid and ambiguous)
    to_move = [
        (cat, item)
        for cat in ["aborted", "broken_selection", "smoke"]
        for item in categories[cat]
    ]

    if not to_move:
        print("[Archive] Nothing to move.")
        return

    manifest_lines: list[str] = []
    moved = 0
    for cat, item in to_move:
        src = results_dir / item["run_id"]
        dst = results_dir / "archive" / cat / item["run_id"]
        if dst.exists():
            print(f"  [SKIP] Already archived: {dst}")
            continue
        ok = git_mv(src, dst, dry_run)
        if ok:
            moved += 1
            manifest_lines.append(
                f"| {item['run_id']} | {cat} | {item['reason']} | "
                f"{datetime.now().strftime('%Y-%m-%d')} |"
            )

    # Update MANIFEST.md
    manifest_path = results_dir / "archive" / "MANIFEST.md"
    if dry_run:
        print(f"\n[DRY-RUN] Would write {len(manifest_lines)} entries to {manifest_path}")
    else:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        existing = ""
        if manifest_path.exists():
            existing = manifest_path.read_text(encoding="utf-8")
        if not existing.strip():
            header = (
                "# Archive Manifest\n\n"
                "Runs moved out of `results/` by `tools/archive_runs.py`.\n\n"
                "| run_id | category | reason | archived_date |\n"
                "|---|---|---|---|\n"
            )
            existing = header
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(existing.rstrip("\n") + "\n")
            for line in manifest_lines:
                f.write(line + "\n")
        print(f"\n[Archive] MANIFEST updated: {manifest_path}")

    action = "Would move" if dry_run else "Moved"
    print(f"\n[Archive] {action} {moved}/{len(to_move)} runs.")
    if dry_run:
        print("[Archive] Re-run with --apply to perform the moves.")
    if categories["ambiguous"]:
        print(f"\n[Archive] WARNING: {len(categories['ambiguous'])} ambiguous run(s) — inspect manually:")
        for item in categories["ambiguous"]:
            print(f"  {item['run_id']}: {item['reason']}")


if __name__ == "__main__":
    main()
