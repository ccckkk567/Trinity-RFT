"""Read-only aggregation of attempts, RSI metrics and Slurm allocations."""
import csv
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.environ["OPD_REPO"])
from trinity.recipes.rsi_opd.progress import (  # noqa: E402
    COUNTS, ROUNDS, active, cached_point, current_evaluations, evaluation_entry, evaluations,
    read, records, recovery_step, train_complete, weight_identity,
)


def gpu_count(tres):
    counts = dict(field.split("=", 1) for field in tres.split(",") if "=" in field)
    if "gres/gpu" in counts:
        return int(counts["gres/gpu"])
    typed = [int(n) for key, n in counts.items() if key.startswith("gres/gpu:")]
    return sum(typed) if typed else None


def gpu_hours(ids):
    """Charge every allocation once, including prior incarnations of requeued jobs."""
    if not ids:
        return None, "no recorded jobs"
    try:
        result = subprocess.run(
            ["sacct", "-X", "-D", "-n", "-P", "-j", ",".join(sorted(ids)),
             "--format=JobIDRaw,Submit,Start,ElapsedRaw,State,AllocTRES"],
            capture_output=True, text=True,
        )
    except OSError as exc:
        return None, f"sacct unavailable: {exc}"
    if result.returncode:
        return None, f"sacct failed (exit {result.returncode})"
    allocations = {}
    for item in result.stdout.splitlines():
        fields = item.split("|")
        if fields[0] not in ids:  # also excludes .batch, .extern and numbered steps
            continue
        if len(fields) < 6:
            return None, "incomplete sacct fields"
        job, submit, start, seconds, state, tres = fields[:6]
        status = state.split(" ", 1)[0].rstrip("+")
        if status not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                          "OUT_OF_MEMORY", "PREEMPTED", "REQUEUED", "BOOT_FAIL",
                          "DEADLINE", "REVOKED", "SPECIAL_EXIT"}:
            return None, f"unfinished job {job} ({status})"
        if not seconds.isdigit():
            return None, f"unknown elapsed time for {job}"
        try:
            cards = gpu_count(tres) if int(seconds) else 0
        except ValueError:
            cards = None
        if cards is None or cards < 0:
            return None, f"unknown GPU allocation for {job}"
        key = (job, submit, start)
        charge = cards * int(seconds)
        if allocations.setdefault(key, charge) != charge:
            return None, f"conflicting allocations for {job}"
    missing = ids - {key[0] for key in allocations}
    if missing:
        return None, f"missing sacct record for {min(missing)}"
    return sum(allocations.values()) / 3600, "complete"


MATRIX = [(0, split) for split in COUNTS] + evaluations()
COLUMNS = {
    "runs": ("run_id target size student method seed teacher run_dir attempt_count last_attempt_job "
             "active_step recovery_step train_complete eval_points eval_complete").split(),
    "rounds": ("run_id size seed round step hf_path attempt_id evaluation_complete missing_splits "
               "feedback independent_dev test attempts updates won env_steps turns generated body "
               "valid coverage M reasoning_tokens content_tokens reasoning_valid content_valid "
               "first_limit_rate acted_rate repeated_rate format_errors truncated").split(),
    "evaluations": ("run_id step split round method attempt_id hf_path data_source total success_rate "
                    "source_kind job run metrics").split(),
    "costs": ("run_id size official_attempts actual_attempts extra_attempts official_updates "
              "actual_updates extra_updates official_train_tokens actual_train_tokens extra_train_tokens "
              "official_generated actual_generated extra_generated official_calls actual_calls extra_calls "
              "input_tokens official_input_tokens extra_input_tokens suffix_tokens official_suffix_tokens "
              "extra_suffix_tokens sessions cached_tokens billed_usd shared_r0_splits "
              "shared_r0_incremental_gpu_hours train_gpu_hours train_gpu_status "
              "evaluate_gpu_hours evaluate_gpu_status").split(),
}


def evaluation_rows(root, meta, entries):
    current = current_evaluations(root / "eval_index.jsonl")
    for key in current.keys() - set(MATRIX):
        print(f"Ignoring unexpected evaluation {meta['target']} {key}", file=sys.stderr)
    for step, split in MATRIX:
        item = current.get((step, split))
        entry = entries[step]
        if item and entry:
            try:
                identity = weight_identity(entry["hf_path"])
                if cached_point(root, meta, entry, split, item, identity):
                    yield {k: item[k] for k in COLUMNS["evaluations"]}
                    continue
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(f"Cannot verify {meta['target']} {step} {split}: {exc}", file=sys.stderr)
        print(f"Missing or invalid {meta['target']} {step} {split}", file=sys.stderr)


def collect(root, attempts, jobs, tables):
    meta = read(root / "run.json")
    size, group, run_id = meta["size"], meta["target"], meta["run_id"]
    branch = active(root)

    def effective(row):
        return branch.get(row["update"], {}).get("attempt_id") == row["attempt_id"]

    all_episodes = list(records(root / "episodes.jsonl"))
    episodes = [r for r in all_episodes if effective(r)]
    calls = [r for r in records(root / "teacher_calls.jsonl") if r["requested"]]
    used = [r for r in calls if effective(r)]
    started = list(records(root / "started.jsonl"))
    all_updates = list(records(root / "updates.jsonl"))
    index = root / "checkpoints.json"
    exports = read(index) if index.is_file() else {}
    entries = {k: evaluation_entry(root, meta, branch, exports, k) for k in (0, *ROUNDS)}
    rows = list(evaluation_rows(root, meta, entries))
    tables["evaluations"].extend(rows)
    points = {(r["step"], r["split"]): r["success_rate"] for r in rows}
    shared_splits = [r["split"] for r in rows if r["source_kind"] == "shared_r0"]
    rounds = []
    for n in range(4):
        batch = [r for r in episodes if r["round"] == n]
        updates = [v for k, v in branch.items() if (k - 1) // 8 + 1 == n]
        tokens = sum(u["D"] for u in updates)
        body = sum(u["reasoning_tokens"] + u["content_tokens"] for u in updates)
        steps = sum(r["turns"] for r in batch)
        expected = evaluations(8*n) if n else [(0, split) for split in COUNTS]
        missing = [split for k, split in expected if (k, split) not in points]
        entry = entries[8*n] or {}
        rounds.append(dict(
            run_id=run_id, hf_path=entry.get("hf_path"), attempt_id=entry.get("attempt_id"),
            evaluation_complete=not missing, missing_splits=",".join(missing),
            size=size, seed=meta["seed"], round=n, step=8*n, attempts=len(batch), updates=len(updates),
            feedback=points.get((8*n, "dev")), independent_dev=points.get((8*n, "official_dev")),
            test=points.get((8*n, "test")), won=sum(r["won"] for r in batch),
            env_steps=sum(r["env_steps"] for r in batch), turns=steps,
            generated=sum(r["generated"] for r in batch), body=body, valid=tokens,
            coverage=tokens / body if body else None,
            **{k: sum(u[k] for u in updates) for k in (
                "M", "reasoning_tokens", "content_tokens", "reasoning_valid", "content_valid",
            )},
            **{k + "_rate": sum(r[k] for r in batch) / len(batch) if batch else None
               for k in ("first_limit", "acted", "repeated")},
            format_errors=sum(r["issue"] == "format" for r in batch),
            truncated=sum(r["issue"] == "generation_limit" for r in batch),
        ))
    costs = dict(
        run_id=run_id, size=size, official_attempts=len(episodes), actual_attempts=len(started),
        extra_attempts=len(started) - len(episodes), official_updates=len(branch),
        actual_updates=len(all_updates), actual_train_tokens=sum(u["D"] for u in all_updates),
        official_train_tokens=sum(u["D"] for u in branch.values()),
        shared_r0_splits=",".join(sorted(shared_splits)),
        shared_r0_incremental_gpu_hours=0 if shared_splits else None,
        actual_generated=sum(r["generated"] for r in all_episodes),
        official_generated=sum(r["generated"] for r in episodes),
        official_calls=len(used), actual_calls=len(calls), extra_calls=len(calls)-len(used),
        sessions=",".join(sorted({c["session"] for c in calls if c["session"]})),
        cached_tokens=None, billed_usd=None,
    )
    for key in ("input_tokens", "suffix_tokens"):
        costs[key] = sum(c[key] for c in calls)
        costs["official_" + key] = sum(c[key] for c in used)
        costs["extra_" + key] = costs[key] - costs["official_" + key]
    for key in ("updates", "train_tokens", "generated"):
        costs["extra_" + key] = costs["actual_" + key] - costs["official_" + key]
    for kind in ("train", "evaluate"):
        ids = {job for job, op, target, directory, _ in jobs
               if op == kind and target == group
               and os.path.normpath(directory) == os.path.normpath(root)}
        hours, status = gpu_hours(ids)
        costs[kind + "_gpu_hours"] = hours
        costs[kind + "_gpu_status"] = status
        if hours is None:
            print(f"{size} {kind}: {status}", file=sys.stderr)
    tables["costs"].append(costs)
    tables["rounds"].extend(rounds)
    tables["runs"].append(dict(
        run_id=run_id, target=group, size=size, student=meta["student"], method=meta["method"],
        seed=meta["seed"], teacher=meta["model_id"], run_dir=str(root),
        attempt_count=len(attempts), last_attempt_job=attempts[-1]["job"],
        active_step=len(branch), recovery_step=recovery_step(root, branch),
        train_complete=train_complete(root, branch), eval_points=len(points),
        eval_complete=len(points) == len(MATRIX) and all(r["evaluation_complete"] for r in rounds),
    ))


def main():
    results = Path(os.environ["OPD_ROOT"]) / "results"
    results.mkdir(parents=True, exist_ok=True)
    log = Path(os.environ["OPD_LOG"]) / "jobs.tsv"
    jobs = []
    if log.is_file():
        with log.open(encoding="utf8", newline="") as stream:
            jobs = [row for row in csv.reader(stream, delimiter="\t")
                    if len(row) == 5 and all(row) and row[0].isdigit()]
    tables = {name: [] for name in COLUMNS}
    for directory in sorted(set(map(Path, sys.argv[1:]))):
        attempts = list(records(directory / "attempts.jsonl"))
        if attempts:
            collect(directory, attempts, jobs, tables)
    for name, data in tables.items():
        with (results / f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS[name])
            writer.writeheader()
            writer.writerows(data)
    print(results)


if __name__ == "__main__":
    main()
