"""Read-only aggregation of attempts, RSI metrics and Slurm allocations."""
import csv
import os
import subprocess
import sys
from pathlib import Path

sys.path.append(os.environ["OPD_REPO"])
from trinity.recipes.rsi_opd.progress import (  # noqa: E402
    COUNTS, active, current_evaluations, evaluations, hf_ready, read, records, weight_identity,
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


def collect(root, group, size, jobs):
    branch = active(root)

    def effective(row):
        return branch.get(row["update"], {}).get("attempt_id") == row["attempt_id"]

    all_episodes = list(records(root / "episodes.jsonl"))
    episodes = [r for r in all_episodes if effective(r)]
    calls = [r for r in records(root / "teacher_calls.jsonl") if r["requested"]]
    used = [r for r in calls if effective(r)]
    started = list(records(root / "started.jsonl"))
    all_updates = list(records(root / "updates.jsonl"))
    points = {}
    shared_splits = []
    index = root / "checkpoints.json"
    exports = read(index) if index.is_file() else {}
    for item in current_evaluations(root / "eval_index.jsonl").values():
        step, split = item["step"], item["split"]
        entry = exports.get(str(step), {})
        hf = item["hf_path"]
        if step and (branch.get(step, {}).get("attempt_id") != item["attempt_id"]
                     or entry.get("attempt_id") != item["attempt_id"] or entry.get("hf_path") != hf
                     or entry.get("step") != step or not hf_ready(Path(hf))):
            continue
        try:
            if weight_identity(hf) != item["weights"]:
                continue
            metrics = read(Path(item["metrics"]))
            if (metrics["total"] != COUNTS[split] or metrics["student"] != hf
                    or metrics["split"] != split or metrics["round"] != 0
                    or not 0 <= metrics["success_rate"] <= 1):
                raise ValueError("inconsistent evaluation")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"Skipping {size} {step} {split}: {exc}", file=sys.stderr)
            continue
        if item["shared"]:
            shared_splits.append(split)
        points[step, split] = metrics["success_rate"]
    rounds = []
    for n in range(4):
        batch = [r for r in episodes if r["round"] == n]
        updates = [v for k, v in branch.items() if (k - 1) // 8 + 1 == n]
        tokens = sum(u["D"] for u in updates)
        body = sum(u["reasoning_tokens"] + u["content_tokens"] for u in updates)
        steps = sum(r["turns"] for r in batch)
        expected = evaluations(8*n) if n else [(0, split) for split in COUNTS]
        missing = [split for k, split in expected if (k, split) not in points]
        rounds.append(dict(
            evaluation_complete=not missing, missing_splits=",".join(missing),
            size=size, seed=42, round=n, step=8*n, attempts=len(batch), updates=len(updates),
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
        size=size, official_attempts=len(episodes), actual_attempts=len(started),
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
        ids = {job for job, op, target, *_ in jobs if op == kind and target == group}
        hours, status = gpu_hours(ids)
        costs[kind + "_gpu_hours"] = hours
        costs[kind + "_gpu_status"] = status
        if hours is None:
            print(f"{size} {kind}: {status}", file=sys.stderr)
    return rounds, costs


def main():
    root = Path(os.environ["OPD_ROOT"])
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    with (Path(os.environ["OPD_LOG"]) / "jobs.tsv").open() as stream:
        jobs = list(csv.reader(stream, delimiter="\t"))
    rounds, costs = [], []
    for group, size in (("alf08", "0.8B"), ("alf4", "4B")):
        directory = root / "kimi-opd/alfworld" / f"qwen3.5-{size}-seed42"
        rows, cost = collect(directory, group, size, jobs)
        rounds.extend(rows)
        costs.append(cost)
    for name, data in (("rounds", rounds), ("costs", costs)):
        with (results / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    print(results)


if __name__ == "__main__":
    main()
