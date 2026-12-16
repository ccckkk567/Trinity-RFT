"""Read-only aggregation of attempts, RSI metrics and Slurm allocations."""
import csv
import os
import subprocess
import sys
from pathlib import Path

sys.path.append(os.environ["OPD_REPO"])
from trinity.recipes.rsi_opd.progress import (  # noqa: E402
    COUNTS, active, current_evaluations, read, records, weight_identity,
)


def gpu_hours(ids):
    if not ids:
        return None
    result = subprocess.run(
        ["sacct", "-X", "-nP", "-j", ",".join(ids), "-o", "JobIDRaw,ElapsedRaw,State"],
        capture_output=True, text=True,
    )
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        return None
    elapsed = {}
    for item in result.stdout.splitlines():
        job, seconds, state = item.split("|")[:3]
        if job in ids and seconds.isdigit() and state not in ("RUNNING", "PENDING", "COMPLETING"):
            elapsed[job] = int(seconds)
    return sum(elapsed.values()) / 3600 if set(elapsed) == ids else None


def collect(root, group, size, jobs):
    branch = active(root)

    def effective(row):
        return branch.get(row["update"], {}).get("attempt_id") == row["attempt_id"]

    episodes = [r for r in records(root / "episodes.jsonl") if effective(r)]
    calls = [r for r in records(root / "teacher_calls.jsonl") if r["requested"]]
    used = [r for r in calls if effective(r)]
    started = list(records(root / "started.jsonl"))
    all_updates = list(records(root / "updates.jsonl"))
    points = {}
    shared_splits = []
    for item in current_evaluations(root / "eval_index.jsonl").values():
        step, split = item["step"], item["split"]
        if step and branch.get(step, {}).get("attempt_id") != item["attempt_id"]:
            continue
        if weight_identity(item["hf_path"]) != item["weights"]:
            print(f"Stale weights: {size} {step} {split}, skipping", file=sys.stderr)
            continue
        if item["shared"]:
            shared_splits.append(split)
        metrics = read(Path(item["metrics"]))
        if metrics["total"] != COUNTS[split] or metrics["student"] != item["hf_path"]:
            raise ValueError(f"Invalid eval index: {item['metrics']}")
        points[step, split] = metrics["success_rate"]
    rounds = []
    for n in range(4):
        batch = [r for r in episodes if r["round"] == n]
        updates = [v for k, v in branch.items() if (k - 1) // 8 + 1 == n]
        tokens = sum(u["D"] for u in updates)
        body = sum(u["reasoning_tokens"] + u["content_tokens"] for u in updates)
        steps = sum(r["turns"] for r in batch)
        rounds.append(dict(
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
        actual_generated=sum(r["generated"] for r in records(root / "episodes.jsonl")),
        official_generated=sum(r["generated"] for r in episodes),
        official_calls=len(used), actual_calls=len(calls), extra_calls=len(calls)-len(used),
        sessions=",".join(sorted({c["session"] for c in calls if c["session"]})),
        input_tokens=sum(c["input_tokens"] for c in calls),
        suffix_tokens=sum(c["suffix_tokens"] for c in calls),
        cached_tokens=None, billed_usd=None,
        **{kind + "_gpu_hours": gpu_hours({job for job, op, target, *_ in jobs
                                         if op == kind and target == group})
           for kind in ("train", "evaluate")},
    )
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
