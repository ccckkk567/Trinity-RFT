"""Attempt lineage, FSDP resume boundaries and external HF handoff."""
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from zipfile import is_zipfile

ROUNDS = (8, 16, 24)
COUNTS = {"dev": 96, "official_dev": 140, "test": 134}


def append(path, record):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    if path.is_file():
        with path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def evaluations(step=None, split=None):
    return [(k, s) for k in ROUNDS for s in COUNTS if (s != "test" or k == 24)
            and step in (None, k) and split in (None, s)]


def active(root):
    """Replay attempts chronologically, discarding only the superseded suffix."""
    by_attempt = defaultdict(list)
    for row in records(root / "updates.jsonl"):
        by_attempt[row["attempt_id"]].append(row)
    branch = {}
    for attempt in records(root / "attempts.jsonl"):
        k = attempt["resume_from_step"]
        branch = {i: v for i, v in branch.items() if i <= k}
        for row in by_attempt[attempt["attempt_id"]]:
            step = row["step"]
            if (step != len(branch) + 1 or row["optimizer_steps"] != 1
                    or row["policy_version"] != step - 1 or row["new_version"] != step):
                raise ValueError(f"Invalid update history at {step}")
            branch[step] = row
    return branch


def actor(root, step):
    return root / f"global_step_{step}" / "actor"


def complete(root, step, update):
    directory = actor(root, step)
    saved = directory / "opd_saved.json"
    if saved.exists() and read(saved).get("attempt_id") != update["attempt_id"]:
        return False
    return all(is_zipfile(directory / f"{part}_world_size_1_rank_0.pt")
               for part in ("model", "optim", "extra_state"))


def recovery_step(root, branch):
    pointer = root / "latest_checkpointed_iteration.txt"
    try:
        latest = int(pointer.read_text())
    except (FileNotFoundError, ValueError):
        latest = None
    if latest == len(branch) and latest and complete(root, latest, branch[latest]):
        return latest
    return next((k for k in reversed(branch) if complete(root, k, branch[k])), 0)


def weight_identity(hf):
    """Cheap change detector for same-name HF exports, without hashing weights."""
    files = []
    for path in sorted(Path(hf).iterdir()):
        if path.suffix in (".bin", ".safetensors"):
            stat = path.stat()
            files.append([path.name, stat.st_size, stat.st_mtime_ns])
    if not files:
        raise FileNotFoundError(f"No HF weights in {hf}")
    return files


def current_evaluations(index):
    points = {}
    for item in records(index):
        key = (item["step"], item["split"])
        if item.get("historical"):
            points.pop(key, None)
        else:
            points[key] = item
    return points


def has_weights(hf):
    for name in ("model.safetensors", "pytorch_model.bin"):
        index = hf / (name + ".index.json")
        files = set(read(index)["weight_map"].values()) if index.exists() else {name}
        if files and all((hf / f).is_file() and (hf / f).stat().st_size for f in files):
            return True
    return False


def receipt(directory, step, *, ready):
    attempt = os.environ["OPD_ATTEMPT_ID"] if ready else None
    write_json(actor(Path(directory), step) / "opd_saved.json", {"attempt_id": attempt})


def checkpoint(directory, step):
    root = Path(directory)
    update = active(root)[step]
    folder = actor(root, step)
    if not complete(root, step, update):
        raise RuntimeError(f"Missing complete FSDP checkpoint at step {step}")
    hf = folder / "huggingface"
    hf.mkdir(exist_ok=True)
    base = Path(os.environ["OPD_STUDENT"])
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "special_tokens_map.json", "vocab.json", "merges.txt"):
        if not (hf / name).exists() and (base / name).is_file():
            shutil.copy2(base / name, hf / name)
    if not has_weights(hf):
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(folder), "--target_dir", str(hf)], check=True)
    if (not has_weights(hf) or not read(hf / "config.json").get("model_type")
            or not (hf / "tokenizer.json").is_file()
            or not ((hf / "chat_template.jinja").exists()
                    or read(hf / "tokenizer_config.json").get("chat_template"))):
        raise RuntimeError(f"Incomplete HF export: {hf}")
    index = root / "checkpoints.json"
    entries = read(index) if index.exists() else {}
    entries[str(step)] = dict(size=os.environ["SIZE"], seed=42, method="pure_opd",
                              round=step // 8, step=step, update=step, attempts=step * 16,
                              attempt_id=update["attempt_id"], hf_path=str(hf))
    write_json(index, entries)


def require_loaded_step(directory, step):
    if read(Path(directory) / "current.json")["resume_from_step"] != step:
        raise RuntimeError(f"veRL loaded unexpected checkpoint {step}")


def record_update(directory, step, rows, metrics):
    root = Path(directory)
    stats = rows[0].info["opd_stats"]
    if (stats["M"] != len(rows) or stats["D"] != metrics["advantage/valid_tokens"]
            or rows[0].info["opd_update"] != step):
        raise RuntimeError("Training batch differs from scored batch")
    append(root / "updates.jsonl", dict(
        stats, attempt_id=os.environ["OPD_ATTEMPT_ID"], step=step, optimizer_steps=1,
        policy_version=step - 1, new_version=step, lr=float(metrics["actor/lr"]),
        loss=float(metrics["actor/loss"]), grad_norm=float(metrics["actor/grad_norm"]),
        clip_fraction=float(metrics["advantage/clip_fraction"]),
        raw_mean=float(metrics["advantage/raw_mean"]),
        training_seconds=float(metrics["time/train_step"]),
        sync_seconds=float(metrics["time/sync_weight"]),
    ))


def verify(root):
    branch = active(root)
    slots = sorted(x["slot"] for x in records(root / "episodes.jsonl")
                   if branch.get(x["update"], {}).get("attempt_id") == x["attempt_id"])
    if len(branch) != 24 or slots != list(range(384)):
        raise RuntimeError(f"Unfinished OPD: {len(branch)} updates, {len(slots)} slots")
    for step in ROUNDS:
        checkpoint(root, step)
    write_json(root / "finished.json", {"attempt_id": branch[24]["attempt_id"]})


def start(root, mode):
    from trinity.manager.state_manager import StateManager

    root.mkdir(parents=True, exist_ok=True)
    branch = active(root)
    k = recovery_step(root, branch)
    if k == 24:
        verify(root)
        print("Already complete, skipping training.", file=sys.stderr)
        return 24
    if mode == "train" and ((root / "attempts.jsonl").exists() or any(root.glob("global_step_*"))):
        raise RuntimeError("Existing training state. Use submit.sh resume for this size")
    previous = list(records(root / "attempts.jsonl"))
    attempts = list(records(root / "started.jsonl"))
    prior = previous[-1]["attempt_id"] if previous else None
    redo = len({x["slot"] for x in attempts if x["slot"] >= k * 16})
    print(f"Resume from {k or 'Base'}, next slot {16*k}, {redo} previous attempts to repeat",
          file=sys.stderr)
    pointer = root / "latest_checkpointed_iteration.txt"
    if k:
        if not pointer.exists() or pointer.read_text().strip() != str(k):
            pointer.write_text(str(k))
    elif pointer.exists():
        pointer.replace(root / f"superseded-pointer-{os.environ['OPD_ATTEMPT_ID']}.txt")
    state = StateManager(str(root), trainer_name="trainer", explorer_name="explorer")
    state.save_explorer(k, [{"current_index": 16 * k}])
    state.save_trainer(k, {"current_index": 0})
    attempt = dict(attempt_id=os.environ["OPD_ATTEMPT_ID"], source_attempt=prior,
                   resume_from_step=k, job=os.environ["SLURM_JOB_ID"], started=time.time())
    append(root / "attempts.jsonl", attempt)
    write_json(root / "current.json", attempt)
    for step in ROUNDS:
        if step <= k:
            checkpoint(root, step)
    return k


if __name__ == "__main__":
    directory = Path(os.environ["OPD_RUN_DIR"])
    if sys.argv[1] == "verify":
        verify(directory)
    else:
        print(start(directory, sys.argv[1]))
