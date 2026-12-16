"""Attempt lineage, FSDP resume boundaries and external HF handoff."""
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

ROUNDS = (8, 16, 24)
COUNTS = {"dev": 96, "official_dev": 140, "test": 134}
SOURCES = {"dev": "train_feedback", "official_dev": "valid_seen", "test": "valid_unseen"}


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


def has_fsdp_state(root, step):
    directory = actor(root, step)
    return all(is_zipfile(directory / f"{part}_world_size_1_rank_0.pt")
               for part in ("model", "optim", "extra_state"))


def saved_attempt(root, step):
    try:
        saved = read(actor(root, step) / "opd_saved.json")
    except (OSError, ValueError):
        return None
    return saved.get("attempt_id") if isinstance(saved, dict) else None


def complete(root, step, update):
    owner = saved_attempt(root, step)
    return bool(owner and owner == update["attempt_id"] and has_fsdp_state(root, step))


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
        if index.exists():
            try:
                files = set(read(index)["weight_map"].values())
            except (OSError, KeyError, TypeError, AttributeError, ValueError):
                return False
            return bool(files) and all(
                isinstance(f, str) and Path(f).name == f
                and (hf / f).is_file() and (hf / f).stat().st_size for f in files
            )
        if (hf / name).is_file() and (hf / name).stat().st_size:
            return True
    return False


def retire_hf(root, step):
    """Only called for a conflicting or incomplete export, never the FSDP files."""
    folder = actor(root, step)
    hf = folder / "huggingface"
    if hf.exists():
        hf.rename(folder.parent / f"superseded-hf-{time.time_ns()}")
    index = root / "checkpoints.json"
    entries = read(index) if index.exists() else {}
    if entries.pop(str(step), None) is not None:
        write_json(index, entries)
    log = root / "eval_index.jsonl"
    for (k, _), item in current_evaluations(log).items():
        if k == step:
            append(log, dict(item, historical=True))


def receipt(directory, step, *, ready):
    root = Path(directory)
    owner = os.environ["OPD_ATTEMPT_ID"]
    update = active(root)[step]
    if update["attempt_id"] != owner:
        raise RuntimeError(f"Cannot overwrite inherited step {step}")
    if ready:
        if not has_fsdp_state(root, step):
            raise RuntimeError(f"Incomplete FSDP files at step {step}")
    else:
        if complete(root, step, update):
            raise RuntimeError(f"Step {step} already saved by {owner}")
        # A native joint save can write HF files before returning. Isolate the
        # previous export before the backend starts, while ownership is known.
        retire_hf(root, step)
    write_json(actor(root, step) / "opd_saved.json", {"attempt_id": owner if ready else None})


def supplement(hf, base):
    hf.mkdir(exist_ok=True)
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja", "special_tokens_map.json", "vocab.json", "merges.txt"):
        if not (hf / name).exists() and (base / name).is_file():
            shutil.copy2(base / name, hf / name)


def hf_ready(hf):
    try:
        template = hf / "chat_template.jinja"
        return bool(has_weights(hf) and read(hf / "config.json").get("model_type")
                    and (hf / "tokenizer.json").stat().st_size
                    and ((template.is_file() and template.stat().st_size)
                         or read(hf / "tokenizer_config.json").get("chat_template")))
    except (OSError, ValueError, AttributeError):
        return False


def checkpoint(directory, step):
    root = Path(directory)
    update = active(root)[step]
    folder = actor(root, step)
    if not complete(root, step, update):
        raise RuntimeError(f"Missing complete FSDP checkpoint at step {step}")
    index = root / "checkpoints.json"
    entries = read(index) if index.exists() else {}
    previous = entries.get(str(step))
    if previous and previous["attempt_id"] != update["attempt_id"]:
        # A legacy failed save can leave a predecessor's index and weights.
        retire_hf(root, step)
        previous = None
    hf = folder / "huggingface"
    base = Path(os.environ["OPD_STUDENT"])
    supplement(hf, base)
    if not has_weights(hf):
        # The merger reads config from actor/huggingface. Never let a failed
        # merge leave apparently usable weights at the published path.
        with TemporaryDirectory(dir=folder.parent, prefix="merge-") as tmp:
            target = Path(tmp)
            subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                            "--local_dir", str(folder), "--target_dir", str(target)], check=True)
            supplement(target, hf)
            if not hf_ready(target):
                raise RuntimeError(f"Incomplete HF conversion at step {step}")
            retire_hf(root, step)
            previous = None
            target.rename(hf)
    if not hf_ready(hf):
        raise RuntimeError(f"Incomplete HF export: {hf}")
    entry = dict(size=os.environ["SIZE"], seed=42, method="pure_opd",
                 round=step // 8, step=step, update=step, attempts=step * 16,
                 attempt_id=update["attempt_id"], hf_path=str(hf.resolve()))
    if previous != entry:
        entries[str(step)] = entry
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
    slots = sorted((x["slot"], x["update"]) for x in records(root / "episodes.jsonl")
                   if branch.get(x["update"], {}).get("attempt_id") == x["attempt_id"])
    if len(branch) != 24 or slots != [(i, i // 16 + 1) for i in range(384)]:
        raise RuntimeError(f"Unfinished OPD: {len(branch)} updates, {len(slots)} slots")
    for step in ROUNDS:
        checkpoint(root, step)
    finished = root / "finished.json"
    result = {"attempt_id": branch[24]["attempt_id"]}
    if not finished.exists() or read(finished) != result:
        write_json(finished, result)


def train_complete(root, branch):
    marker = root / "finished.json"
    return (len(branch) == 24 and marker.is_file()
            and read(marker).get("attempt_id") == branch[24]["attempt_id"])


def evaluation_entry(root, meta, branch, exports, step):
    """Return the current producer of this weight, independent of evaluation history."""
    if step == 0:
        return dict(size=meta["size"], seed=meta["seed"], method="base", round=0,
                    step=0, attempt_id="base", hf_path=meta["model_path"])
    entry = exports.get(str(step))
    if (step not in ROUNDS or step not in branch or not entry
            or entry.get("step") != step or entry.get("round") != step // 8
            or entry.get("method") != meta["method"]
            or entry.get("attempt_id") != branch[step]["attempt_id"]):
        return None
    hf = actor(root, step) / "huggingface"
    if entry.get("hf_path") != str(hf.resolve()) or not hf_ready(hf):
        return None
    return entry


def metric_path(run, split):
    return Path(run) / "evaluations" / split / f"{split}-round-000" / "metrics.json"


def check_score(result, split, hf, source):
    if (result["student"] != hf or result["split"] != split or result["round"] != 0
            or result["data_source"] != source or result["total"] != COUNTS[split]
            or not 0 <= result["success_rate"] <= 1):
        raise ValueError(f"Inconsistent {split} evaluation for {hf}")


def cached_point(root, meta, entry, split, item, identity):
    """Shared reports are snapshots. Only local reports can be reopened here."""
    if not item or not entry:
        return False
    step = entry["step"]
    if (split not in COUNTS or (step and (step, split) not in evaluations())
            or any(item.get(key) != entry[key] for key in
                   ("step", "round", "method", "attempt_id", "hf_path"))
            or item.get("run_id") != meta["run_id"] or item.get("split") != split
            or item.get("weights") != identity or item.get("data_source") != SOURCES[split]
            or item.get("total") != COUNTS[split] or not item.get("job")
            or not isinstance(item.get("success_rate"), (float, int))
            or not 0 <= item["success_rate"] <= 1 or not isinstance(item.get("run"), str)
            or not item["run"] or not item.get("metrics")):
        return False
    run = Path(item["run"])
    path = metric_path(run, split)
    if not run.is_absolute() or str(path) != item["metrics"]:
        return False
    if item.get("source_kind") == "shared_r0":
        return step == 0 and item.get("shared") is True
    if item.get("source_kind") != "self" or item.get("shared") is not False:
        return False
    # Never follow a stale index pointing outside the local evaluation tree.
    local = root / "eval"
    try:
        resolved = local.resolve()
        normalized = Path(os.path.normpath(path))
        if not (normalized.is_relative_to(local) or normalized.is_relative_to(resolved)):
            return False
        if not path.resolve().is_relative_to(resolved):
            return False
        result = read(path)
        check_score(result, split, entry["hf_path"], SOURCES[split])
        return result["success_rate"] == item["success_rate"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def create_run(root):
    import yaml

    env = os.environ
    spec = Path(env["OPD_STUDENT_SPEC"]).resolve(strict=True)
    recipe = (Path(env["OPD_EXAMPLE"]) / "alfworld.yaml").resolve(strict=True)
    config = yaml.safe_load(recipe.read_text(encoding="utf8"))
    operators = config["data_processor"]["experience_pipeline"]["operators"]
    scorer, = [op for op in operators if op["name"].split(".")[-1] == "ScoreBatch"]
    run_id = root.resolve().relative_to(Path(env["OPD_ROOT"]).resolve()).as_posix()
    write_json(root / "run.json", dict(
        run_id=run_id, experiment="main", benchmark="alfworld", target=env["OPD_TARGET"],
        size=env["SIZE"], student=env["OPD_VARIANT"], method=env["OPD_METHOD"],
        seed=int(env["OPD_SEED"]), model_path=read(spec)["model_path"], student_spec=str(spec),
        tasks=str((Path(env["OPD_TASK_DIR"]) / "train.jsonl").resolve(strict=True)),
        recipe=str(recipe), model_id=scorer["args"]["model_id"],
        batch_size=config["buffer"]["batch_size"], total_steps=config["trainer"]["total_steps"],
        save_interval=config["trainer"]["save_interval"],
    ))


def start(root, mode):
    root.mkdir(parents=True, exist_ok=True)
    branch = active(root)
    k = recovery_step(root, branch)
    if k == 24:
        verify(root)
        print("Already complete, skipping training.", file=sys.stderr)
        return 24
    history = root / "attempts.jsonl"
    if mode == "train":
        if (history.is_file() and history.stat().st_size) or any(root.glob("global_step_*")):
            raise RuntimeError("Existing training state. Use submit.sh resume for this size")
        if not (root / "run.json").exists():
            create_run(root)
    for step in ROUNDS:
        if step <= k:
            checkpoint(root, step)
    from trinity.manager.state_manager import StateManager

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
    job = os.environ["SLURM_JOB_ID"]
    log = os.getenv("OPD_LOG")
    target = os.getenv("OPD_TARGET")
    attempt = dict(
        attempt_id=os.environ["OPD_ATTEMPT_ID"], source_attempt=prior,
        resume_from_step=k, job=job, started=time.time(),
        target_tokens=int(os.environ["OPD_TARGET_TOKENS"]) if "OPD_TARGET_TOKENS" in os.environ else None,
        offload_policy=os.getenv("OPD_OFFLOAD_POLICY", "false").lower() == "true",
        kimi_concurrency=int(os.getenv("OPD_KIMI_CONCURRENCY", "4")),
        stdout=str(Path(log) / f"opd-train-{target}-{job}.out") if log and target else None,
        ray_log=str(Path(log) / f"opd-ray-{job}.log") if log else None,
    )
    append(root / "attempts.jsonl", attempt)
    write_json(root / "current.json", attempt)
    return k


if __name__ == "__main__":
    directory = Path(os.environ["OPD_RUN_DIR"])
    if sys.argv[1] == "verify":
        verify(directory)
    else:
        print(start(directory, sys.argv[1]))
