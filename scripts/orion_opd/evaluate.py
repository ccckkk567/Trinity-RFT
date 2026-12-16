"""Use the RSI control environment and its public external-checkpoint CLI."""
import argparse
import asyncio
from copy import deepcopy
import os
import secrets
import socket
import sys
from pathlib import Path

from yaml import YAMLError

from rsiforteaching import cli
from rsiforteaching.config import load_config
from rsiforteaching.evaluation.metrics import saved_score
from rsiforteaching.workflows.experiment import shared_score

sys.path.append(os.environ["OPD_REPO"])
from trinity.recipes.rsi_opd.progress import (  # noqa: E402
    COUNTS, SOURCES, active, append, cached_point, check_score, current_evaluations,
    evaluation_entry, evaluations, metric_path, read, train_complete, weight_identity,
)

CONFIG = "configs/experiments/alfworld-formal.yaml"


def valid(path, split, hf, source):
    result = saved_score(path, split, 0, hf)
    check_score(result, split, hf, source)
    return result


def external(local, student, hf, split):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["RSI_STUDENT_API_URL"] = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
    os.environ["RSI_STUDENT_API_KEY"] = secrets.token_hex(32)
    args = argparse.Namespace(command="evaluate", config=CONFIG, checkpoint=hf, local=local,
                              student=student, split=split, source_run=None, source_round=None)
    return asyncio.run(cli.dispatch(args))["run"]


def shared_report(cfg, base, split, hf, source):
    check = deepcopy(cfg)
    check["evaluation"]["shared_r0_run"] = str(base)
    # Test omits individual tasks, so verify the protocol against dev first.
    shared_score(check, split if split != "test" else "dev", hf)
    return valid(metric_path(base, split), split, hf, source)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("local")
    parser.add_argument("--step", type=int, choices=(0, 8, 16, 24))
    parser.add_argument("--split", choices=COUNTS)
    parser.add_argument("--r0-run", type=Path)
    args = parser.parse_args()
    base = args.r0_run
    if base is not None:
        if args.step not in (None, 0):
            parser.error("--r0-run requires R0")
        if not base.is_absolute() or not base.is_dir() or not os.access(base, os.R_OK | os.X_OK):
            parser.error("--r0-run requires an accessible absolute directory")
        base = base.resolve()
    selected = evaluations(args.step, args.split)
    if args.step in (None, 0):
        initial = [(0, s) for s in COUNTS if args.split in (None, s)]
        selected = initial + selected if base else selected + initial
    if not selected:
        parser.error("Test is only available for Base and step 24")

    root = Path(os.environ["OPD_RUN_DIR"])
    meta = read(root / "run.json")
    branch = active(root)
    if not train_complete(root, branch):
        raise RuntimeError("Evaluate only a verified training run")
    index = root / "eval_index.jsonl"
    current = current_evaluations(index)
    checkpoints = read(root / "checkpoints.json")
    student = meta["student"]
    cfg = load_config(CONFIG, "base", args.local, student=student)
    model = Path(read(Path(meta["student_spec"]))["model_path"]).resolve(strict=True)
    if (model != Path(meta["model_path"]).resolve(strict=True)
            or model != Path(cfg["student"]["model_path"]).resolve(strict=True)):
        raise ValueError("The evaluation Base differs from the training specification")
    cfg["student"]["model_path"] = meta["model_path"]

    for step, split in selected:
        entry = evaluation_entry(root, meta, branch, checkpoints, step)
        if not entry:
            raise RuntimeError(f"Missing or stale HF export for step {step}. Use resume")
        hf = entry["hf_path"]
        identity = weight_identity(hf)
        source = cfg["benchmark"]["data"]["sources"][split]
        if source != SOURCES[split]:
            raise ValueError(f"Unexpected ALFWorld data source for {split}: {source}")
        previous = current.get((step, split))
        cached = cached_point(root, meta, entry, split, previous, identity)
        cached_self = cached and previous["source_kind"] == "self"
        if cached_self:
            try:
                valid(Path(previous["metrics"]), split, hf, source)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                print(f"Invalid local result for {step} {split}: {exc}")
                cached = cached_self = False

        result = None
        if step == 0 and base is not None:
            try:
                result = shared_report(cfg, base, split, hf, source)
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, YAMLError) as exc:
                print(f"Cannot reuse {base} for {split}: {exc}. Falling back to self.")
                if cached_self:
                    continue
            else:
                if (cached and previous.get("source_kind") == "shared_r0"
                        and Path(previous["run"]).resolve() == base
                        and previous["success_rate"] == result["success_rate"]):
                    continue
        elif cached and (args.step != 0 or cached_self):
            print(f"Already evaluated {student} {step} {split}")
            continue

        shared = result is not None
        if shared:
            run = str(base)
        else:
            run = external(args.local, student, hf, split)
            result = valid(metric_path(run, split), split, hf, source)
        path = metric_path(run, split)
        # A failed replacement must leave the previous successful row current.
        append(index, dict(entry, run_id=meta["run_id"], split=split, data_source=source,
                           run=run, metrics=str(path), shared=shared, weights=identity,
                           source_kind="shared_r0" if shared else "self",
                           total=result["total"], success_rate=result["success_rate"],
                           job=os.environ["SLURM_JOB_ID"]))
        print(f"{student} step {step} {split}: {path}")


if __name__ == "__main__":
    main()
