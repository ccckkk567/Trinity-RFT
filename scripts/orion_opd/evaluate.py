"""Use the RSI control environment and its public external-checkpoint CLI."""
import argparse
import asyncio
import os
import secrets
import socket
import sys
from pathlib import Path

from rsiforteaching import cli
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.evaluation.metrics import saved_score
from rsiforteaching.workflows.experiment import shared_score

sys.path.append(os.environ["OPD_REPO"])
from trinity.recipes.rsi_opd.progress import (  # noqa: E402
    COUNTS, active, append, current_evaluations, evaluations, hf_ready, read, weight_identity,
)

CONFIG = "configs/experiments/alfworld-formal.yaml"


def metric_path(run, split):
    return Path(run) / "evaluations" / split / f"{split}-round-000" / "metrics.json"


def valid(path, split, hf):
    result = saved_score(path, split, 0, hf)
    if result["total"] != COUNTS[split]:
        raise ValueError(f"Partial evaluation: {path}")
    return result


def external(local, student, hf, split):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["RSI_STUDENT_API_URL"] = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
    os.environ["RSI_STUDENT_API_KEY"] = secrets.token_hex(32)
    args = argparse.Namespace(command="evaluate", config=CONFIG, checkpoint=hf, local=local,
                              student=student, split=split, source_run=None, source_round=None)
    return asyncio.run(cli.dispatch(args))["run"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("local")
    parser.add_argument("--step", type=int, choices=(0, 8, 16, 24))
    parser.add_argument("--split", choices=COUNTS)
    args = parser.parse_args()
    size = os.environ["SIZE"]
    student = f"qwen3.5-{size}"
    root = Path(os.environ["OPD_RUN_DIR"])
    index = root / "eval_index.jsonl"
    checkpoints = read(root / "checkpoints.json")
    branch = active(root)
    finished = root / "finished.json"
    if (len(branch) != 24 or not finished.exists()
            or read(finished).get("attempt_id") != branch[24]["attempt_id"]):
        raise RuntimeError("Evaluate only a verified training run")
    selected = evaluations(args.step, args.split)
    if args.step in (None, 0):
        selected += [(0, s) for s in COUNTS if args.split in (None, s)]
    if not selected:
        parser.error("Test is only available for Base and step 24")
    cfg = load_config(CONFIG, "base", args.local, student=student)
    cfg["output_root"] = os.environ.get("RSI_BASE_ROOT", os.environ["WORK"] + "/outputs/rsi-v1.2")
    base = run_dir(cfg)
    cfg["evaluation"]["shared_r0_run"] = str(base)
    for step, split in selected:
        entry = checkpoints[str(step)] if step else dict(
            size=size, seed=42, method="base", round=0, step=0, attempt_id="base",
            hf_path=cfg["student"]["model_path"],
        )
        hf = entry["hf_path"]
        if step and (entry["step"] != step or entry["attempt_id"] != branch[step]["attempt_id"]
                     or not hf_ready(Path(hf))):
            raise RuntimeError(f"Missing or stale HF export for step {step}. Use resume")
        identity = weight_identity(hf)
        previous = current_evaluations(index).get((step, split))
        if (previous and previous["hf_path"] == hf and previous["weights"] == identity
                and previous["attempt_id"] == entry["attempt_id"]
                and Path(previous["metrics"]).is_file()):
            valid(Path(previous["metrics"]), split, hf)
            print(f"Already evaluated {size} {step} {split}")
            continue
        if previous:
            append(index, dict(previous, historical=True))
        shared = False
        if not step and metric_path(base, split).is_file():
            try:
                # RSI Test omits per-task details. Check the same Base protocol
                # with its Feedback report, then validate Test independently.
                shared_score(cfg, split if split != "test" else "dev", hf)
                baseline = valid(metric_path(base, split), split, hf)
                if baseline.get("data_source") != cfg["benchmark"]["data"]["sources"][split]:
                    raise ValueError("Base data source mismatch")
                shared = True
            except (FileNotFoundError, ValueError) as exc:
                print(f"Cannot reuse R0 {split}: {exc}")
        run = str(base) if shared else external(args.local, student, hf, split)
        path = metric_path(run, split)
        result = valid(path, split, hf)
        append(index, dict(entry, split=split, data_source=result["data_source"],
                           run=run, metrics=str(path), shared=shared, weights=identity,
                           job=os.environ["SLURM_JOB_ID"]))
        print(f"{size} step {step} {split}: {path}")


if __name__ == "__main__":
    main()
