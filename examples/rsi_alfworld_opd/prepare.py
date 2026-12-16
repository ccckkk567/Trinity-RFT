"""Run from RSIforTeaching with its ALF control interpreter."""
import json
import os
import sys
from pathlib import Path


def slots(tasks, order):
    if len(tasks) != 128:
        raise ValueError("Expected the formal 128-task manifest")
    for n in (1, 2, 3):
        for position, task in enumerate(order(n)):
            slot = (n - 1) * 128 + position
            yield dict(round=n, slot=slot, task=task, game=str(tasks[task]),
                       expected_version=slot // 16, update=1 + slot // 16)


def install(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf8") != data:
        raise ValueError(f"Protocol changed: choose a fresh OPD_ROOT for {path}")
    if not path.exists():
        path.write_text(data, encoding="utf8")


def main(root, local):
    from rsiforteaching.config import load_config
    from rsiforteaching.data.manifests import manifest_tasks, task_order

    for size in ("0.8B", "4B"):
        cfg = load_config("configs/experiments/alfworld-formal.yaml", method="base",
                          local=local, student=f"qwen3.5-{size}")
        student, limits = cfg["student"], cfg["teaching"]
        if (cfg["seed"], limits["round_shuffle_seed"], limits["max_steps"],
            student["context_length"], student["generation"]["max_tokens"],
            student["enable_thinking"], student["preserve_history_cot"]) != (
                42, 42, 50, 65536, 4096, True, False):
            raise ValueError("Unexpected RSI protocol")
        tasks = manifest_tasks(cfg["benchmark"], "teaching")
        rows = slots(tasks, lambda n: task_order(tasks, cfg, "teaching", n))
        path = root / "tasks/train.jsonl"
        install(path, "".join(json.dumps(x) + "\n" for x in rows))
        if set(path.parent.iterdir()) != {path}:
            raise ValueError("OPD task directory must contain only train.jsonl")
        prompts = Path(cfg["assets"]) / "student/prompts"
        spec = dict(model_path=str(Path(student["model_path"]).resolve(strict=True)),
                    control_python=sys.executable, rsi_repo=str(Path.cwd()),
                    data_root=cfg["benchmark"]["data_root"], max_steps=limits["max_steps"],
                    timeout_sec=limits["timeout_sec"], worker=str(Path(__file__).with_name("env_worker.py").absolute()),
                    system="\n".join((prompts / p).read_text(encoding="utf8")
                                     for p in ("system.md", cfg["benchmark"]["prompt"])))
        install(root / f"inputs/{size}.json", json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(os.environ["OPD_ROOT"]), sys.argv[1])
