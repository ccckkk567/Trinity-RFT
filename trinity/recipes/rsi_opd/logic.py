"""Batch invariants shared by the rollout operator and the single FIFO consumer."""
import math
from itertools import groupby


def episodes(rows):
    ordered = sorted(rows, key=lambda r: (r.info["slot"], r.eid.step))
    groups = {slot: list(group) for slot, group in groupby(ordered, lambda r: r.info["slot"])}
    if not groups:
        raise ValueError("No completed slots")
    step = int(ordered[0].eid.batch)
    if not 1 <= step <= 24 or list(groups) != list(range(16 * (step - 1), 16 * step)):
        raise ValueError(f"Missing or unexpected slots in batch {step}")
    for group in groups.values():
        for i, row in enumerate(group):
            info = row.info
            if (int(row.eid.batch) != step or row.eid.step != i or info["turn"] != i
                    or info["update"] != step or info["expected_version"] != step - 1
                    or info["model_version"] != step - 1 or info["model_version_drift"] != 0
                    or info["task"] != group[0].info["task"]
                    or ("stop" in info) != (i == len(group) - 1)):
                raise ValueError(f"Incomplete trajectory or policy drift: slot {info['slot']}")
    return step, groups


async def read_batch(reader, step):
    head, = await reader.read(batch_size=1)
    n = head.info["opd_rows"]
    rows = [head]
    if n > 1:
        rows.extend(await reader.read(batch_size=n - 1))
    if len(rows) != n or any(
        x.info["opd_update"] != step or x.info["model_version"] != step - 1 for x in rows
    ):
        raise RuntimeError("OPD batch size or policy version mismatch")
    return rows


def actor_batch(size, longest, target):
    return dict(global_batch_size=size, mini_batch_size=size, epochs=1,
                dataloader_kwargs={"shuffle": False}, max_token_len_per_gpu=max(target, longest))


def clipped_loss(ratio, advantages, clip, denominator, minimum, clamp):
    """Each micro-batch contributes its numerator divided by the same total."""
    bounded = clamp(ratio, 1 - clip, 1 + clip)
    return -minimum(ratio * advantages, bounded * advantages).sum() / denominator


def check_update(metrics):
    for key in ("actor/grad_norm", "actor/loss", "actor/lr"):
        if key not in metrics or not math.isfinite(metrics[key]):
            raise RuntimeError(f"Failed OPD optimizer step: {key}={metrics.get(key)}")
