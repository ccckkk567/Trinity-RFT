"""Validate all sixteen slots before any billable request, then score in turn order."""
import asyncio
import os
import time
from collections import Counter
from pathlib import Path

import torch

from trinity.algorithm.sample_strategy.sample_strategy import DefaultSampleStrategy
from trinity.buffer.operators.experience_operator import ExperienceOperatorV1

from .kimi import Kimi
from .logic import episodes, read_batch
from .progress import append, write_json


class ScoreBatch(ExperienceOperatorV1):
    def __init__(self, student_model_path, output_dir, model_id, concurrency=4):
        self.root = Path(output_dir)
        self.model_id = model_id
        self.student = student_model_path
        self.teacher = Kimi()
        if int(concurrency) < 1:
            raise ValueError("OPD_KIMI_CONCURRENCY must be positive")
        self.limit = asyncio.Semaphore(int(concurrency))
        self.attempt = os.environ["OPD_ATTEMPT_ID"]

    async def prepare(self):
        await self.teacher.prepare(self.model_id, self.student)

    async def close(self):
        await self.teacher.close()

    def save_episode(self, group):
        info = group[-1].info
        path = self.root / "trajectories" / self.attempt / f"{info['slot']}.json"
        turns = []
        actions = []
        for row in group:
            if row.info.get("meta_only"):
                continue
            if "action" in row.info:
                actions.append(row.info["action"])
            turns.append(dict(
                ids=row.tokens[row.prompt_length:].tolist(), logprobs=row.logprobs.tolist(),
                **{k: row.info.get(k) for k in ("reasoning", "content", "action", "observation",
                                                "finish_reason", "turn")},
            ))
        write_json(path, dict(initial=group[0].messages[:2], turns=turns))
        episode = {k: info[k] for k in ("slot", "task", "round", "update", "model_version",
                                        "env_steps", "won", "stop", "issue", "started", "finished")}
        episode.update(attempt_id=self.attempt, trajectory=str(path), turns=len(turns),
                       generated=sum(len(t["ids"]) for t in turns),
                       first_limit=len(turns) == 1 and info["issue"] == "generation_limit",
                       acted=bool(actions), repeated=len(set(actions)) < len(actions))
        return episode

    async def score_episode(self, group, episode):
        totals = Counter()
        async with self.limit:
            for row in group:
                if row.info.get("meta_only"):
                    continue
                record = dict(attempt_id=self.attempt, job=os.getenv("SLURM_JOB_ID"),
                              session=self.teacher.session, model=self.model_id,
                              renderer=self.teacher.name, slot=row.info["slot"], turn=row.eid.step,
                              update=row.info["update"], requested=False, cached_tokens=None,
                              cost_usd=None, status="cancelled")
                start = time.monotonic()
                try:
                    targets, mask, stats = await self.teacher.score(row, record)
                    row.teacher_logprobs = torch.tensor(targets, dtype=torch.float32)
                    row.action_mask = torch.tensor(mask, dtype=torch.bool)
                    record.update(stats, valid=sum(mask), status="ok" if record["requested"] else "empty")
                    totals.update(stats)
                except Exception as error:
                    self.teacher.failed = True
                    record.update(status="error", error=type(error).__name__)
                    raise
                finally:
                    record["seconds"] = time.monotonic() - start
                    append(self.root / "teacher_calls.jsonl", record)
        episode.update(totals)
        return totals

    async def process(self, exps):
        step, groups = episodes(exps)
        start = time.monotonic()
        records = [self.save_episode(group) for group in groups.values()]
        try:
            async with asyncio.TaskGroup() as tg:
                jobs = [tg.create_task(self.score_episode(group, episode))
                        for group, episode in zip(groups.values(), records, strict=True)]
        finally:
            for episode in records:
                append(self.root / "episodes.jsonl", episode)
        totals = Counter()
        for job in jobs:
            totals.update(job.result())
        for key in ("reasoning_tokens", "content_tokens", "reasoning_valid", "content_valid"):
            totals.setdefault(key, 0)
        rows = [row for group in groups.values() for row in group if row.action_mask.any()]
        if not rows:
            raise RuntimeError(f"No supervised tokens in update {step}")
        for row in rows:
            row.info["opd_update"] = step
            row.reward = 0.0
        valid = totals["reasoning_valid"] + totals["content_valid"]
        body = totals["reasoning_tokens"] + totals["content_tokens"]
        stats = dict(totals, D=valid, M=len(rows), coverage=valid / body, tasks=len(records),
                     rollout_seconds=max(x["finished"] for x in records) - min(x["started"] for x in records),
                     scoring_seconds=time.monotonic() - start)
        rows[0].info.update(opd_rows=len(rows), opd_stats=stats, opd_episodes=records)
        return rows, stats


class WholeBatch(DefaultSampleStrategy):
    async def sample(self, step, **kwargs):
        rows = await read_batch(self.exp_buffer, step)
        metrics = {}
        self.set_model_version_metric(rows, metrics)
        return rows, metrics, []
