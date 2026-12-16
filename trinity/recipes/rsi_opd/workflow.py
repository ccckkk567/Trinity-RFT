"""Student-only collection, with one independent TextWorld process per slot."""
import asyncio
import json
import logging
import os
import signal
import time
from functools import lru_cache
from pathlib import Path

from transformers import AutoTokenizer

from trinity.common.experience import Experience
from trinity.common.workflows.workflow import Workflow
from trinity.recipes.rsi_opd.dpca import parse_response
from trinity.recipes.rsi_opd.progress import append

SAMPLING = dict(n=1, temperature=1.0, top_p=1.0, top_k=-1, logprobs=0,
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                min_p=0.0, max_tokens=4096)


@lru_cache(maxsize=1)
def student(path):
    spec = json.loads(Path(path).read_text())
    return spec, AutoTokenizer.from_pretrained(spec["model_path"])


async def receive(proc):
    line = await proc.stdout.readline()
    if not line:
        raise RuntimeError(f"ALFWorld worker closed stdout early (status={proc.returncode})")
    return json.loads(line)


async def close_worker(proc, stop):
    proc.stdin.close()
    killed = False
    try:
        code = await asyncio.wait_for(proc.wait(), 15)
    except TimeoutError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass  # It exited between wait and kill. Only the exit code is authoritative.
            else:
                killed = True
        try:
            code = await asyncio.wait_for(proc.wait(), 5)
        except TimeoutError as exc:
            raise RuntimeError("Could not reap ALFWorld worker") from exc
    if code == 0 or (stop == "time_limit" and killed and code == -signal.SIGKILL):
        return
    raise RuntimeError(f"ALFWorld worker failed: code={code}, stop={stop}, killed={killed}")


class AlfworldWorkflow(Workflow):
    is_async = True

    async def run_async(self):
        spec, tokenizer = student(self.task.workflow_args["student_spec"])
        item = self.task.raw_task
        append(Path(os.environ["OPD_RUN_DIR"]) / "started.jsonl",
               dict(attempt_id=os.environ["OPD_ATTEMPT_ID"], slot=item["slot"],
                    update=item["update"], started=time.time()))
        env = dict(os.environ, PYTHONPATH=spec["rsi_repo"] + "/src")
        env.pop("TINKER_API_KEY", None)
        proc = await asyncio.create_subprocess_exec(
            spec["control_python"], spec["worker"], item["game"], str(spec["max_steps"]),
            env=env, cwd=spec["rsi_repo"], stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, limit=1024 * 1024,
        )
        try:
            rows = await self.collect(proc, item, spec, tokenizer)
        except BaseException:
            try:
                await close_worker(proc, None)
            except BaseException:
                logging.getLogger(__name__).exception("Worker cleanup failed for slot %s", item["slot"])
            raise
        await close_worker(proc, rows[-1].info["stop"])
        return rows

    async def collect(self, proc, item, spec, tokenizer):
        initial = await receive(proc)
        history = [dict(role="system", content=spec["system"]),
                   dict(role="user", content=initial["observation"])]
        rows, prompt = [], []
        started = time.time()
        stop, issue, won, steps = "step_limit", None, False, 0
        budget = asyncio.timeout(spec["timeout_sec"])
        try:
            async with budget:
                for turn in range(spec["max_steps"]):
                    prompt = tokenizer.apply_chat_template(
                        history, tools=[], tokenize=True, add_generation_prompt=True,
                        enable_thinking=True, return_dict=False,
                    )
                    if len(prompt) + 4096 > 65536:
                        stop = "context_limit"
                        break
                    row, = await self.model.chat_async(history, **SAMPLING)
                    if row.tokens[:row.prompt_length].tolist() != prompt:
                        raise RuntimeError("vLLM prompt differs from the RSI student protocol")
                    ids = row.tokens[row.prompt_length:].tolist()
                    if len(ids) != len(row.logprobs) or row.info["finish_reason"] not in ("length", "stop"):
                        raise RuntimeError("Incomplete generation from vLLM")
                    parts = parse_response(tokenizer, ids, prompt)
                    row.eid.step = turn
                    row.messages = history.copy()
                    row.info.update(item, turn=turn, reasoning=parts["reasoning"],
                                    content=parts["content"], started=started)
                    if not ids:
                        row.info["meta_only"] = True
                    row.reward = 0.0
                    rows.append(row)
                    action = parts["content"].strip()
                    if row.info["finish_reason"] == "length":
                        issue = "generation_limit"
                    elif not action or len(action.splitlines()) != 1 or parts["tool"]:
                        issue = "format"
                    if issue:
                        stop = "output_issue"
                        break
                    proc.stdin.write((json.dumps(action) + "\n").encode())
                    await proc.stdin.drain()
                    reply = await receive(proc)
                    row.info.update(action=action, observation=reply["observation"])
                    steps += 1
                    history.extend([dict(role="assistant", reasoning="", reasoning_content="",
                                         content=parts["content"], tool_calls=[]),
                                    dict(role="user", content="Observation:\n" + reply["observation"])])
                    won = reply["won"]
                    if won or reply["done"]:
                        stop = "won" if won else "done"
                        break
        except TimeoutError:
            if not budget.expired():
                raise
            stop = "time_limit"
        if not rows:
            rows.append(Experience(tokens=prompt, prompt_length=len(prompt), logprobs=[],
                                   action_mask=[], reward=0.0, messages=history,
                                   info=dict(item, turn=0, meta_only=True, started=started)))
        rows[-1].info.update(stop=stop, issue=issue, won=won, env_steps=steps,
                             finished=time.time())
        return rows
