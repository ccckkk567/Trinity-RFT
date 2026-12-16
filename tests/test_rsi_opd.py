"""Three CPU checks. No teacher, model downloads, Ray cluster or benchmark."""
import asyncio
import importlib.util
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch
from zipfile import ZipFile

import numpy as np
import yaml

from examples.rsi_alfworld_opd.prepare import slots
from trinity.common.models.selected import chosen_logprobs
from trinity.recipes.rsi_opd import dpca, logic, progress
from trinity.recipes.rsi_opd.kimi import Kimi, suffix_scores

ROOT = Path(__file__).resolve().parents[1]


class TinyTokenizer:
    eos_token_id = 12
    pieces = {0: b"abc", 1: b"a", 2: b"bc", 3: b" go", 4: b" ",
              5: b"go", 6: b"\xe6", 7: b"\xb0\xb4", 8: "水".encode(),
              9: b"\n", 10: b"<think>", 11: b"</think>", 12: b"<end>",
              13: b"<template\ngo\n>", 14: b""}

    def get_vocab(self):
        return {"<think>": 10, "</think>": 11}

    def decode(self, ids, **kwargs):
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")


class Recipe(unittest.TestCase):
    def test_scoring(self):
        tokenizer = TinyTokenizer()
        # Same public surface as Cookbook's TmlRenderersTokenizerAdapter.
        teacher_tokenizer = NS(tml_tokenizer=NS(
            is_special_token=lambda i: i in (10, 11, 12, 13),
            decode_bytes=lambda ids: b"".join(tokenizer.pieces[i] for i in ids),
        ))
        ids = [1, 2, 11, 3, 12]
        old = chosen_logprobs(NS(token_ids=ids, logprobs=[
            {99: NS(logprob=-0.01), i: NS(logprob=p)}
            for i, p in zip(ids, [-0.2, -0.8, -1, -0.6, -1])
        ]))
        parts = dpca.parse_response(tokenizer, ids, [10])
        self.assertEqual((parts["reasoning"], parts["content"]), ("abc", " go"))
        teacher = dpca.locate(teacher_tokenizer, [0, 10, 0, 11, 4, 5, 12],
                              [0, 0, 1, 1, 1, 1, 1], parts)
        client = NS(compute_logprobs=AsyncMock(return_value=[None, None, -0.5, -1, -0.4, -0.6, -1]))
        prompt = NS(length=7)
        scores = asyncio.run(suffix_scores(client, prompt, 2))
        client.compute_logprobs.assert_awaited_once_with(prompt, prompt_logprobs_last_n=5)
        target, mask, stats = dpca.project_turn(parts, tokenizer, ids, old, teacher, scores)
        self.assertEqual(mask, [True, True, False, True, False])
        np.testing.assert_allclose(target, [-0.1, -0.4, 0, -1, 0])
        self.assertAlmostEqual(sum(target[:2]) - sum(old[:2]), 0.5)
        self.assertAlmostEqual(target[3] - old[3], -0.4)
        self.assertEqual(stats["content_valid"], 1)
        truncated = dpca.parse_response(tokenizer, [10, 6, 7, 1], [])
        self.assertEqual(truncated["content"], "")
        spans = dpca.locate(teacher_tokenizer, [10, 8, 1, 11], [0, 1, 1, 1], truncated)
        result, mask, _ = dpca.project_turn(truncated, tokenizer, [10, 6, 7, 1],
                                            [-1, 0, 0, -1], spans, [None, -1, -2, -1])
        self.assertEqual(result, [0, -0.5, -0.5, -2])
        self.assertFalse(mask[0])
        scores[2] = None
        with self.assertRaises(RuntimeError):
            asyncio.run(suffix_scores(client, prompt, 2))

        ids = [9, 0, 9, 11, 9, 5, 9, 12]
        both = dpca.parse_response(tokenizer, ids, [10])
        rendered = [0, 10, 9, 0, 9, 11, 9, 14, 5, 9, 13, 12]
        spans = dpca.locate(teacher_tokenizer, rendered, [0, 0] + [1]*10, both)
        result, mask, _ = dpca.project_turn(
            both, tokenizer, ids, [-1]*len(ids), spans,
            [None, None, -1, -2, -3, -99, -4, -88, -5, -6, -77, -66],
        )
        self.assertEqual(result, [-1, -2, -3, 0, -4, -5, -6, 0])
        self.assertEqual(mask, [True]*3 + [False] + [True]*3 + [False])
        with self.assertRaisesRegex(ValueError, "reasoning"):
            dpca.locate(teacher_tokenizer, rendered, [0]*len(rendered), both)
        # The student token "abc" cannot span a teacher control between a and bc.
        gap = dpca.locate(teacher_tokenizer, [10, 1, 14, 2, 11], [1]*5,
                          {"reasoning": "abc", "content": ""})
        self.assertFalse(dpca.project_segment([(0, 3, 0, 1)], [-1], gap["reasoning"],
                                              [-9, -1, -99, -2, -9])[0])
        # An empty standalone decode can be a UTF-8 prefix or an inert control.
        deferred = NS(decode=lambda tokens, **kw: tokenizer.decode(tokens).replace("\ufffd", ""))
        self.assertEqual(dpca.boundaries(deferred, [14, 6, 7], range(3)),
                         ("水".encode(), [(0, 3, 1, 3)]))
        if all(importlib.util.find_spec(p) for p in ("tinker_cookbook", "tml_renderers", "torch")):
            kimi = Kimi()
            kimi.prepare_renderer("moonshotai/Kimi-K3.1-Pro:peft:262144")
            history = [dict(role="system", content="Test"), dict(role="user", content="Look")]
            for sample in (both, truncated):
                prompt, spans = kimi.render(history, sample)
                tokens = prompt.to_ints()
                native = kimi.tokenizer.tml_tokenizer
                for name in ("reasoning", "content"):
                    body = sample[name].encode()
                    pieces = spans.get(name, [])
                    self.assertEqual(bool(pieces), bool(body))
                    for a, b, x, y in pieces:
                        self.assertEqual(native.decode_bytes(tokens[x:y]), body[a:b])
                        self.assertFalse(any(native.is_special_token(t) for t in tokens[x:y]))
        else:
            print("Kimi renderer unavailable: synthetic byte boundaries only")

    def test_whole_batch_and_gradients(self):
        fifo, sizes = [], []
        for step in (1, 2):
            rows = []
            for slot in range((step - 1) * 16, step * 16):
                n = 1 + slot % (step + 2)
                for turn in range(n):
                    info = dict(slot=slot, update=step, task=str(slot), turn=turn,
                                expected_version=step-1, model_version=step-1, model_version_drift=0)
                    if turn == n - 1:
                        info.update(stop="done", won=False)
                    rows.append(NS(eid=NS(batch=step, step=turn), info=info))
            _, groups = logic.episodes(reversed(rows))
            self.assertEqual(len(groups), 16)
            with self.assertRaises(ValueError):
                logic.episodes(rows[:-1])
            valid = [x for x in rows if x.info["slot"] % 16]
            sizes.append(len(valid))
            for x in valid:
                x.info["opd_update"] = step
            valid[0].info["opd_rows"] = len(valid)
            fifo.extend(valid)

        async def take(batch_size):
            batch = fifo[:batch_size]
            del fifo[:batch_size]
            return batch

        self.assertNotEqual(*sizes)
        for k, m in enumerate(sizes, 1):
            batch = asyncio.run(logic.read_batch(NS(read=take), k))
            opts = logic.actor_batch(len(batch), 27000, 16384)
            self.assertEqual((opts["global_batch_size"], opts["mini_batch_size"], opts["epochs"]),
                             (m, m, 1))
            self.assertEqual(opts["max_token_len_per_gpu"], 27000)
        self.assertFalse(fifo)

        # Unequal micro-batches. Differentiate the production surrogate numerically.
        def losses(x):
            ratio = np.exp(x * np.array([1, 2, -1, 1.5]))
            adv = np.array([1.0, -2, 0.5, 3])
            def loss(s):
                return logic.clipped_loss(ratio[s], adv[s], 0.2, 4, np.minimum, np.clip)
            return np.array([loss(slice(1)) + loss(slice(1, None)), loss(slice(None))])

        grad = (losses(1e-6) - losses(-1e-6)) / 2e-6
        np.testing.assert_allclose(grad, [-0.25, -0.25])
        if importlib.util.find_spec("verl"):
            self.engine_gradients()
        else:
            print("veRL not installed: CPU arithmetic only, engine path not exercised")

    def engine_gradients(self):
        import torch
        from tensordict import TensorDict
        from verl.utils import tensordict_utils as tu

        from trinity.common.config import AlgorithmConfig
        from trinity.trainer.verl.losses import TrinityPolicyLoss
        from trinity.trainer.verl.monkey_patch import left_right_2_no_padding

        loss = TrinityPolicyLoss(AlgorithmConfig(
            policy_loss_fn="trinity.recipes.rsi_opd.objective.OPDClipLoss",
            kl_loss_fn="none", entropy_loss_fn="none", policy_loss_fn_args={},
            kl_loss_fn_args={}, entropy_loss_fn_args={},
        ))
        def gradient(chunks):
            x = torch.tensor(0.0, requires_grad=True)
            for n in chunks:
                ids = torch.zeros((1, n + 1), dtype=torch.long)
                mask = torch.ones((1, n), dtype=torch.bool)
                td = TensorDict(dict(input_ids=ids, prompts=ids[:, :1], responses=ids[:, 1:],
                                     attention_mask=torch.ones_like(ids), response_mask=mask,
                                     position_ids=ids, advantages=mask.float(),
                                     old_log_probs=torch.zeros_like(mask, dtype=torch.float32)),
                                batch_size=[1])
                td = left_right_2_no_padding(td)
                tu.assign_non_tensor(td, batch_num_tokens=4)
                value, _ = loss({"log_probs": x.expand(n + 1)}, td)
                value.backward()
            return x.grad.item()

        self.assertEqual(gradient([1, 3]), gradient([4]))
        self.assertEqual(gradient([4]), -1.0)

    def test_recovery_and_handoff(self):
        tasks = {str(i): i for i in range(128)}
        def order(n):
            seq = list(tasks)
            random.Random(41+n).shuffle(seq)
            return seq
        data = list(slots(tasks, order))
        self.assertEqual([r["task"] for r in data], order(1) + order(2) + order(3))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, OPD_ATTEMPT_ID="a", SIZE="4B", SLURM_JOB_ID="123", OPD_STUDENT=tmp
        ):
            root = Path(tmp)
            progress.append(root / "attempts.jsonl", dict(attempt_id="a", resume_from_step=0))
            for k in range(1, 11):
                progress.append(root / "updates.jsonl", dict(step=k, attempt_id="a",
                                policy_version=k-1, new_version=k, optimizer_steps=1))
            with self.assertRaises(RuntimeError):
                logic.check_update({"actor/grad_norm": float("nan"), "actor/loss": 0, "actor/lr": 1e-6})
            self.assertEqual(len(progress.active(root)), 10)
            (root / "latest_checkpointed_iteration.txt").write_text("11")

            def save_state(step):
                folder = progress.actor(root, step)
                folder.mkdir(parents=True, exist_ok=True)
                for part in ("model", "optim", "extra_state"):
                    with ZipFile(folder / f"{part}_world_size_1_rank_0.pt", "w") as z:
                        z.writestr("fake", "state")
                return folder

            progress.write_json(root / "config.json", {"model_type": "mock"})
            progress.write_json(root / "tokenizer.json", {})
            (root / "chat_template.jinja").write_text("mock")
            folder = save_state(8)
            branch = progress.active(root)
            self.assertEqual(progress.recovery_step(root, branch), 0)
            progress.receipt(root, 8, ready=False)
            self.assertFalse(progress.complete(root, 8, branch[8]))
            progress.receipt(root, 8, ready=True)

            def merge(cmd, check):
                (Path(cmd[-1]) / "model.safetensors").write_bytes(b"merged")

            def failed_merge(cmd, check):
                merge(cmd, check)
                raise RuntimeError("failed export")

            with patch.object(progress.subprocess, "run", side_effect=failed_merge):
                with self.assertRaisesRegex(RuntimeError, "failed export"):
                    progress.checkpoint(root, 8)
            self.assertFalse((root / "checkpoints.json").exists())
            self.assertFalse(progress.has_weights(folder / "huggingface"))
            os.environ["OPD_ATTEMPT_ID"] = "b"
            state = Mock()
            with patch.dict(sys.modules, {"trinity.manager.state_manager": NS(StateManager=state)}), \
                    patch.object(progress.subprocess, "run", side_effect=merge) as merger:
                k = progress.start(root, "resume")
                merger.assert_called_once()
                state.return_value.save_explorer.assert_called_once_with(8, [{"current_index": 128}])
            self.assertEqual((k, data[16*k]["slot"], data[16*k]["expected_version"]), (8, 128, 8))
            self.assertEqual(len(progress.active(root)), 8)
            self.assertEqual(progress.read(root / "checkpoints.json")["8"]["attempt_id"], "a")

            for k in range(9, 25):
                progress.append(root / "updates.jsonl", dict(step=k, attempt_id="b",
                                policy_version=k-1, new_version=k, optimizer_steps=1))
            for row in data:
                progress.append(root / "episodes.jsonl", dict(slot=row["slot"], update=row["update"],
                                attempt_id="a" if row["slot"] < 128 else "b"))
            for k in (16, 24):
                hf = progress.actor(root, k) / "huggingface"
                hf.mkdir(parents=True)
                (hf / "model.safetensors").write_bytes(b"discarded")
                progress.write_json(hf.parent / "opd_saved.json", {"attempt_id": "old"})
                progress.receipt(root, k, ready=False)
                self.assertFalse(hf.exists())
                save_state(k)
                hf.mkdir()
                (hf / "model.safetensors").write_bytes(b"native")
                progress.receipt(root, k, ready=True)
            with patch.object(progress.subprocess, "run") as merger:
                progress.verify(root)
                with patch.object(progress, "write_json") as writes:
                    self.assertEqual(progress.start(root, "resume"), 24)
                    progress.verify(root)
                    writes.assert_not_called()
                merger.assert_not_called()
            self.assertEqual(progress.saved_attempt(root, 8), "a")
            self.assertEqual((hf / "model.safetensors").read_bytes(), b"native")
        self.assertEqual([len(progress.evaluations(k)) for k in progress.ROUNDS], [2, 2, 3])
        self.assertEqual(progress.evaluations(split="test"), [(24, "test")])
        path = ROOT / "examples/rsi_alfworld_opd/alfworld.yaml"
        if all(importlib.util.find_spec(p) for p in ("torch", "ray", "omegaconf")):
            from trinity.common.config import load_config
            values = dict(OPD_CKPT_ROOT="/tmp/main/alfworld", OPD_VARIANT="qwen3.5-4B",
                          OPD_METHOD="pure_opd", OPD_RUN_NAME="seed-42", OPD_ROOT="/tmp",
                          OPD_RUN_DIR="/tmp/main/alfworld/qwen3.5-4B/pure_opd/seed-42",
                          OPD_NAMESPACE="test", OPD_RAY_ADDRESS="local", OPD_DEVICE="0", OPD_STUDENT="/base",
                          OPD_STUDENT_SPEC="/input", OPD_TASK_DIR="/tasks", OPD_TARGET_TOKENS="16384",
                          OPD_OFFLOAD_POLICY="false")
            with patch.dict(os.environ, values):
                cfg = load_config(str(path))
                self.assertEqual(cfg.get_checkpoint_job_dir(), values["OPD_RUN_DIR"])
        else:
            cfg = yaml.safe_load(path.read_text(encoding="utf8"))
            self.assertEqual(cfg["buffer"]["total_steps"], 24)
            print("Trinity dependencies unavailable: static YAML only")


if __name__ == "__main__":
    unittest.main()
