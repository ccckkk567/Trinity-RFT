"""Frozen rollout advantages and a single, globally normalized PPO-clip update."""
import torch

from trinity.algorithm.advantage_fn.advantage_fn import AdvantageFn
from trinity.algorithm.algorithm import OnPolicyDistillAlgorithm
from trinity.algorithm.policy_loss_fn.policy_loss_fn import PolicyLossFn

from .logic import clipped_loss


class KimiOPD(OnPolicyDistillAlgorithm):
    full_rollout_batch = True

    @classmethod
    def check_config(cls, config):
        super().check_config(config)
        if (config.algorithm.repeat_times != 1 or not config.algorithm.bypass_old_logprobs
                or config.trainer.trainer_type != "verl" or config.mode != "colocate"
                or config.buffer.batch_size != 16 or config.trainer.total_steps != 24):
            raise ValueError("Expected synchronous one-GPU OPD with 16 slots and 24 updates")


class DPCAAdvantage(AdvantageFn):
    def __init__(self, clip=10.0):
        self.clip = clip

    @classmethod
    def default_args(cls):
        return {"clip": 10.0}

    @torch.no_grad()
    def __call__(self, exps, **kwargs):
        b = exps.batch
        mask = b["response_mask"].bool()
        raw = b["teacher_logprobs"][mask].float() - b["old_log_probs"][mask].float()
        if not raw.numel() or not torch.isfinite(raw).all():
            raise ValueError("Invalid OPD advantage")
        adv = torch.zeros_like(b["old_log_probs"], dtype=torch.float32)
        adv[mask] = raw.clamp(-self.clip, self.clip)
        b["advantages"] = adv
        b["returns"] = adv.clone()
        return exps, dict(raw_mean=raw.mean().item(), valid_tokens=raw.numel(),
                          clip_fraction=(raw.abs() > self.clip).float().mean().item())


class OPDClipLoss(PolicyLossFn):
    uses_batch_num_tokens = True

    def __init__(self, backend="verl", clip_range=0.2):
        super().__init__(backend)
        self.epsilon = clip_range

    @classmethod
    def default_args(cls):
        return {"clip_range": 0.2}

    def __call__(self, logprob, old_logprob, action_mask, advantages, batch_num_tokens, **kwargs):
        mask = action_mask.bool()
        ratio = (logprob[mask].float() - old_logprob[mask].detach().float()).exp()
        adv = advantages[mask].detach()
        loss = clipped_loss(ratio, adv, self.epsilon, batch_num_tokens, torch.minimum, torch.clamp)
        return loss, {}
