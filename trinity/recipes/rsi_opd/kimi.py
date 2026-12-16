"""One frozen teacher per pipeline, scoring one causal sequence per turn."""
import math
import time

from .dpca import locate, parse_response, project_turn


async def suffix_scores(client, prompt, first):
    count = prompt.length - first
    if not 0 < count < prompt.length:
        raise ValueError("Invalid Kimi suffix")
    scores = await client.compute_logprobs(prompt, prompt_logprobs_last_n=count)
    if len(scores) != prompt.length or any(
        x is None or not math.isfinite(x) for x in scores[first:]
    ):
        raise RuntimeError("Missing Kimi score in requested suffix")
    return scores


class Kimi:
    def prepare_renderer(self, model_id):
        from tinker_cookbook.model_info import get_recommended_renderer_name
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.tokenizer = get_tokenizer(model_id)
        self.name = get_recommended_renderer_name(model_id)
        self.renderer = get_renderer(self.name, self.tokenizer)

    async def prepare(self, model_id, student_path):
        import tinker
        from transformers import AutoTokenizer

        self.student = AutoTokenizer.from_pretrained(student_path)
        self.prepare_renderer(model_id)
        self.service = tinker.ServiceClient()
        self.client = await self.service.create_sampling_client(base_model=model_id)
        self.session = self.service.holder.get_session_id()
        self.failed = False

    def render(self, history, parts):
        from tinker_cookbook.renderers.base import TrainOnWhat

        chat = self.renderer.create_conversation_prefix_with_tools([], history[0]["content"])
        chat.extend(dict(role=m["role"], content=m["content"]) for m in history[1:])
        blocks = []
        if parts["reasoning"]:
            blocks.append(dict(type="thinking", thinking=parts["reasoning"]))
        if parts["content"]:
            blocks.append(dict(type="text", text=parts["content"]))
        chat.append(dict(role="assistant", content=blocks))
        examples = self.renderer.build_supervised_examples(
            chat, train_on_what=TrainOnWhat.LAST_ASSISTANT_TURN
        )
        if not examples:
            raise ValueError("No current assistant turn in Kimi SFT output")
        prompt, weights = examples[-1]
        spans = locate(self.tokenizer, prompt.to_ints(), weights.tolist(), parts)
        return prompt, spans

    async def score(self, row, record):
        ids = row.tokens[row.prompt_length:].tolist()
        parts = parse_response(self.student, ids, row.tokens[:row.prompt_length].tolist())
        spans, scores = {}, []
        if parts["reasoning"] or parts["content"]:
            try:
                prompt, spans = self.render(row.messages, parts)
            except Exception as error:
                fields = [key for key in ("reasoning", "content") if parts[key]]
                raise RuntimeError(
                    f"Kimi render failed slot={row.info['slot']} turn={row.eid.step} "
                    f"segments={fields}: {error}"
                ) from error
            starts = [span[2] for segment in spans.values() for span in segment]
            if starts:
                first = min(starts)
                record.update(input_tokens=prompt.length, suffix_tokens=prompt.length - first,
                              requested=True, request_time=time.time())
                scores = await suffix_scores(self.client, prompt, first)
        return project_turn(parts, self.student, ids, row.logprobs.tolist(), spans, scores)

    async def close(self):
        if hasattr(self, "service") and hasattr(self.service, "close"):
            await self.service.close("errored" if getattr(self, "failed", True) else "success")
        self.client = self.service = None
