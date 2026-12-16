"""Exact UTF-8 boundaries. A span is (start, end, first_id_index, past_id_index)."""
import math
from functools import lru_cache


@lru_cache(maxsize=2)
def marker_ids(tokenizer):
    vocab = tokenizer.get_vocab()
    return {tag: vocab.get(tag) for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>")}


def parse_response(tokenizer, ids, prompt):
    markers = marker_ids(tokenizer)
    begin, end = markers.get("<think>"), markers.get("</think>")
    if begin is None or end is None:
        raise ValueError("Missing Qwen thinking tokens")
    start = int(bool(ids) and ids[0] == begin)
    in_thought = start or next((v == begin for v in reversed(prompt) if v in (begin, end)), False)
    if end in ids:
        middle = ids.index(end)
        ranges = (range(start, middle), range(middle + 1, len(ids)))
    elif in_thought:
        ranges = (range(start, len(ids)), range(0))
    else:
        ranges = (range(0), range(len(ids)))
    excluded = set(tokenizer.all_special_ids) | set(markers.values())
    out = {"tool": False, "ranges": {}}
    for field, positions in zip(("reasoning", "content"), ranges):
        indices = [i for i in positions if ids[i] not in excluded]
        out["ranges"][field] = indices
        out[field] = tokenizer.decode([ids[i] for i in indices], clean_up_tokenization_spaces=False)
    out["tool"] = any(markers.get(tag) in ids for tag in ("<tool_call>", "</tool_call>"))
    return out


def boundaries(tokenizer, ids, indices):
    """Group incomplete UTF-8 pieces until the decoder can round-trip a character.

    Never assign a boundary inside a replacement character. Token indices stay
    absolute even when template tokens have been removed from the student text.
    """
    spans, chunks, start, offset = [], [], 0, 0
    for j, index in enumerate(indices):
        try:
            chunk = tokenizer.decode([ids[k] for k in indices[start:j + 1]],
                                     clean_up_tokenization_spaces=False)
        except UnicodeDecodeError:
            continue
        if not chunk or chunk.endswith("\ufffd"):
            continue
        data = chunk.encode()
        if "\ufffd" not in chunk and index - indices[start] == j - start:
            spans.append((offset, offset + len(data), indices[start], index + 1))
        chunks.append(data)
        offset += len(data)
        start = j + 1
    full = tokenizer.decode([ids[k] for k in indices], clean_up_tokenization_spaces=False).encode()
    if not full.startswith(b"".join(chunks)):
        raise ValueError("Non-reversible decoder boundaries")
    return full, spans


def project_segment(student, old, teacher, scores):
    """Walk both lists up to each earliest common boundary, skipping gaps."""
    mapped = {}
    i = j = degenerate = 0
    while i < len(student) and j < len(teacher):
        if student[i][0] < teacher[j][0]:
            i += 1
            continue
        if teacher[j][0] < student[i][0]:
            j += 1
            continue
        si, tj = student[i][2], teacher[j][2]
        while student[i][1] != teacher[j][1]:
            spans, k = (student, i) if student[i][1] < teacher[j][1] else (teacher, j)
            if (k + 1 == len(spans) or spans[k][1] != spans[k + 1][0]
                    or spans[k][3] != spans[k + 1][2]):
                break
            if spans is student:
                i += 1
            else:
                j += 1
        else:
            end = student[i][3]
            s = math.fsum(old[si:end])
            t = math.fsum(scores[tj:teacher[j][3]])
            if not math.isfinite(s) or not math.isfinite(t):
                raise ValueError("Non-finite log probability")
            if end == si + 1:
                mapped[si] = t
            elif abs(s) < 1e-8:
                degenerate += 1
                mapped.update((k, t / (end - si)) for k in range(si, end))
            else:
                mapped.update((k, t * old[k] / s) for k in range(si, end))
            i += 1
            j += 1
            continue
        # A template boundary or undecodable gap interrupted this block.
        if student[i][1] < teacher[j][1]:
            i += 1
        else:
            j += 1
    return mapped, degenerate


def locate(tokenizer, ids, weights, parts):
    """Restrict search to the final supervised assistant turn, excluding its wrappers."""
    first = next(i for i, weight in enumerate(weights) if weight > 0)
    data, spans = boundaries(tokenizer, ids, range(first, len(ids)))
    limit = len(data)
    result = {}
    for field in ("content", "reasoning"):
        text = parts[field].encode()
        if not text:
            continue
        start = data.rfind(text, 0, limit)
        if start < 0:
            raise ValueError(f"Kimi renderer did not preserve the current {field}")
        result[field] = [(a - start, b - start, x, y) for a, b, x, y in spans
                         if start <= a and b <= start + len(text)]
        limit = start
    return result


def project_turn(parts, student_tokenizer, ids, old, teacher, scores):
    mapped, stats = {}, {"degenerate": 0}
    for field, indices in parts["ranges"].items():
        stats[field + "_tokens"] = len(indices)
        _, spans = boundaries(student_tokenizer, ids, indices)
        targets, count = project_segment(spans, old, teacher.get(field, []), scores)
        stats["degenerate"] += count
        stats[field + "_valid"] = len(targets)
        mapped.update(targets)
    return ([mapped.get(i, 0.0) for i in range(len(ids))],
            [i in mapped for i in range(len(ids))], stats)
