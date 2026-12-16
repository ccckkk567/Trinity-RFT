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
    excluded = {i for i, token in getattr(tokenizer, "added_tokens_decoder", {}).items()
                if token.special}
    excluded.update(markers.values())
    excluded.add(getattr(tokenizer, "eos_token_id", None))
    out = {"tool": False, "ranges": {}}
    for field, positions in zip(("reasoning", "content"), ranges):
        indices = [i for i in positions if ids[i] not in excluded]
        out["ranges"][field] = indices
        out[field] = tokenizer.decode([ids[i] for i in indices], clean_up_tokenization_spaces=False)
    out["tool"] = any(markers.get(tag) in ids for tag in ("<tool_call>", "</tool_call>"))
    return out


def boundaries(tokenizer, ids, indices):
    """Map each contiguous run to bytes, keeping gaps in absolute token indices."""
    native = getattr(tokenizer, "tml_tokenizer", tokenizer)
    raw = getattr(native, "decode_bytes", None)
    def decode(a, b):
        try:
            return tokenizer.decode([ids[i] for i in indices[a:b]],
                                    clean_up_tokenization_spaces=False)
        except UnicodeDecodeError:
            return "\ufffd"

    data = bytearray()
    spans = []
    start = 0
    while start < len(indices):
        first = indices[start]
        end = start + 1
        if raw is not None:
            chunk = raw([ids[first]])
        else:
            # Qwen's text decoder can withhold a UTF-8 prefix or emit U+FFFD.
            # Accumulate only within this run. An inert empty token must not
            # acquire a neighbour's score just because it precedes it.
            chunk = decode(start, end)
            while (not chunk or chunk.endswith("\ufffd")) and end < len(indices):
                if indices[end] != indices[end - 1] + 1:
                    break
                end += 1
                chunk = decode(start, end)
            if end > start + 1 and chunk == decode(start + 1, end):
                start += 1
                continue
            if "\ufffd" in chunk:
                data.extend(decode(start, start + 1).encode())
                start += 1
                continue
            chunk = chunk.encode()
        if chunk:
            spans.append((len(data), len(data) + len(chunk), first, indices[end - 1] + 1))
            data.extend(chunk)
        start = end
    return bytes(data), spans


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
    """Match the original bytes in the last assistant's unshifted SFT positions."""
    fields = [name for name in ("reasoning", "content") if parts[name]]
    if not fields:
        return {}
    native = getattr(tokenizer, "tml_tokenizer", tokenizer)
    if len(weights) != len(ids) or not any(w > 0 for w in weights):
        raise ValueError(f"{fields[0]}: no valid current-turn weights")
    # The public Kimi tokenizer identifies control IDs, including renderer-added
    # end markers. Never decode these as text, even if the SFT weight is positive.
    indices = [i for i, w in enumerate(weights) if w > 0 and not native.is_special_token(ids[i])]
    data, spans = boundaries(tokenizer, ids, indices)
    edges = {0, len(data)}
    for left, right in zip(spans, spans[1:]):
        if left[3] != right[2]:
            edges.add(right[0])

    def candidates(field):
        text = parts[field].encode()
        offset = data.find(text)
        matches = []
        while offset >= 0:
            matches.append((offset, offset + len(text)))
            offset = data.find(text, offset + 1)
        return matches

    choices = {name: candidates(name) for name in fields}
    if len(fields) == 2 and all(choices.values()):
        # Enforce order before choosing a short repeated substring.
        last = choices["content"][-1][0]
        first = choices["reasoning"][0][1]
        choices["reasoning"] = [m for m in choices["reasoning"] if m[1] <= last]
        choices["content"] = [m for m in choices["content"] if m[0] >= first]

    result = {}
    cursor = 0
    for field, matches in choices.items():
        matches = [(a, b) for a, b in matches if a >= cursor]
        exact = [(a, b) for a, b in matches if a in edges and b in edges]
        matches = exact or matches
        if len(matches) != 1:
            if field == "reasoning" or len(fields) == 1:
                raise ValueError(f"{field}: missing or ambiguous current-turn body")
            result[field] = []
            continue
        start, end = matches[0]
        cursor = end
        result[field] = [(a - start, b - start, x, y) for a, b, x, y in spans
                         if start <= a and b <= end]
    return result


def project_turn(parts, student_tokenizer, ids, old, teacher, scores):
    mapped, stats = {}, {"degenerate": 0}
    for field, indices in parts["ranges"].items():
        stats[field + "_tokens"] = len(indices)
        data, spans = boundaries(student_tokenizer, ids, indices)
        body = parts[field].encode()
        if data != body:
            # A lossy decoder must not shift all later teacher positions.
            prefix = 0
            for left, right in zip(data, body):
                if left != right:
                    break
                prefix += 1
            suffix = 0
            for left, right in zip(reversed(data[prefix:]), reversed(body[prefix:])):
                if left != right:
                    break
                suffix += 1
            delta = len(body) - len(data)
            spans = ([(a, b, x, y) for a, b, x, y in spans if b <= prefix]
                     + [(a + delta, b + delta, x, y) for a, b, x, y in spans
                        if a >= len(data) - suffix])
        targets, count = project_segment(spans, old, teacher.get(field, []), scores)
        stats["degenerate"] += count
        stats[field + "_valid"] = len(targets)
        mapped.update(targets)
    return ([mapped.get(i, 0.0) for i in range(len(ids))],
            [i in mapped for i in range(len(ids))], stats)
