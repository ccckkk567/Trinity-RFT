"""Read the sampled id, even if a higher-ranked alternative comes first."""


def chosen_logprobs(seq):
    if not seq.token_ids and seq.logprobs is None:
        return []
    return [table[int(token)].logprob
            for token, table in zip(seq.token_ids, seq.logprobs, strict=True)]
