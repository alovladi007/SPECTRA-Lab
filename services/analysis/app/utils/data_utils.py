import json
from typing import List, Dict, Iterable


def load_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def yield_jsonl(path: str) -> Iterable[Dict]:
    with open(path) as f:
        for l in f:
            yield json.loads(l)


def sft_collate(examples, tokenizer, max_length=2048):
    """Compute loss only on response tokens, including a real EOS but never padding."""
    import torch

    pad = tokenizer.pad_token_id
    eos = tokenizer.eos_token_id
    if pad is None or not examples:
        raise ValueError("SFT requires a padding token and a nonempty batch")
    rows = []
    for ex in examples:
        if not all(isinstance(ex.get(k), str) and ex[k].strip() for k in ("prompt", "response")):
            raise ValueError("Each row needs nonempty prompt and response strings")
        prefix = "### Prompt:\n" + ex["prompt"] + "\n### Response:\n"
        context = tokenizer.encode(prefix, add_special_tokens=False)
        if getattr(tokenizer, "add_bos_token", False) and tokenizer.bos_token_id is not None:
            context.insert(0, tokenizer.bos_token_id)
        answer = tokenizer.encode(ex["response"], add_special_tokens=False)
        if not answer or not context or len(context) >= max_length:
            raise ValueError("The prompt must leave room for response tokens")
        if eos is not None and answer[-1] != eos:
            answer.append(eos)
        if len(answer) + len(context) > max_length:
            raise ValueError("Increase max_length to keep the complete response and EOS")
        rows.append((context, answer))

    width = max(len(c) + len(a) for c, a in rows)
    inputs = torch.full((len(rows), width), pad, dtype=torch.long)
    attention = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for i, (context, answer) in enumerate(rows):
        size = len(context) + len(answer)
        start = width - size if tokenizer.padding_side == "left" else 0
        stop = start + size
        inputs[i, start:stop] = torch.tensor(context + answer)
        attention[i, start:stop] = 1
        labels[i, start + len(context) : stop] = torch.tensor(answer)
    return {"input_ids": inputs, "attention_mask": attention, "labels": labels}


def pairwise_rm_batch(pairs, tokenizer, max_length=2048):
    # returns tokenized (prompt+response) for chosen and rejected
    chosen_texts, rejected_texts = [], []
    for p in pairs:
        chosen_texts.append(f"### Prompt:\n{p['prompt']}\n### Response:\n{p['chosen']}")
        rejected_texts.append(f"""### Prompt:\n{p['prompt']}\n### Response:\n{p['rejected']}""")
    chosen = tokenizer(
        chosen_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    )
    rejected = tokenizer(
        rejected_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    )
    return chosen, rejected
