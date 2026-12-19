"""Adapt an instruction model to a single binary PBE screening question.

Only the next-token logits for ' yes' and ' no' are needed. Keep the LM's
vocabulary projection frozen and compute those two rows, even during training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from research.alexandria import digest

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SEED = 731


def fold(system):
    return int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10


def prompt(formula, sg):
    return f"{formula} space group {sg}. PBE gap >= 0.5 eV? Answer yes or no:"


def dataset(root, n, holdout):
    pools = [[], [], [], []]
    with (root / "00000.csv").open() as f:
        for row in csv.reader(f):
            if not row[6]:
                continue
            group = fold(row[3])
            x = (row[0], prompt(row[1], row[4]), int(float(row[6]) >= 0.5), row[3])
            bucket = 0 if group == 0 else 1 if group == 1 else 2 + x[2]
            pools[bucket].append(x)
    rng = random.Random(SEED)
    test, valid, negative, positive = pools
    train = rng.sample(negative, n // 2) + rng.sample(positive, n // 2)
    rng.shuffle(train)
    return train, rng.sample(valid, holdout), rng.sample(test, holdout)


def metrics(y, p):
    y = np.array(y)
    p = np.array(p)
    k = max(1, len(y) // 10)
    return dict(
        n=len(y),
        positive=int(y.sum()),
        prevalence=float(y.mean()),
        roc_auc=float(roc_auc_score(y, p)),
        ap=float(average_precision_score(y, p)),
        precision_at_10pct=float(y[np.argsort(-p, kind="stable")[:k]].mean()),
    )


class Probe:
    def __init__(self, base, adapter=None, layers=6, rank=8):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(
            base, local_files_only=True, padding_side="left"
        )
        net = AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        ).to(self.device)
        self.total = net.num_parameters()
        choices = [self.tokenizer.encode(x, add_special_tokens=False) for x in (" no", " yes")]
        assert all(len(x) == 1 for x in choices)
        self.head = net.get_output_embeddings().weight.detach()[[x[0] for x in choices]]
        depth = net.config.num_hidden_layers
        self.model = (
            PeftModel.from_pretrained(net, adapter, local_files_only=True)
            if adapter
            else get_peft_model(
                net,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=rank,
                    lora_alpha=2 * rank,
                    target_modules=["q_proj", "v_proj"],
                    layers_to_transform=list(range(depth - layers, depth)),
                ),
            )
        )
        self.trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def logits(self, text):
        tok = self.tokenizer(text, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.device
        )
        h = self.model.get_base_model().model(**tok, use_cache=False).last_hidden_state[:, -1, :]
        return torch.nn.functional.linear(h, self.head).float()

    @torch.no_grad()
    def scores(self, text, batch=16):
        self.model.eval()
        scores = []
        for i in range(0, len(text), batch):
            z = self.logits(text[i : i + batch])
            scores.extend((z[:, 1] - z[:, 0]).tolist())
        return scores


def train(args):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    train, valid, test = dataset(args.data, args.n, args.holdout)
    sets = [{row[3] for row in split} for split in (train, valid, test)]
    assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
    model = Probe(args.base, layers=args.layers)
    report = dict(
        seed=SEED,
        base=args.name,
        revision=args.revision,
        weights_sha256=digest(args.base / "model.safetensors"),
        batch=args.batch,
        epochs=args.epochs,
        train_rows=len(train),
        train_systems=len(sets[0]),
        test_systems=len(sets[2]),
        parameters=model.total,
        trainable=model.trainable,
        data_sha256=digest(args.data / "00000.csv"),
        validation=[],
    )
    print(report, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)

    def labels(rows):
        return [r[2] for r in rows]

    def text(rows):
        return [r[1] for r in rows]

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False)
    baseline = LogisticRegression(max_iter=500).fit(
        vectorizer.fit_transform(text(train)), labels(train)
    )
    opt = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad), lr=0.0003)
    start = time.time()
    best = -1
    for epoch in range(args.epochs):
        random.shuffle(train)
        model.model.train()
        for i in range(0, len(train), args.batch):
            batch = train[i : i + args.batch]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                model.logits(text(batch)), torch.tensor(labels(batch), device=model.device)
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            opt.step()
            if i % (args.batch * 5) == 0:
                print(epoch, i, round(loss.item(), 4), round(time.time() - start, 2), flush=True)
        v = metrics(labels(valid), model.scores(text(valid), args.batch))
        print("validation", v, flush=True)
        report["validation"].append(v)
        if v["ap"] > best:
            best = v["ap"]
            report["selected_epoch"] = epoch + 1
            model.model.save_pretrained(args.out, safe_serialization=True)
    del opt, model, loss
    model = Probe(args.base, args.out)
    with model.model.disable_adapter():
        base = model.scores(text(test), args.batch)
    tuned = model.scores(text(test), args.batch)
    linear = baseline.decision_function(vectorizer.transform(text(test)))
    for key, score in [("baseline", base), ("lora", tuned), ("ngram", linear)]:
        report[key] = metrics(labels(test), score)
    report["adapter_sha256"] = digest(args.out / "adapter_model.safetensors")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "system", "target", "base", "lora", "ngram"])
        for row, a, b, c in zip(test, base, tuned, linear):
            writer.writerow([row[0], row[3], row[2], a, b, c])
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--name", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--revision", default=REVISION)
    for name, default in dict(
        n=8192, holdout=2048, batch=16, epochs=2, threads=4, layers=6
    ).items():
        p.add_argument("--" + name, type=int, default=default)
    train(p.parse_args())
