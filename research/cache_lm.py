"""Memory-bounded Qwen2.5 LoRA. Cache the frozen prefix layer by layer.

Group prompts by exact length to avoid padding entirely. Only the suffix,
token states, two output rows and the final normalization are resident while
optimizing. Save an ordinary, directly loadable PEFT adapter.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from research.alexandria import digest
from research.gap_lm import metrics
from research.screening_data import SEED, split_and_digest
from research.weights import MODELS, verify


class Cached:
    def __init__(self, base, size, depth, *, mapped=False):
        self.mapped = mapped
        verify(base, size)
        self.base = base
        self.weights = base / "model.safetensors"
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        cfg = AutoConfig.from_pretrained(base, local_files_only=True)
        assert cfg.model_type == "qwen2" and not cfg.use_sliding_window and cfg.tie_word_embeddings
        self.start = cfg.num_hidden_layers - depth
        self.end = cfg.num_hidden_layers
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.net = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        self.total = self.net.num_parameters()
        self.net.model.rotary_emb = Qwen2RotaryEmbedding(cfg)
        self.net.model.eval()
        with safe_open(self.weights, framework="pt", device="cpu") as sf:
            e = sf.get_tensor("model.embed_tokens.weight")
            ids = [self.tokenizer.encode(x, add_special_tokens=False) for x in (" no", " yes")]
            assert all(len(a) == 1 for a in ids)
            self.head = e[[a[0] for a in ids]].clone()
            self.net.model.norm.load_state_dict(
                {"weight": sf.get_tensor("model.norm.weight").clone()}, assign=True
            )

    def block(self, i):
        module = self.net.model.layers[i]
        prefix = f"model.layers.{i}."
        with safe_open(self.weights, framework="pt", device="cpu") as sf:
            # Read-only base layers may stay file-backed. This lets the OS
            # reclaim clean pages when training alongside CPU solvers.
            weights = {name: sf.get_tensor(prefix + name) for name in module.state_dict()}
            module.load_state_dict(
                weights if self.mapped else {k: t.clone() for k, t in weights.items()}, assign=True
            )
        return module

    def forward(self, x, lo, hi):
        ids = torch.arange(x.shape[1]).unsqueeze(0)
        pos = self.net.model.rotary_emb(x, ids)
        for i in range(lo, hi):
            x = self.net.model.layers[i](
                x, position_ids=ids, position_embeddings=pos, use_cache=False
            )
        return x

    @torch.no_grad()
    def cache(self, rows, folder, batch):
        start = time.time()
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            ids = self.tokenizer.encode(row[1], add_special_tokens=False)
            groups[len(ids)].append((i, ids))
        fingerprint = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
        folder.mkdir(exist_ok=True, parents=True)
        cursor = folder / "cache.safetensors"
        state = {}
        lower = 0
        if cursor.exists():
            with safe_open(cursor, framework="pt", device="cpu") as f:
                assert f.metadata()["cohort"] == fingerprint
                lower = int(f.metadata()["depth"])
                assert 0 <= lower <= self.start
                # A complete prefix is read only. Let the OS evict old pages during training.
                state = {
                    int(k): f.get_tensor(k) if lower == self.start else f.get_tensor(k).clone()
                    for k in f.keys()
                }
        else:
            with safe_open(self.weights, framework="pt", device="cpu") as f:
                for length, items in groups.items():
                    state[length] = f.get_tensor("model.embed_tokens.weight")[
                        torch.tensor([ids for _, ids in items])
                    ]
        print(
            "cache",
            len(rows),
            sum(t.numel() for t in state.values()) * 2,
            "bytes",
            lower,
            flush=True,
        )
        for k in range(lower, self.start):
            layer = self.block(k)
            for length, values in state.items():
                for x in values.split(batch):
                    x.copy_(self.forward(x, k, k + 1))
            layer.to_empty(device="meta")
            if (k + 1) % 6 == 0 or k + 1 == self.start:
                tmp = cursor.with_suffix(".tmp")
                save_file(
                    {str(n): x for n, x in state.items()},
                    tmp,
                    metadata={"depth": str(k + 1), "cohort": fingerprint},
                )
                tmp.replace(cursor)
            print("frozen", k + 1, round(time.time() - start, 1), flush=True)
        for k in range(self.start, self.end):
            self.block(k)
        self.mapping = {i: (n, j) for n, pairs in groups.items() for j, (i, _) in enumerate(pairs)}
        self.state = state

    def adapter(self):
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=list(range(self.start, self.end)),
        )
        self.peft = get_peft_model(self.net, cfg)
        self.trainable = sum(p.numel() for p in self.peft.parameters() if p.requires_grad)
        assert all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in self.peft.parameters()
            if p.requires_grad
        )

    def batches(self, indices, batch, shuffle=False):
        groups = defaultdict(list)
        for i in indices:
            groups[self.mapping[i][0]].append(i)
        jobs = []
        for members in groups.values():
            if shuffle:
                random.shuffle(members)
            for j in range(0, len(members), batch):
                jobs.append(members[j : j + batch])
        if shuffle:
            random.shuffle(jobs)
        return jobs

    def logits(self, ids):
        length = self.mapping[ids[0]][0]
        x = self.state[length][[self.mapping[i][1] for i in ids]]
        h = self.forward(x, self.start, self.end)
        last = self.net.model.norm(h[:, -1, :])
        return torch.nn.functional.linear(last, self.head).float()

    @torch.no_grad()
    def score(self, indices, batch):
        self.net.eval()
        output = {}
        for job in self.batches(indices, batch):
            z = self.logits(job)
            output.update(zip(job, (z[:, 1] - z[:, 0]).tolist()))
        return [output[i] for i in indices]


def run(args):
    torch.set_num_threads(args.threads)
    random.seed(SEED)
    torch.manual_seed(SEED)
    (train, valid, test), data_sha = split_and_digest(args.data, 8192, 2048)
    # Match the first run's unseen systems exactly. Take equal numbers of
    # positives and negatives from the same randomized training cohort.
    train = [r for label in (0, 1) for r in [v for v in train if v[2] == label][: args.n // 2]]
    random.shuffle(train)
    valid = valid[: args.valid]
    rows = train + valid + test
    a, b, c = (
        range(len(train)),
        range(len(train), len(train) + len(valid)),
        range(len(train) + len(valid), len(rows)),
    )
    y = [r[2] for r in rows]

    def labels(indices):
        return [y[i] for i in indices]

    sets = [{r[3] for r in split} for split in (train, valid, test)]
    assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
    model = Cached(args.base, args.size, args.layers)
    model.cache(rows, args.out, args.batch)
    model.adapter()
    rev, sha = MODELS[args.size]
    report = dict(
        seed=SEED,
        base=f"Qwen/Qwen2.5-{args.size}-Instruct",
        revision=rev,
        weights_sha256=sha,
        batch=args.batch,
        micro=args.micro,
        epochs=args.epochs,
        train_rows=len(a),
        train_systems=len(sets[0]),
        test_systems=len(sets[2]),
        parameters=model.total,
        trainable=model.trainable,
        data_sha256=data_sha,
        validation=[],
        cached_layers=model.start,
    )
    print(report, flush=True)
    with model.peft.disable_adapter():
        base = model.score(c, args.micro)
    opt = torch.optim.AdamW([p for p in model.net.parameters() if p.requires_grad], lr=0.0003)
    best = -1
    start = time.time()
    for epoch in range(args.epochs):
        model.net.train()
        for i, job in enumerate(model.batches(a, args.batch, True)):
            opt.zero_grad()
            error = 0.0
            for j in range(0, len(job), args.micro):
                part = job[j : j + args.micro]
                loss = torch.nn.functional.cross_entropy(
                    model.logits(part), torch.tensor(labels(part))
                )
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                (loss * (len(part) / args.batch)).backward()
                error += loss.item() * len(part)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.net.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            if i % 10 == 0:
                print(
                    "fit",
                    epoch,
                    i,
                    round(error / len(job), 4),
                    round(time.time() - start, 1),
                    flush=True,
                )
        val = metrics(labels(b), model.score(b, args.micro))
        print("validation", val, flush=True)
        report["validation"].append(val)
        if val["ap"] > best:
            best = val["ap"]
            report["selected_epoch"] = epoch + 1
            model.peft.save_pretrained(
                args.out, save_embedding_layers=False, safe_serialization=True
            )
    set_peft_model_state_dict(model.peft, load_file(args.out / "adapter_model.safetensors"))
    tuned = model.score(c, args.micro)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False)
    clf = LogisticRegression(max_iter=500).fit(vec.fit_transform(r[1] for r in train), labels(a))
    linear = clf.decision_function(vec.transform(r[1] for r in test))
    for k, z in [("baseline", base), ("lora", tuned), ("ngram", linear)]:
        report[k] = metrics(labels(c), z)
    report["adapter_sha256"] = digest(args.out / "adapter_model.safetensors")
    with (args.out / "test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "system", "target", "base", "lora", "ngram"])
        for row, *scores in zip(test, base, tuned, linear):
            writer.writerow([row[0], row[3], row[2], *scores])
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--size", choices=list(MODELS), default="1.5B")
    for key, value in dict(
        n=4096, valid=1024, layers=4, threads=4, batch=24, micro=4, epochs=1
    ).items():
        p.add_argument("--" + key, type=int, default=value)
    run(p.parse_args())
