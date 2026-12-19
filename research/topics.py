"""A time-split Qwen LoRA for suggesting SPECTRA research areas from titles.

Labels come from the Crossref query which retrieved each DOI. They are weak
supervision. Keep title-only baselines on exactly the same truncated strings.
"""

from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
import json
import random
import re
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS

OUT = Path(__file__).resolve().parent / "models" / "topics"
SEED = 2041
LETTERS = "ABCDEFGHIJKL"
DEPTH = 4
SIZE = "1.5B"


def key(title):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold())


def cohort():
    d = json.loads((ATLAS / "publications.json").read_bytes())
    fields = d["sections"]
    if len(fields) != len(LETTERS):
        raise ValueError("Unexpected section count")
    pools = defaultdict(list)
    records = d["records"]
    counts = Counter(key(row[1]) for row in records)
    for doi, title, year, _, _, tags in sorted(records):
        if (
            not year
            or not 1900 <= year <= 2026
            or len(tags) != 1
            or counts[key(title)] != 1
            or len(key(title)) < 12
        ):
            continue
        split = 0 if year <= 2020 else 1 if year <= 2022 else 2
        cls = fields.index(tags[0])
        pools[split, cls].append((doi, title, cls, year))
    rng = random.Random(SEED)
    parts = []
    for split, n in enumerate([240, 32, 60]):
        part = []
        for label in range(len(fields)):
            part += rng.sample(pools[split, label], n)
        rng.shuffle(part)
        parts.append(part)
    if len({key(row[1]) for p in parts for row in p}) != sum(map(len, parts)):
        raise ValueError("Title leakage")
    return fields, parts


def prompt(tokenizer, title):
    # The cap limits memory for cached states. No DOI, year or venue.
    ids = tokenizer.encode(title.strip(), add_special_tokens=False)
    value = tokenizer.decode(ids[:22], skip_special_tokens=True).strip()
    if not value:
        raise ValueError("Empty title")
    return "Title: " + value + "\nArea:"


def head(model):
    from safetensors import safe_open

    ids = [model.tokenizer.encode(" " + x, add_special_tokens=False) for x in LETTERS]
    if any(len(a) != 1 for a in ids):
        raise ValueError("Invalid answer tokens")
    with safe_open(model.weights, framework="pt", device="cpu") as f:
        model.head = f.get_tensor("model.embed_tokens.weight")[[a[0] for a in ids]].clone()


def quality(y, z):
    from sklearn.metrics import confusion_matrix, f1_score

    order = np.argsort(-z, axis=1, kind="stable")
    return dict(
        n=len(y),
        correct=int((order[:, 0] == y).sum()),
        accuracy=float(np.mean(order[:, 0] == y)),
        macro_f1=float(f1_score(y, order[:, 0], average="macro")),
        top3=float(np.mean((order[:, :3] == y[:, None]).any(1))),
        confusion=confusion_matrix(y, order[:, 0], labels=list(range(len(LETTERS)))).tolist(),
    )


def paired(y, z, linear):
    diff = (z.argmax(1) == y).astype(float) - (linear.argmax(1) == y).astype(float)
    rng = np.random.default_rng(SEED)
    accum = 0.0
    for label in range(len(LETTERS)):
        block = diff[y == label]
        accum += rng.choice(block, (2000, len(block))).sum(1)
    return np.percentile(accum / len(y), [2.5, 97.5]).tolist()


def linear_control(train, test, labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(max_iter=500, C=5.0),
    )
    return clf.fit(train, labels).predict_proba(test)


def fit(base, root, epochs, threads, compact=False):
    import torch
    from safetensors.torch import load_file
    from research.weights import MODELS

    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    random.seed(SEED)
    fields, parts = cohort()
    if compact:
        from research.cpu_qwen import Compact, AdamW
        from safetensors.torch import save_file

        model = Compact(base, LETTERS)
    else:
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from research.cache_lm import Cached

        model = Cached(base, SIZE, DEPTH, mapped=True)
        head(model)
    rows = [
        (doi, prompt(model.tokenizer, title), label, year)
        for part in parts
        for doi, title, label, year in part
    ]
    n, m, t = map(len, parts)
    train, validation, test = range(n), range(n, n + m), range(n + m, n + m + t)
    labels = np.array([r[2] for r in rows])
    print("Title splits", n, m, t, flush=True)
    if compact:
        model.cache(rows, root)
        test_logits = model.direct(rows[0][1])
        with torch.no_grad():
            torch.testing.assert_close(model.logits([0])[0], test_logits, rtol=0, atol=1e-5)
        print("Direct and cached CPU projections agree", flush=True)
    else:
        model.cache(rows, root, 24)
        model.adapter()

    @torch.no_grad()
    def evaluate(indices):
        if not compact:
            model.net.eval()
        result = {}
        for batch in model.batches(indices, 6):
            result.update(zip(batch, model.logits(batch).softmax(-1).numpy()))
        return np.stack([result[k] for k in indices])

    opt = (
        AdamW(model.params)
        if compact
        else torch.optim.AdamW([p for p in model.peft.parameters() if p.requires_grad], lr=0.00028)
    )
    best = -1
    history = []
    start = time.time()
    # Save only optimizer and adapter tensors. A restart replays at most
    # 4 minibatches. A partially written file never replaces the last save.
    checkpoint = root / "progress.pt"
    key = (
        SEED,
        epochs,
        threads,
        MODELS[SIZE],
        digest(ATLAS / "publications.json"),
        digest(Path(__file__)),
        digest(Path(__file__).with_name("cpu_qwen.py" if compact else "cache_lm.py")),
    )
    first = skip = selected = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError("Run inputs changed. Use an empty cache.")
        if compact:
            model.load(state["tensors"])
            opt.t, opt.state = state["optimizer"]
        else:
            set_peft_model_state_dict(model.peft, state["tensors"])
            opt.load_state_dict(state["optimizer"])
        first, skip, best, selected, history = state["progress"]
        print("resume", first, skip, flush=True)

    def keep(epoch, index):
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                key=key,
                tensors=(
                    model.params
                    if compact
                    else get_peft_model_state_dict(model.peft, save_embedding_layers=False)
                ),
                optimizer=(opt.t, opt.state) if compact else opt.state_dict(),
                progress=(epoch, index, best, selected, history),
            ),
            tmp,
        )
        tmp.replace(checkpoint)

    for epoch in range(first, epochs):
        random.seed(SEED + epoch)
        if not compact:
            model.net.train()
        for j, batch in enumerate(model.batches(train, 24, True)):
            if epoch == first and j < skip:
                continue
            if not compact:
                opt.zero_grad()
            loss = 0.0
            for i in range(0, len(batch), 4):
                pick = batch[i : i + 4]
                error = torch.nn.functional.cross_entropy(
                    model.logits(pick), torch.tensor(labels[pick])
                )
                if not torch.isfinite(error):
                    raise ValueError("Nonfinite loss")
                (error * (len(pick) / 24)).backward()
                loss += float(error.detach()) * len(pick)
            if not compact:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.peft.parameters() if p.requires_grad], 1.0
                )
            opt.step()
            if j % 5 == 0:
                keep(epoch, j + 1)
                print(
                    "fit",
                    epoch + 1,
                    j,
                    round(loss / len(batch), 4),
                    round(time.time() - start, 1),
                    flush=True,
                )
        q = quality(labels[validation], evaluate(validation))
        history.append(q)
        print("validation", epoch + 1, q["macro_f1"], flush=True)
        if q["macro_f1"] > best:
            selected = epoch + 1
            best = q["macro_f1"]
            if compact:
                tmp = root / "adapter.tmp"
                save_file(model.params, tmp, metadata={"format": "pt"})
                tmp.replace(root / "adapter_model.safetensors")
                # Same frozen decoder, target projections, layer indices and
                # LoRA configuration as the 1.5B screening adapter.
                shutil.copyfile(
                    OUT.parent / "1.5B/adapter_config.json", root / "adapter_config.json"
                )
            else:
                model.peft.save_pretrained(
                    root, save_embedding_layers=False, safe_serialization=True
                )
        keep(epoch + 1, 0)
    chosen = load_file(root / "adapter_model.safetensors")
    if compact:
        model.load(chosen)
    else:
        set_peft_model_state_dict(model.peft, chosen)
    z = evaluate(test)
    linear = linear_control([rows[i][1] for i in train], [rows[i][1] for i in test], labels[train])
    target = labels[test]
    with (root / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["doi", "year", "label", "prediction", "control", *["score_" + v for v in fields]]
        )
        for i, a, b in zip(test, z, linear):
            writer.writerow(
                [rows[i][0], rows[i][3], rows[i][2], a.argmax(), b.argmax(), *a.tolist()]
            )
    rev, sha = MODELS[SIZE]
    report = dict(
        fields=fields,
        seed=SEED,
        train=n,
        validation=m,
        test=t,
        base="Qwen/Qwen2.5-1.5B-Instruct",
        revision=rev,
        weights_sha256=sha,
        implementation="cpu_qwen" if compact else "PEFT",
        parameters=model.total,
        trainable=model.trainable,
        publication_sha256=digest(ATLAS / "publications.json"),
        history=history,
        selected_epoch=selected,
        accuracy_gain_interval=paired(target, z, linear),
        adapter=quality(target, z),
        linear=quality(target, linear),
    )
    config = json.loads((root / "adapter_config.json").read_text())
    config["base_model_name_or_path"] = report["base"]
    config["revision"] = rev
    (root / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    report["hashes"] = {
        name: digest(root / name)
        for name in ["adapter_config.json", "adapter_model.safetensors", "predictions.csv"]
    }
    (root / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "test",
        report["adapter"]["accuracy"],
        report["linear"]["accuracy"],
        report["accuracy_gain_interval"],
        flush=True,
    )


def publish(root):
    report = json.loads((root / "metrics.json").read_bytes())
    if digest(ATLAS / "publications.json") != report["publication_sha256"]:
        raise ValueError("Catalog changed")
    OUT.mkdir(exist_ok=True, parents=True)
    for filename in ["adapter_config.json", "adapter_model.safetensors", "predictions.csv"]:
        if digest(root / filename) != report["hashes"][filename]:
            raise ValueError(filename)
        shutil.copyfile(root / filename, OUT / filename)
    shutil.copyfile(root / "metrics.json", ATLAS / "topics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.publish:
        publish(args.cache)
    else:
        # The cache is a single training run. Avoid simultaneous writers and
        # never overwrite an already evaluated test set on a scheduler retry.
        import fcntl

        args.cache.mkdir(parents=True, exist_ok=True)
        with (args.cache / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (args.cache / "metrics.json").exists():
                parser.error("Run already evaluated. Use --publish or a new cache directory.")
            if args.epochs < 1 or args.threads < 1:
                parser.error("Positive epoch and thread counts required.")
            fit(args.base, args.cache, args.epochs, args.threads, args.compact)
