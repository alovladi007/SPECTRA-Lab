"""Score local titles with the 12-way adapter. Display top classes and matching DOI links."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import tempfile
import contextlib
import sys

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS
from research.topics import OUT, LETTERS, DEPTH, SIZE, prompt, head
from research.weights import verify


def check(base):
    verify(base, SIZE)
    report = json.loads((ATLAS / "topics.json").read_bytes())
    if report["publication_sha256"] != digest(ATLAS / "publications.json"):
        raise ValueError("Unexpected catalog")
    for name in ["adapter_model.safetensors", "adapter_config.json", "predictions.csv"]:
        if report["hashes"][name] != digest(OUT / name):
            raise ValueError("Adapter release mismatch")
    return report


def stream(base, titles):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from research.cache_lm import Cached
    import torch

    model = Cached(base, SIZE, DEPTH)
    head(model)
    rows = [(i, prompt(model.tokenizer, title)) for i, title in enumerate(titles)]
    with (
        tempfile.TemporaryDirectory() as scratch,
        contextlib.redirect_stdout(sys.stderr),
        torch.no_grad(),
    ):
        model.cache(rows, Path(scratch), 8)
        model.adapter()
        set_peft_model_state_dict(model.peft, load_file(OUT / "adapter_model.safetensors"))
        model.peft.eval()
        return np.stack([model.logits([i]).softmax(-1)[0].numpy() for i in range(len(rows))])


def direct(base, titles):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(net, OUT, local_files_only=True)
    model.eval()
    ids = [tok.encode(" " + x, add_special_tokens=False)[0] for x in LETTERS]
    result = []
    with torch.no_grad():
        for title in titles:
            tokens = tok(prompt(tok, title), add_special_tokens=False, return_tensors="pt")
            logits = model(**tokens, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
            result.append(logits.softmax(-1).numpy())
    return np.stack(result)


def compact(base, titles):
    from safetensors.torch import load_file
    from research.cpu_qwen import Compact

    model = Compact(base, LETTERS)
    model.load(load_file(OUT / "adapter_model.safetensors"))
    return np.stack(
        [model.direct(prompt(model.tokenizer, title)).softmax(-1).numpy() for title in titles]
    )


def related(titles, probs, records, fields):
    """Restrict the adapter to routing. Retrieve genuine titles and identifiers from the index."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32
    )
    corpus = vec.fit_transform(r[1] for r in records)
    scores = vec.transform(titles) @ corpus.T
    result = []
    for i, (title, p) in enumerate(zip(titles, probs)):
        raw = scores[[i]].toarray().ravel()
        routes = dict(zip(fields, map(float, p)))
        prior = np.array([max(routes[a] for a in r[-1]) for r in records])
        weighted = raw * (0.75 + 0.25 * prior)
        order = np.argsort(-weighted, kind="stable")
        links = []
        for j in order:
            doi, t, year, _, _, tags = records[j]
            if raw[j] <= 0 or len(links) >= 5:
                break
            if re.sub(r"\W", "", title.casefold()) == re.sub(r"\W", "", t.casefold()):
                continue
            links.append(dict(title=t, year=year, doi=doi, tags=tags, cosine=float(raw[j])))
        result.append(
            dict(
                query=title,
                model_scores=sorted(routes.items(), key=lambda x: -x[1])[:3],
                references=links,
            )
        )
    return result


def main():
    import torch
    import gc

    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("queries", nargs="+")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--compact", action="store_true")
    options.add_argument("--stream", action="store_true")
    options.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if len(args.queries) > 64 or any(not q.strip() or len(q) > 600 for q in args.queries):
        parser.error("Use 1 to 64 nonempty titles of at most 600 characters each")
    torch.set_num_threads(2)
    report = check(args.base)
    if args.compact:
        p = compact(args.base, args.queries)
    elif args.stream or args.compare:
        p = stream(args.base, args.queries)
        gc.collect()
        if args.compare:
            baseline = direct(args.base, args.queries)
            print("Maximum absolute difference", np.max(abs(p - baseline)), file=sys.stderr)
            np.testing.assert_allclose(p, baseline, rtol=0, atol=1.0e-5)
            gc.collect()
            minimal = compact(args.base, args.queries)
            print(
                "Compact maximum absolute difference",
                np.max(abs(minimal - baseline)),
                file=sys.stderr,
            )
            np.testing.assert_allclose(minimal, baseline, rtol=0, atol=1.0e-5)
    else:
        p = direct(args.base, args.queries)
    catalog = json.loads((ATLAS / "publications.json").read_bytes())
    if report["fields"] != catalog["sections"]:
        raise ValueError("Label mismatch")
    print(
        json.dumps(
            dict(
                method="Qwen LoRA constrained area scores and TF-IDF retrieval",
                limits="Title-only. Uncalibrated. The adapter sees up to 22 title tokens. Read each paper before citing it.",
                results=related(args.queries, p, catalog["records"], report["fields"]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
