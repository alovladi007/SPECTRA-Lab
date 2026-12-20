"""Train an auditable title-only classifier and export its complete browser weights.

Only the 2,880 training titles determine vocabulary and IDF. Choose regularization
and temperature on the 384 validation titles. The previous 720-paper test set
is reused for descriptive evaluation and is not a new prospective experiment.
"""

from __future__ import annotations

import base64
from collections import Counter
import json
import re
import unicodedata

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

from research.alexandria import digest
from research.publications import SEARCHES
from research.sources import ATLAS
from research.topics import cohort

STOP = frozenset(
    "a an and are as at based by effect effects for from in into of on or study the to using via with through analysis new high low improved".split()
)


def words(text):
    clean = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", text)).lower()
    return [w for w in re.findall(r"[a-z0-9]{2,}", clean) if w not in STOP]


def features(text):
    for w in words(text):
        yield "=" + w
        chars = "_" + w + "_"
        for size in (3, 4):
            for i in range(len(chars) - size + 1):
                yield chars[i : i + size]


def encode(coef):
    scale = np.max(abs(coef)) / 127
    a = np.rint(coef / scale).astype("i1")
    return base64.b64encode(a.T.copy().tobytes()).decode(), float(scale)


def portable(model):
    """Match the signed 8-bit representation and IDF stored for local inference."""
    coef = model.coef_
    packed, scale = encode(coef)
    weights = np.frombuffer(base64.b64decode(packed), dtype="i1").reshape(coef.T.shape) * scale
    return packed, scale, weights


def score_summary(p, y):
    order = np.argsort(-p, kind="stable", axis=1)
    return dict(
        n=len(y),
        correct=int(np.sum(order[:, 0] == y)),
        top3=int(np.sum((order[:, :3] == y[:, None]).any(axis=1))),
        macro_f1=float(f1_score(y, order[:, 0], average="macro")),
        log_loss=float(log_loss(y, p, labels=list(range(p.shape[1])))),
    )


def route():
    fields, parts = cohort()
    raw = json.loads((ATLAS / "publications.json").read_bytes())
    positions = {row[0]: i for i, row in enumerate(raw["records"])}
    if fields != raw["sections"]:
        raise ValueError("Label order changed")
    vec = TfidfVectorizer(analyzer=features, sublinear_tf=True, min_df=4, max_df=0.7)
    x, v, test = [[r[1] for r in part] for part in parts]
    y, yv, yt = [np.asarray([r[2] for r in part]) for part in parts]
    train = vec.fit_transform(x)
    valid = vec.transform(v)
    candidates = []
    for c in (1.0, 4.0, 16.0):
        clf = LogisticRegression(C=c, max_iter=500, tol=1e-7).fit(train, y)
        packed, scale, w = portable(clf)
        logits = valid @ w + clf.intercept_
        result = minimize_scalar(
            lambda t: log_loss(yv, softmax(logits / t, axis=1)),
            bounds=(0.15, 3.0),
            method="bounded",
        )
        if not result.success:
            raise ValueError("Temperature fit failed")
        candidates.append((result.fun, c, float(result.x), packed, scale, w, clf))
    _, c, temp, packed, scale, weights, clf = min(candidates, key=lambda t: t[0])
    xt = vec.transform(test)
    probs = softmax((xt @ weights + clf.intercept_) / temp, axis=1)
    validation = softmax((valid @ weights + clf.intercept_) / temp, axis=1)

    def known(text):
        tokens = set(words(text))
        return sum("=" + s in vec.vocabulary_ for s in tokens)

    trace = []
    for row, p in zip(parts[2], probs):
        first = int(p.argmax())
        trace.append([positions[row[0]], row[2], first, round(float(p[first]), 9), known(row[1])])
    # Mask the union, never the class-specific query (which would leak labels).
    mask = sorted({w for group in SEARCHES.values() for query in group for w in words(query)})
    tokens = [words(title) for title in test]
    kept = [[w for w in seq if w not in mask] for seq in tokens]

    def evaluate_mask(sequences):
        matrix = vec.transform([" ".join(seq) for seq in sequences])
        pred = (matrix @ weights + clf.intercept_).argmax(axis=1)
        valid = matrix.getnnz(axis=1) > 0
        return np.where(valid, pred, -1)

    masked = evaluate_mask(kept)
    seed = 39471
    rng = np.random.default_rng(seed)
    control = []
    for _ in range(128):
        # Draw positions without replacement, preserving each title's retained length.
        random_subset = [
            rng.choice(seq, size=len(left), replace=False) for seq, left in zip(tokens, kept)
        ]
        control.append(int((evaluate_mask(random_subset) == yt).sum()))
    shared = Counter(" ".join(words(t)) for t in x + v)
    overlap = sum(shared[" ".join(words(t))] > 0 for t in test)
    return dict(
        source_sha256=digest(ATLAS / "publications.json"),
        fields=fields,
        stop=sorted(STOP),
        terms=vec.get_feature_names_out().tolist(),
        idf=vec.idf_.tolist(),
        bias=clf.intercept_.tolist(),
        scale=scale,
        weights=packed,
        temperature=temp,
        regularization=c,
        candidates=[dict(c=c, temperature=t, loss=a) for a, c, t, *rest in candidates],
        validation=score_summary(validation, yv),
        test=score_summary(probs, yt),
        train=len(y),
        stress=dict(
            mask=mask,
            masked=masked.tolist(),
            correct=int((masked == yt).sum()),
            empty=int((masked == -1).sum()),
            seed=seed,
            control=control,
        ),
        decisions=trace,
        overlap=overlap,
        quantized_top1_changes=int((probs.argmax(axis=1) != clf.predict(xt)).sum()),
    )


if __name__ == "__main__":
    report = route()
    print(
        {
            k: v
            for k, v in report.items()
            if k not in {"terms", "idf", "weights", "decisions", "bias", "stop"}
        }
    )
    (ATLAS / "title_router.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    )
