"""Fit a small latent semantic index on titles. Store int8 row projections for the browser."""

import base64
import json
import re
import unicodedata

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from research.alexandria import digest
from research.sources import ATLAS

STOP = set(
    "a an the of by for in and with to as on from is a at using via toward or into based its study effect effects approach characterization investigation development".split()
)


def words(s):
    text = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", s)).lower()
    return [t for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1 and t not in STOP]


def pack(arr):
    quant = np.rint(arr * 127).clip(-127, 127).astype("int8")
    back = normalize(quant.astype(float))
    cos = (back * arr).sum(axis=1)
    return base64.b64encode(quant.tobytes()).decode(), np.percentile(cos, [1, 50, 99]).tolist()


def build():
    src = ATLAS / "publications.json"
    records = json.loads(src.read_bytes())["records"]
    vec = TfidfVectorizer(analyzer=words, min_df=3, max_features=12000, sublinear_tf=True)
    x = vec.fit_transform(r[1] for r in records)
    model = TruncatedSVD(n_components=64, n_iter=8, random_state=17)
    docs = normalize(model.fit_transform(x))
    data, quality = pack(docs)
    report = dict(
        publication_sha256=digest(src),
        stop=sorted(STOP),
        components=model.n_components,
        vocabulary=vec.get_feature_names_out().tolist(),
        idf=vec.idf_.round(5).tolist(),
        vectors=data,
        cosine_check=quality,
        explained=float(model.explained_variance_ratio_.sum()),
    )
    # Reduce the projection matrix overhead. Scaled int16 preserves weak but useful weights.
    report["basis"] = base64.b64encode(
        np.rint(model.components_.T * 32767).astype("<i2").tobytes()
    ).decode()
    print(x.shape, quality, report["explained"], flush=True)
    (ATLAS / "latent.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    build()
