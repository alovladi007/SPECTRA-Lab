"""Compare the streamed forward pass to PEFT on unpadded single prompts."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from research.cache_lm import Cached
from research.gap_lm import prompt
from research.score import HOME, load

SAMPLES = [("Si", 227), ("GaN", 186), ("Al2O3", 167), ("SnTe", 225), ("W", 229), ("GaAs", 216)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("size", choices=["0.5B", "1.5B"])
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = HOME / args.size
    cfg = json.loads((folder / "adapter_config.json").read_text())
    rows = [(str(i), prompt(*v)) for i, v in enumerate(SAMPLES)]
    model = Cached(args.base, args.size, len(cfg["layers_to_transform"]))
    with tempfile.TemporaryDirectory() as tmp:
        model.cache(rows, Path(tmp), 1)
        model.adapter()
        set_peft_model_state_dict(model.peft, load_file(folder / "adapter_model.safetensors"))
        streamed = model.score(range(len(rows)), 1)
        model.peft.save_pretrained(tmp, save_embedding_layers=False, safe_serialization=True)
        assert (
            load_file(Path(tmp) / "adapter_model.safetensors").keys()
            == load_file(folder / "adapter_model.safetensors").keys()
        )
    print("streamed", streamed, flush=True)
    del model
    gc.collect()
    baseline = load(args.base, args.size)
    direct = baseline.scores([r[1] for r in rows], batch=1)
    print("direct", direct, flush=True)
    assert max(abs(a - b) for a, b in zip(direct, streamed)) < 1e-5


if __name__ == "__main__":
    main()
