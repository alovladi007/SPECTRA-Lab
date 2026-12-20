"""Check archived Qwen tensor layouts against all three SPECTRA adapters.

Reads the verified first checkpoint part and configuration per model. For the
entire model payload, also run research.restore_assets --audit. No tensor is
evaluated and no model code is loaded.
"""

import argparse
import json
import math
from pathlib import Path
import struct

from research.restore_assets import MANIFEST, ROOT, checked_part, source
from research.weights import MODELS


def layout(data, size):
    if len(data) < 8:
        raise ValueError("Missing safetensors length")
    end = 8 + struct.unpack("<Q", data[:8])[0]
    if not 8 < end <= len(data):
        raise ValueError("Incomplete safetensors header")
    tensors = json.loads(data[8:end])
    tensors.pop("__metadata__", None)
    position = 0
    for spec in sorted(tensors.values(), key=lambda t: t["data_offsets"][0]):
        width = {"BF16": 2, "F32": 4}.get(spec["dtype"])
        if not width or any(type(v) is not int or v < 1 for v in spec["shape"]):
            raise ValueError("Invalid tensor type or extent")
        length = width * math.prod(spec["shape"])
        if spec["data_offsets"] != [position, position + length]:
            raise ValueError("Noncontiguous or inconsistent tensor range")
        position += length
    if not tensors or position + end != size:
        raise ValueError("Header and archived size disagree")
    return tensors


def check_shapes(tensors, expected, dtype):
    if tensors.keys() != expected.keys():
        raise ValueError("Unexpected tensor names")
    for name, shape in expected.items():
        if tensors[name]["shape"] != shape or tensors[name]["dtype"] != dtype:
            raise ValueError(f"Incompatible tensor {name}")


def base_shapes(config):
    hidden = config["hidden_size"]
    middle = config["intermediate_size"]
    heads = config["num_attention_heads"]
    kv = config["num_key_value_heads"] * (hidden // heads)
    if (
        config["model_type"] != "qwen2"
        or not config["tie_word_embeddings"]
        or hidden % heads
        or heads % config["num_key_value_heads"]
    ):
        raise ValueError("Not the expected tied Qwen2 checkpoint")
    shapes = {
        "model.embed_tokens.weight": [config["vocab_size"], hidden],
        "model.norm.weight": [hidden],
    }
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}."
        shapes[prefix + "input_layernorm.weight"] = [hidden]
        shapes[prefix + "post_attention_layernorm.weight"] = [hidden]
        shapes[prefix + "mlp.gate_proj.weight"] = [middle, hidden]
        shapes[prefix + "mlp.up_proj.weight"] = [middle, hidden]
        shapes[prefix + "mlp.down_proj.weight"] = [hidden, middle]
        shapes[prefix + "self_attn.o_proj.weight"] = [hidden, hidden]
        for proj, width in [("q", hidden), ("k", kv), ("v", kv)]:
            name = prefix + f"self_attn.{proj}_proj."
            shapes[name + "weight"] = [width, hidden]
            shapes[name + "bias"] = [width]
    return shapes


def adapter_shapes(base, layers, config, size):
    if (
        config["revision"] != MODELS[size][0]
        or config["base_model_name_or_path"] != f"Qwen/Qwen2.5-{size}-Instruct"
        or config["peft_type"] != "LORA"
        or not config["inference_mode"]
        or config["r"] != 8
        or config["lora_alpha"] != 16
        or set(config["target_modules"]) != {"q_proj", "v_proj"}
        or config["layers_to_transform"] != list(layers)
    ):
        raise ValueError("Unexpected adapter configuration")
    shapes = {}
    for i in layers:
        for proj in config["target_modules"]:
            name = f"model.layers.{i}.self_attn.{proj}."
            out_dim, in_dim = base[name + "weight"]
            prefix = "base_model.model." + name
            shapes[prefix + "lora_A.weight"] = [config["r"], in_dim]
            shapes[prefix + "lora_B.weight"] = [out_dim, config["r"]]
    return shapes


def check(manifest, fetch):
    items = {r["name"]: r for r in manifest["files"]}
    for size, count, depth in [("0.5B", 24, 6), ("1.5B", 28, 4)]:
        group = "qwen-" + size.lower() + "/"
        base = items[group + "model.safetensors"]
        cfg = items[group + "config.json"]
        if base["sha256"] != MODELS[size][1] or len(cfg["parts"]) != 1:
            raise ValueError("Unexpected model revision")
        config = json.loads(checked_part(fetch, *cfg["parts"][0]))
        if config["num_hidden_layers"] != count:
            raise ValueError("Unexpected layer count")
        expected = base_shapes(config)
        tensors = layout(checked_part(fetch, *base["parts"][0]), base["size"])
        check_shapes(tensors, expected, "BF16")
        print(size, len(tensors), "base tensors", sum(map(math.prod, expected.values())), "values")
        for target in [size, "topics"] if size == "1.5B" else [size]:
            folder = ROOT / "research" / "models" / target
            desc = json.loads((folder / "adapter_config.json").read_bytes())
            adapted = adapter_shapes(expected, range(count - depth, count), desc, size)
            raw = (folder / "adapter_model.safetensors").read_bytes()
            check_shapes(layout(raw, len(raw)), adapted, "F32")
            print(
                target,
                len(adapted),
                "compatible adapter tensors",
                sum(map(math.prod, adapted.values())),
                "values",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_bytes())
    check(manifest, source(args.source.resolve(), manifest["revision"], args.offline))
