"""Narrow CPU Qwen2.5 implementation for local screening under memory pressure.

The only supported checkpoint is the pinned, tied-embedding 1.5B model.
No Python from the weight directory is evaluated. Unpadded causal batches
only. Uses standard query and value LoRA tensors readable by PEFT.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import random

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from research.weights import verify


class LocalTokens:
    def __init__(self, base):
        self.raw = Tokenizer.from_file(str(base / "tokenizer.json"))

    def encode(self, text, add_special_tokens=False):
        return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.raw.decode(ids, skip_special_tokens=skip_special_tokens)


def normalize(x, w):
    value = x.float()
    return w * (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rotate(x, cs, sn):
    a, b = x.chunk(2, -1)
    return x * cs + torch.cat((-b, a), dim=-1) * sn


class Compact:
    def __init__(self, base, choices):
        verify(base, "1.5B")
        self.tokenizer = LocalTokens(base)
        self.weights = base / "model.safetensors"
        ids = [self.tokenizer.encode(" " + x) for x in choices]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Single-token answers required")
        with safe_open(self.weights, framework="pt", device="cpu") as f:
            self.head = f.get_tensor("model.embed_tokens.weight")[[row[0] for row in ids]].clone()
            self.norm = f.get_tensor("model.norm.weight").clone()
            self.total = sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
            self.layers = [
                {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
                for prefix in (f"model.layers.{i}." for i in range(28))
            ]
        self.params = {}
        for i in range(24, 28):
            for proj in ["q_proj", "v_proj"]:
                weight = self.layers[i][f"self_attn.{proj}.weight"]
                prefix = f"base_model.model.model.layers.{i}.self_attn.{proj}."
                a = torch.empty(8, weight.shape[1])
                torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.params[prefix + "lora_A.weight"] = torch.nn.Parameter(a)
                self.params[prefix + "lora_B.weight"] = torch.nn.Parameter(
                    torch.zeros(weight.shape[0], 8)
                )
        self.trainable = sum(x.numel() for x in self.params.values())

    def load(self, state):
        if set(state) != set(self.params):
            raise ValueError("Wrong LoRA tensor set")
        with torch.no_grad():
            for k, v in self.params.items():
                if state[k].shape != v.shape or not torch.isfinite(state[k]).all():
                    raise ValueError("Invalid adapter tensor")
                v.copy_(state[k])

    def embed(self, ids):
        with safe_open(self.weights, framework="pt", device="cpu") as f:
            return f.get_tensor("model.embed_tokens.weight")[torch.tensor(ids)]

    def forward(self, x, lo, hi):
        batch, length, _ = x.shape
        inv = 1 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
        angles = torch.outer(torch.arange(length).float(), inv).repeat(1, 2)
        cs = angles.cos().to(x.dtype)
        sn = angles.sin().to(x.dtype)
        for i in range(lo, hi):
            layer = self.layers[i]
            z = normalize(x, layer["input_layernorm.weight"])
            inputs = []
            for proj in ("q_proj", "k_proj", "v_proj"):
                name = f"self_attn.{proj}."
                h = F.linear(z, layer[name + "weight"], layer[name + "bias"])
                if i >= 24 and proj != "k_proj":
                    part = f"base_model.model.model.layers.{i}." + name
                    update = F.linear(
                        F.linear(z.float(), self.params[part + "lora_A.weight"]),
                        self.params[part + "lora_B.weight"],
                    )
                    h = (h + 2 * update).to(x.dtype)
                inputs.append(h.view(batch, length, -1, 128).transpose(1, 2))
            q, k, v = inputs
            q = rotate(q, cs, sn)
            k = rotate(k, cs, sn).repeat_interleave(6, dim=1)
            v = v.repeat_interleave(6, dim=1)
            h = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
            h = h.transpose(1, 2).reshape(batch, length, -1)
            x = x + F.linear(h, layer["self_attn.o_proj.weight"])
            z = normalize(x, layer["post_attention_layernorm.weight"])
            gate = F.silu(F.linear(z, layer["mlp.gate_proj.weight"]))
            x = x + F.linear(
                gate * F.linear(z, layer["mlp.up_proj.weight"]), layer["mlp.down_proj.weight"]
            )
        return x

    def project(self, x):
        h = self.forward(x, 24, 28)
        return F.linear(normalize(h[:, -1], self.norm), self.head).float()

    @torch.no_grad()
    def direct(self, text):
        ids = self.tokenizer.encode(text)
        if not 1 <= len(ids) <= 512:
            raise ValueError("Expected a short title or formula prompt")
        return self.project(self.forward(self.embed([ids]), 0, 24))[0]

    @torch.no_grad()
    def cache(self, rows, folder):
        path = folder / "cache.safetensors"
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            ids = self.tokenizer.encode(row[1])
            groups[len(ids)].append((i, ids))
        fingerprint = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
        if not path.exists():
            print("Creating frozen 24-layer prefix", flush=True)
            values = {str(n): self.embed([ids for _, ids in items]) for n, items in groups.items()}
            for k in range(24):
                for tensor in values.values():
                    for batch in tensor.split(12):
                        batch.copy_(self.forward(batch, k, k + 1))
                print("frozen", k + 1, flush=True)
            tmp = path.with_suffix(".tmp")
            save_file(values, tmp, metadata={"depth": "24", "cohort": fingerprint})
            tmp.replace(path)
            del values
        with safe_open(path, framework="pt", device="cpu") as f:
            if f.metadata() != {"depth": "24", "cohort": fingerprint} or set(f.keys()) != set(
                map(str, groups)
            ):
                raise ValueError("Incompatible frozen prefix")
            self.state = {n: f.get_tensor(str(n)) for n in groups}
        self.mapping = {i: (n, j) for n, items in groups.items() for j, (i, _) in enumerate(items)}
        for n, items in groups.items():
            if self.state[n].shape != (len(items), n, 1536):
                raise ValueError("Wrong prefix dimensions")

    def logits(self, pick):
        n = self.mapping[pick[0]][0]
        return self.project(self.state[n][[self.mapping[i][1] for i in pick]])

    def batches(self, indices, batch, shuffle=False):
        groups = defaultdict(list)
        for i in indices:
            groups[self.mapping[i][0]].append(i)
        jobs = []
        for group in groups.values():
            if shuffle:
                random.shuffle(group)
            jobs.extend(group[i : i + batch] for i in range(0, len(group), batch))
        if shuffle:
            random.shuffle(jobs)
        return jobs


class AdamW:
    """Decoupled decay, bias-corrected moments and a single global norm bound."""

    def __init__(self, params):
        self.params = params
        self.state = {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in params.items()}
        self.t = 0

    @torch.no_grad()
    def step(self, lr=0.00028):
        norm = torch.stack([p.grad.norm() for p in self.params.values()]).norm()
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite gradient")
        clip = min(1, 1 / (float(norm) + 1e-6))
        self.t += 1
        for key, p in self.params.items():
            m, v = self.state[key]
            g = p.grad * clip
            m.lerp_(g, 0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            denom = v.sqrt().div_(math.sqrt(1 - 0.999**self.t)).add_(1e-8)
            p.mul_(1 - lr * 0.01).addcdiv_(m, denom, value=-lr / (1 - 0.9**self.t))
            p.grad = None
