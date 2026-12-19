"""Exercise the existing SFT trainer on a generated, local tiny model."""

import json
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, GPT2LMHeadModel, GPT2Config
import yaml
from app.ml.rlhf.train_sft import Pairs, main
from app.utils.data_utils import sft_collate


def toy():
    raw = Tokenizer(
        models.WordLevel(
            {"<end>": 0, "<unk>": 1, "silicon": 2, "gap": 3, "eV": 4, "energy": 5},
            unk_token="<unk>",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<end>", eos_token="<end>", unk_token="<unk>"
    )


EXAMPLES = [
    dict(prompt="silicon gap", response="eV"),
    dict(prompt="gap", response="energy energy energy"),
]


@pytest.mark.parametrize("side", ["left", "right"])
def test_response_and_eos_survive(side):
    tok = toy()
    tok.padding_side = side
    batch = sft_collate(EXAMPLES, tok)
    mask = batch["labels"] != -100
    assert batch["labels"][mask].tolist() == [4, 0, 5, 5, 5, 0]
    assert not mask[batch["attention_mask"] == 0].any()
    assert batch["attention_mask"].min() == 0
    assert torch.equal(batch["input_ids"][mask], batch["labels"][mask])
    with pytest.raises(ValueError):
        sft_collate(EXAMPLES, tok, max_length=2)
    with pytest.raises(ValueError):
        sft_collate([dict(prompt="gap", response="")], tok)


def test_train_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    inp, out = tmp_path / "tiny", tmp_path / "out"
    toy().save_pretrained(inp)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=6,
            n_positions=32,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=0,
            eos_token_id=0,
        )
    ).save_pretrained(inp)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text("\n\n".join(map(json.dumps, EXAMPLES)))
    val.write_text(json.dumps(dict(prompt="gap", response="energy")))
    d = Pairs(train)
    assert len(d) == 2 and d[1] == EXAMPLES[1] and d[0] == EXAMPLES[0]
    config = tmp_path / "sft.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                model_id=str(inp),
                output_dir=str(out),
                train_file=str(train),
                val_file=str(val),
                lr=0.001,
                epochs=1,
                batch_size=2,
                grad_accum=1,
                max_length=32,
            )
        )
    )
    monkeypatch.setattr(sys, "argv", ["train_sft", "--config", str(config)])
    main()
    assert (out / "model.safetensors").exists()
    state = json.loads((out / "checkpoint-1/trainer_state.json").read_text())
    assert any(row.get("eval_loss", 0) > 0 for row in state["log_history"])


def test_no_truncation():
    tok = toy()
    size = sft_collate(EXAMPLES[1:], tok)["labels"].shape[1]
    with pytest.raises(ValueError, match="complete"):
        sft_collate(EXAMPLES[1:], tok, size - 1)


def test_atlas_train_cpu(tmp_path, monkeypatch):
    """One optimizer step on rows with the same schema as the production release."""
    from app.ml.rlhf import atlas_pairs as source
    from app.ml.rlhf.train_sft import training_sets
    from research.tests.test_atlas_qa import make_database
    import functools

    dataset = make_database(tmp_path)
    digest = source.sha(dataset)
    index = tmp_path / "index"
    source.prepare(dataset, index, expected=digest)
    monkeypatch.setattr(source, "AtlasPairs", functools.partial(source.AtlasPairs, expected=digest))
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    inp, out = tmp_path / "tiny", tmp_path / "out"
    toy().save_pretrained(inp)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=6,
            n_positions=256,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=0,
            eos_token_id=0,
        )
    ).save_pretrained(inp)
    cfg = dict(
        model_id=str(inp),
        output_dir=str(out),
        atlas=dict(database=str(dataset), index=str(index), train_limit=2, validation_limit=1),
        lr=0.001,
        epochs=1,
        batch_size=2,
        grad_accum=1,
        max_length=256,
        lora=dict(targets=["c_attn"], rank=2, alpha=4),
        gradient_checkpointing=True,
        local_files_only=True,
    )
    with pytest.raises(ValueError):
        training_sets(dict(cfg, train_file="unused.jsonl"))
    with pytest.raises(ValueError):
        training_sets(dict(cfg, atlas=dict(cfg["atlas"], test_limit=100)))
    config = tmp_path / "sft.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train_sft", "--config", str(config)])
    main()
    assert (out / "adapter_model.safetensors").is_file()
    state = json.loads((out / "checkpoint-1/trainer_state.json").read_text())
    assert any(row.get("eval_loss", 0) > 0 for row in state["log_history"])
