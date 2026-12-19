import argparse
import yaml
from array import array
import json
import os

from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from app.utils.data_utils import sft_collate
from app.utils.logging_utils import log_section, info


class Pairs(Dataset):
    """Keep only line offsets in memory. Each worker opens its own input handle."""

    def __init__(self, path):
        self.path = path
        self.offsets = array("Q")
        self.stream = None
        self.pid = None
        with open(path, "rb") as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(start)
        if not self.offsets:
            raise ValueError(f"No training pairs in {path}")

    def __len__(self):
        return len(self.offsets)

    def __getstate__(self):
        return dict(self.__dict__, stream=None, pid=None)

    def __getitem__(self, idx):
        if self.pid != os.getpid():
            if self.stream is not None:
                self.stream.close()
            self.stream = open(self.path, "rb")
            self.pid = os.getpid()
        self.stream.seek(self.offsets[idx])
        return json.loads(self.stream.readline())


def training_sets(cfg):
    """Reserve the chemical-system test partition for independent evaluation."""
    if "atlas" in cfg:
        from app.ml.rlhf.atlas_pairs import AtlasPairs

        if "train_file" in cfg or "val_file" in cfg:
            raise ValueError("Choose either atlas or file inputs")
        src = cfg["atlas"].copy()
        mode = src.pop("mode", "individual")
        if mode == "contrast":
            from app.ml.rlhf.contrast import Contrasts

            reader = Contrasts
        elif mode == "individual":
            reader = AtlasPairs
        else:
            raise ValueError("Unsupported evidence mode")
        if set(src) - {"database", "index", "train_limit", "validation_limit"}:
            raise ValueError("Unsupported atlas selection")
        train = reader(src["database"], src["index"], "train", limit=src.get("train_limit"))
        validation = reader(
            src["database"],
            src["index"],
            "validation",
            limit=src.get("validation_limit"),
            verified=True,
        )
        return train, validation
    if os.path.samefile(cfg["train_file"], cfg["val_file"]):
        raise ValueError("Use separate training and validation data")
    return Pairs(cfg["train_file"]), Pairs(cfg["val_file"])


def adapt(model, cfg):
    if not cfg.get("lora"):
        return model
    from peft import LoraConfig, get_peft_model

    settings = cfg["lora"]
    return get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=settings["rank"],
            lora_alpha=settings["alpha"],
            lora_dropout=settings.get("dropout", 0.0),
            target_modules=settings["targets"],
            bias="none",
            revision=cfg.get("revision"),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    with open(args.config) as config:
        cfg = yaml.safe_load(config)
    train, validation = training_sets(cfg)
    if cfg.get("deepspeed") and cfg.get("fsdp"):
        raise ValueError("Select a single distributed backend")
    if cfg.get("packing"):
        raise ValueError("Packed examples are not supported by the response mask")

    log_section("SFT")
    model_id = cfg["model_id"]
    load = dict(
        revision=cfg.get("revision"),
        local_files_only=cfg.get("local_files_only", False),
        trust_remote_code=False,
    )
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, **load)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    extra_kwargs = {}
    if cfg.get("deepspeed"):
        extra_kwargs["deepspeed"] = cfg["deepspeed"]
    if cfg.get("fsdp"):
        extra_kwargs["fsdp"] = cfg["fsdp"]
    if cfg.get("fsdp_config"):
        extra_kwargs["fsdp_config"] = cfg["fsdp_config"]
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg.get("eval_batch_size", cfg["batch_size"]),
        prediction_loss_only=True,
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if cfg.get("gradient_checkpointing") else None
        ),
        bf16=cfg.get("bf16", False),
        seed=cfg.get("seed", 42),
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"],
        fp16=cfg.get("fp16", False),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        **extra_kwargs,
    )

    # Initialize TrainingArguments before loading weights so ZeRO-3 can partition them.
    if cfg.get("bf16"):
        import torch

        load["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True, **load)
    if cfg.get("gradient_checkpointing"):
        model.config.use_cache = False
    from transformers import set_seed

    set_seed(training_args.seed)
    model = adapt(model, cfg)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        processing_class=tok,
        data_collator=lambda ex: sft_collate(ex, tok, cfg["max_length"]),
    )
    trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))
    trainer.save_model(cfg["output_dir"])
    info(f"Saved SFT policy to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
