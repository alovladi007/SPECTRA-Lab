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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    with open(args.config) as config:
        cfg = yaml.safe_load(config)
    if os.path.samefile(cfg["train_file"], cfg["val_file"]):
        raise ValueError("Use separate training and validation data")
    train = Pairs(cfg["train_file"])
    validation = Pairs(cfg["val_file"])

    log_section("SFT")
    model_id = cfg["model_id"]
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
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
    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        processing_class=tok,
        data_collator=lambda ex: sft_collate(ex, tok, cfg["max_length"]),
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    info(f"Saved SFT policy to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
