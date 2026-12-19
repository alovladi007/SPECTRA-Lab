# Qwen2.5-1.5B-Instruct

Original model by the Qwen team at Alibaba Cloud under the [Apache License 2.0](LICENSE).

[Source checkpoint and model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

SPECTRA uses the instruction-tuned checkpoint as the frozen base for the 1.5B screening and title routing adapters. The files include the original tokenizer, configuration, generation settings and license. The 3,087,467,144-byte model.safetensors file is split for storage. Joining the numbered parts in ascending order gives the original bytes, without quantization or parameter changes. The complete SHA-256 is `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`.

From the root of this checkout, run `python -m research.restore_assets model --offline`. The command checks every part and restores the six files under `data-local/base-medium`. The trained adapters are stored separately in `research/models`.
