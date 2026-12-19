# Qwen2.5-0.5B-Instruct

Original model by the Qwen team at Alibaba Cloud under the [Apache License 2.0](LICENSE).

[Source checkpoint and model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

SPECTRA uses the instruction-tuned checkpoint as the frozen base for the 0.5B screening adapter. The files include the original tokenizer, configuration, generation settings and license. The 988,097,824-byte model.safetensors file is split for storage. Joining the numbered parts in ascending order gives the original bytes, without quantization or parameter changes. The complete SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

From the root of this checkout, run `python -m research.restore_assets small --offline`. The command checks every part and restores the six files under `data-local/base-small`. The trained adapters are stored separately in `research/models`.
