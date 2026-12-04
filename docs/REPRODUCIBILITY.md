# Research reproduction and model card

## Inputs and partitions

Use a UTF-8 CSV with `comment,label,split` and an optional pseudonymous `group`. Supported splits are `train`, `validation` and `test`. All four labels must occur in each split. Preassign partitions by community, thread, author or time where that metadata is available. Keep the test corpus outside model selection.

The preflight rejects contradictory normalized labels, group overlap across partitions and lexical near-duplicates at character-four-gram Jaccard 0.85. It can miss semantic paraphrases. Source, consent and permitted uses must be documented before any real experiment.

## Run an authorized evaluation

Use a trusted local [PhoBERT-base-v2 snapshot](https://huggingface.co/vinai/phobert-base-v2/tree/86cd7fd4c148980922ac11a2cf5e257f2ba639e1) with safetensors. PyVi performs Vietnamese segmentation and the classifier scores four mutually exclusive labels with a 64-token input limit. The TF-IDF baseline uses balanced logistic regression.

```bash
export PHOBERT_RUN_DIR=/local/experiment-01
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m src.experiment --corpus /local/comments.csv --pretrained /local/phobert-base-v2 --device cpu
```

The command writes data and model hashes, partition class counts, macro F1, precision, recall, confusion matrices and a paired McNemar comparison under the run directory. It fits on training data and selects checkpoints on validation before computing test metrics. Use `--device cuda` with a verified CUDA environment. See [dataset requirements](../data/README.md) for the scope of the historical study.

## Evidence limits

The 739-row study is archived as aggregate numbers. No real corpus was admitted for this portfolio's new experiment. The synthetic generator exercises training, tokenizer loading and API prediction without a pretrained download. The synthetic fixture is too small to estimate quality. Social language, sarcasm, regional slang and the one-label mixture of sentiment and toxicity limit what the model can reliably represent.
