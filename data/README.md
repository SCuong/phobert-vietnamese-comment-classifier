# Dataset requirements

The demo writes original invented examples for four labels. The research CSV uses UTF-8 with `comment,label,split`, plus optional pseudonymous `group`. Labels are `positive`, `negative`, `neutral` and `toxic`.

The historical study used [Vietnamese Social Media Comments by Ha Van Hai](https://huggingface.co/datasets/vanhai123/vietnamese-social-comments), a gated CC BY-NC 4.0 corpus. Its access requirements and privacy basis apply separately from the software. The included evidence consists of aggregated evaluation figures. The source and per-comment predictions are excluded. The [reproduction guide](../docs/REPRODUCIBILITY.md) describes validation for a separately authorized corpus.
