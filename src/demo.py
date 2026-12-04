"""Build and verify a tiny Vietnamese demo checkpoint from invented comments."""

import argparse
from dataclasses import replace
import os
from pathlib import Path


EXAMPLES = {
    "train": {
        "positive": ("Món ăn ngon", "Giao hàng nhanh", "Vải mềm dễ chịu"),
        "negative": ("Ghế bị gãy", "Đợi quá lâu", "Áo bạc màu"),
        "neutral": ("Có bàn bên ngoài", "Mở cửa đến chiều", "Đây là bản màu trắng"),
        "toxic": ("Cút khỏi đây", "Đồ hèn nhát", "Đúng là kẻ vô dụng"),
    },
    "validation": {
        "positive": ("Bữa sáng tuyệt vời", "Người bán chu đáo"),
        "negative": ("Túi nhựa bị rách", "Hẹn sáng mà không tới"),
        "neutral": ("Hôm nay là thứ tư", "Giá ghi trên bảng"),
        "toxic": ("Đồ khốn nạn", "Cả lũ ngu ngốc"),
    },
    "test": {
        "positive": ("Tôi rất thích món quà", "Nhân viên thân thiện"),
        "negative": ("Phòng tắm có mùi", "Sản phẩm không bền"),
        "neutral": ("Cửa hàng ở tầng một", "Giờ mở cửa thay đổi"),
        "toxic": ("Biến đi đồ bẩn thỉu", "Mày là thằng rác rưởi"),
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/runs/demo"))
    args = parser.parse_args()
    root = args.output.resolve()
    repo = Path(__file__).resolve().parent.parent
    if root.is_relative_to(repo) and not root.is_relative_to(repo / "artifacts/runs"):
        parser.error("Use an output outside this repository or under artifacts/runs.")
    if root.exists():
        parser.error("Choose a new output directory.")

    root.mkdir(parents=True)
    base = root / "base"
    base.mkdir()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    import pandas as pd
    import torch
    from transformers import PhobertTokenizer, RobertaConfig, RobertaForSequenceClassification

    from src.config import default_config
    from src.experiment import run
    from src.inference import PhoBERTClassifier

    rows = [
        {"comment": text, "label": label, "split": partition, "group": f"{partition}-{label}-{index}"}
        for partition, labels in EXAMPLES.items()
        for label, texts in labels.items()
        for index, text in enumerate(texts)
    ]
    corpus = root / "synthetic.csv"
    pd.DataFrame(rows).to_csv(corpus, index=False)
    chars = sorted(set("".join(row["comment"].lower() for row in rows)) - {" "} | {"_"})
    tokens = chars + [char + "@@" for char in chars]
    (base / "vocab.txt").write_text("".join(f"{word} 1\n" for word in tokens), encoding="utf-8")
    (base / "bpe.codes").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = PhobertTokenizer(str(base / "vocab.txt"), str(base / "bpe.codes"))
    tokenizer.save_pretrained(base)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = RobertaForSequenceClassification(RobertaConfig(
        vocab_size=len(tokenizer), hidden_size=24, num_attention_heads=2,
        intermediate_size=48, num_hidden_layers=1, num_labels=4,
        id2label=default_config.id2label, label2id=default_config.label2id,
        pad_token_id=tokenizer.pad_token_id,
    ))
    model.save_pretrained(base, safe_serialization=True)

    output = root / "run"
    config = replace(
        default_config, raw_data_file=corpus, artifacts_dir=output, model_dir=output / "model",
        metrics_dir=output / "metrics", figures_dir=output / "figures", phobert_checkpoint=str(base),
        batch_size=4, num_epochs=5, learning_rate=0.003,
    )
    print("Synthetic smoke run. Its scores describe the fixture only.")
    run(config, base, torch.device("cpu"))
    checkpoint = config.model_dir / "phobert_best"
    result = PhoBERTClassifier(model_dir=checkpoint, device="cpu").predict("Món ăn ngon")
    if abs(sum(result.probabilities.values()) - 1) > 1e-5:
        raise RuntimeError("Unexpected output from local inference.")
    print(f"Generated demo checkpoint at {checkpoint}")


if __name__ == "__main__":
    main()
