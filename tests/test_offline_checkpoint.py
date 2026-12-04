from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from transformers import PhobertTokenizer, RobertaConfig, RobertaForSequenceClassification

from src.config import default_config
from src.experiment import run
from src.inference import PhoBERTClassifier


class OfflineCheckpointTests(unittest.TestCase):
    def test_real_transformer_loading_matches_api_taxonomy(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'vocab.txt').write_text('giả 1\nví_dụ 1\n', encoding='utf-8')
            (folder / 'bpe.codes').write_text('#version: 0.2\n', encoding='utf-8')
            tokenizer = PhobertTokenizer(str(folder / 'vocab.txt'), str(folder / 'bpe.codes'))
            model = RobertaForSequenceClassification(RobertaConfig(
                vocab_size=len(tokenizer), hidden_size=8, num_attention_heads=2,
                intermediate_size=16, num_hidden_layers=1, num_labels=4,
                id2label=default_config.id2label, label2id=default_config.label2id,
            ))
            model.save_pretrained(folder, safe_serialization=True)
            # Copy only the token metadata from a separate directory.
            with tempfile.TemporaryDirectory() as token_output:
                tokenizer.save_pretrained(token_output)
                for file in Path(token_output).glob('*.json'):
                    (folder / file.name).write_bytes(file.read_bytes())
            result = PhoBERTClassifier(model_dir=folder, device='cpu').predict('Ví dụ giả')
            self.assertEqual(set(result.probabilities), set(default_config.labels))
            self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=3)
            self.assertEqual(result.confidence, max(result.probabilities.values()))

            # Exercise the full new-experiment path with generated assets only.
            texts = {
                "train": ("Gió thoảng", "Ghế gãy", "Có bảng", "Đồ giả"),
                "validation": ("Vải mềm", "Đợi lâu", "Bàn vuông", "Nói dối"),
                "test": ("Canh ngon", "Mưa dột", "Mở chiều", "Cút đi"),
            }
            rows = [
                {"comment": text, "label": label, "split": name, "group": f"{name}-{index}"}
                for name, comments in texts.items()
                for index, (text, label) in enumerate(zip(comments, default_config.labels, strict=True))
            ]
            with tempfile.TemporaryDirectory() as run_dir:
                root = Path(run_dir)
                corpus = folder / "fixture.csv"
                pd.DataFrame(rows).to_csv(corpus, index=False)
                config = replace(
                    default_config, raw_data_file=corpus, artifacts_dir=root,
                    model_dir=root / "model", metrics_dir=root / "metrics",
                    figures_dir=root / "figures", phobert_checkpoint=str(folder),
                    num_epochs=1, batch_size=4,
                )
                previous_threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    run(config, folder, torch.device("cpu"))
                finally:
                    torch.set_num_threads(previous_threads)
                metrics_path = config.metrics_dir / "test_metrics.json"
                report = json.loads(metrics_path.read_text(encoding="utf-8"))
                self.assertEqual(report["baseline"]["test_rows"], 4)
                self.assertEqual(report["phobert"]["test_rows"], 4)
                self.assertNotIn("Gió thoảng", metrics_path.read_text(encoding="utf-8"))
                self.assertEqual(report["phobert_training"]["best_epoch"], 1)
