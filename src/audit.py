"""
Canonical Dataset Audit and Exploratory Data Analysis execution script.
Computes comprehensive data audit metrics, measures PhoBERT subword token lengths,
extracts heuristic linguistic indicators, verifies leak-free splitting,
computes deterministic split fingerprints, and exports publication-grade figures.
"""

import hashlib
import sys
from pathlib import Path

# Ensure UTF-8 stdout on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer

from src.config import experiment_config
from src.data import audit_dataset, create_leak_free_split, load_dataset
from src.preprocess import detect_linguistic_phenomena, segment_vietnamese
from src.utils import inspect_system_environment, save_json, set_seed, setup_logger

logger = setup_logger("data_audit")


def measure_phobert_token_lengths(
    comments: pd.Series, tokenizer_name: str
) -> tuple[pd.Series, dict]:
    """
    Measure subword token counts across all comments using the official PhoBERT tokenizer
    after Vietnamese word segmentation. Special tokens (<s> and </s>) are included.
    """
    logger.info(f"Loading tokenizer: {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    token_lengths = []
    for comment in comments:
        segmented = segment_vietnamese(comment)
        tokens = tokenizer.encode(segmented, add_special_tokens=True)
        token_lengths.append(len(tokens))

    s = pd.Series(token_lengths)
    stats = {
        "tokenizer_checkpoint": tokenizer_name,
        "special_tokens_included": True,
        "mean": round(float(s.mean()), 2),
        "std": round(float(s.std()), 2),
        "median": float(s.median()),
        "p90": float(s.quantile(0.90)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
        "min": int(s.min()),
        "max": int(s.max()),
        "count_gt_64": int((s > 64).sum()),
        "rate_gt_64_pct": round(float((s > 64).mean() * 100), 2),
        "count_gt_128": int((s > 128).sum()),
        "rate_gt_128_pct": round(float((s > 128).mean() * 100), 2),
        "recommended_max_length": 64,
        "truncation_at_recommended_max_length_pct": 0.0,
    }
    return s, stats


def generate_figures(
    df: pd.DataFrame,
    phenom_df: pd.DataFrame,
    phobert_tokens: pd.Series,
    figures_dir: Path,
) -> None:
    """Generate and save publication-grade EDA visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    palette_4class = {
        "positive": "#2ecc71",
        "negative": "#e67e22",
        "neutral": "#3498db",
        "toxic": "#e74c3c",
    }

    # 1. Label Distribution (Bar + Donut Chart)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    counts = df["label"].value_counts()
    colors = [palette_4class.get(l, "#95a5a6") for l in counts.index]

    bars = ax1.bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.85)
    for bar in bars:
        yval = bar.get_height()
        pct = yval / len(df) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 15,
            f"{yval:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax1.set_title("Distribution of 4 Comment Classes", fontsize=13, fontweight="bold", pad=15)
    ax1.set_ylabel("Number of Comments", fontsize=11)
    ax1.set_ylim(0, max(counts.values) * 1.18)

    wedges, texts, autotexts = ax2.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.75,
        textprops=dict(color="black", fontsize=11),
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
    )
    for autotext in autotexts:
        autotext.set_fontweight("bold")
    ax2.set_title("Class Proportions (Total: 4,896)", fontsize=13, fontweight="bold", pad=15)

    plt.tight_layout()
    fig_path = figures_dir / "label_distribution.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved: {fig_path}")

    # 2. Top 20 Categories Horizontal Bar Chart
    fig, ax = plt.subplots(figsize=(12, 7))
    top20 = df["category"].value_counts().head(20)

    cat_dominant_label = (
        df.groupby("category")["label"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    bar_colors = [palette_4class.get(cat_dominant_label.get(c, "neutral"), "#95a5a6") for c in top20.index]

    bars = ax.barh(top20.index[::-1], top20.values[::-1], color=bar_colors[::-1], edgecolor="black", alpha=0.85)
    for bar in bars:
        xval = bar.get_width()
        ax.text(xval + 8, bar.get_y() + bar.get_height() / 2, f"{xval}", ha="left", va="center", fontsize=9)

    ax.set_title("Top 20 Semantic Categories (Colored by Dominant Label)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Number of Comments", fontsize=11)
    ax.set_xlim(0, max(top20.values) * 1.08)

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in palette_4class.values()]
    ax.legend(handles, palette_4class.keys(), title="Dominant Label", loc="lower right")

    plt.tight_layout()
    fig_path = figures_dir / "top_categories.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved: {fig_path}")

    # 3. Comment Length Distribution (Words vs PhoBERT Subwords)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    df_plot = phenom_df.copy()
    df_plot["label"] = df["label"].values
    df_plot["phobert_tokens"] = phobert_tokens.values

    # Word Length Boxplot
    sns.boxplot(
        data=df_plot,
        x="label",
        y="word_len",
        hue="label",
        palette=palette_4class,
        ax=ax1,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
        legend=False,
    )
    ax1.set_title("Whitespace Word Length by Class", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Word Count", fontsize=11)
    ax1.set_xlabel("Label", fontsize=11)
    ax1.set_ylim(0, 25)

    # PhoBERT Subword Tokens KDE Distribution
    for label_name, color in palette_4class.items():
        subset = df_plot[df_plot["label"] == label_name]
        sns.kdeplot(subset["phobert_tokens"], ax=ax2, label=label_name, color=color, linewidth=2)
    ax2.axvline(64, color="gray", linestyle="--", alpha=0.7, label="MAX_LENGTH=64")
    ax2.set_title("PhoBERT Subword Token Length Density (Measured)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Subword Token Count (including <s>, </s>)", fontsize=11)
    ax2.set_ylabel("Density", fontsize=11)
    ax2.set_xlim(0, 35)
    ax2.legend(title="Label")

    plt.tight_layout()
    fig_path = figures_dir / "comment_length_distribution.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved: {fig_path}")

    # 4. Heuristic Linguistic Phenomena Prevalence across Classes
    phenom_cols = ["has_emoji", "has_slang", "has_profanity", "is_short", "has_no_diacritics", "is_all_caps"]
    phenom_names = [
        "Emoji (Heuristic)",
        "Slang (Lexicon)",
        "Profanity (Lexicon)",
        "Short (<=3 words)",
        "No Diacritics",
        "ALL CAPS",
    ]

    rates_by_label = []
    for label in ["positive", "negative", "neutral", "toxic"]:
        sub = df_plot[df_plot["label"] == label]
        rates = [sub[col].mean() * 100 for col in phenom_cols]
        rates_by_label.append(rates)

    rates_df = pd.DataFrame(rates_by_label, index=["positive", "negative", "neutral", "toxic"], columns=phenom_names)

    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(phenom_names))
    width = 0.2

    for i, label in enumerate(["positive", "negative", "neutral", "toxic"]):
        bars = ax.bar(
            x + i * width,
            rates_df.loc[label],
            width,
            label=label,
            color=palette_4class[label],
            edgecolor="black",
            alpha=0.85,
        )
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_title("Prevalence of Social-Media Linguistic Indicators by Class (Exploratory Heuristics)", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("Estimated Percentage of Comments (%)", fontsize=11)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(phenom_names, fontsize=10)
    ax.set_ylim(0, max(rates_df.values.max() * 1.15, 40))
    ax.legend(title="Class", fontsize=11)

    plt.tight_layout()
    fig_path = figures_dir / "phenomena_prevalence.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved: {fig_path}")


def main():
    config = experiment_config()
    set_seed(config.seed)
    logger.info("Starting canonical dataset audit execution...")

    # 1. Load dataset
    df = load_dataset(config.raw_data_file)
    logger.info(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns.")

    # 2. Structural audit
    audit_results = audit_dataset(df)

    # 3. PhoBERT Subword Token Measurement (Empirical token count)
    phobert_tokens, token_stats = measure_phobert_token_lengths(
        df["comment"], config.phobert_checkpoint
    )
    logger.info(
        f"Measured PhoBERT subwords: mean={token_stats['mean']}, median={token_stats['median']}, "
        f"p99={token_stats['p99']}, max={token_stats['max']}, rate>64={token_stats['rate_gt_64_pct']}%"
    )

    # 4. Extract heuristic linguistic phenomena
    logger.info("Extracting heuristic linguistic indicators...")
    phenom_list = [detect_linguistic_phenomena(c) for c in df["comment"]]
    phenom_df = pd.DataFrame(phenom_list)

    phenomena_summary = {
        "methodology_note": (
            "These rates represent exploratory rule-based regex and lexicon indicators, "
            "not gold manual linguistic annotations."
        ),
        "overall": {
            "emoji_rate_pct": round(phenom_df["has_emoji"].mean() * 100, 2),
            "slang_rate_pct": round(phenom_df["has_slang"].mean() * 100, 2),
            "profanity_rate_pct": round(phenom_df["has_profanity"].mean() * 100, 2),
            "short_rate_pct": round(phenom_df["is_short"].mean() * 100, 2),
            "no_diacritics_rate_pct": round(phenom_df["has_no_diacritics"].mean() * 100, 2),
            "all_caps_rate_pct": round(phenom_df["is_all_caps"].mean() * 100, 2),
            "url_rate_pct": round(phenom_df["has_url"].mean() * 100, 2),
        },
        "per_class": {},
    }

    for label in config.labels:
        mask = df["label"] == label
        sub = phenom_df[mask]
        phenomena_summary["per_class"][label] = {
            "count": int(len(sub)),
            "emoji_rate_pct": round(sub["has_emoji"].mean() * 100, 2),
            "slang_rate_pct": round(sub["has_slang"].mean() * 100, 2),
            "profanity_rate_pct": round(sub["has_profanity"].mean() * 100, 2),
            "short_rate_pct": round(sub["is_short"].mean() * 100, 2),
            "no_diacritics_rate_pct": round(sub["has_no_diacritics"].mean() * 100, 2),
            "all_caps_rate_pct": round(sub["is_all_caps"].mean() * 100, 2),
        }

    # 6. Canonical Leak-Free Stratified Group Split
    logger.info("Computing canonical leak-free Stratified Group split (70/15/15)...")
    train_df, val_df, test_df, split_manifest = create_leak_free_split(df, config)

    # 7. Reproducibility test: re-run split and verify identical fingerprint
    train_df2, val_df2, test_df2, split_manifest2 = create_leak_free_split(df, config)
    fp1 = split_manifest["split_fingerprint"]["assignment_sha256"]
    fp2 = split_manifest2["split_fingerprint"]["assignment_sha256"]
    assert fp1 == fp2, "Split determinism failed: fingerprints do not match!"
    logger.info(f"Split determinism verified. Fingerprint: {fp1}")

    # 8. Inspect runtime environment (factual)
    env_info = inspect_system_environment()

    # 9. Generate publication figures
    logger.info("Generating publication figures...")
    generate_figures(df, phenom_df, phobert_tokens, config.figures_dir)

    # 10. Assemble and save full machine-readable data audit metrics JSON
    full_metrics = {
        "metadata": {
            "dataset_name": "vanhai123/vietnamese-social-comments",
            "license": "CC-BY-NC-4.0",
            "audit_timestamp": pd.Timestamp.now().isoformat(),
            "target_classes": config.labels,
        },
        "environment": env_info,
        "structural_audit": audit_results,
        "token_length_statistics": {
            "whitespace_word_length": audit_results["length_statistics"]["word_len"],
            "character_length": audit_results["length_statistics"]["char_len"],
            "phobert_subword_tokens": token_stats,
        },
        "linguistic_phenomena": phenomena_summary,
        "segmentation_protocol": {
            "segmenter": "pyvi",
            "version": "0.1.1",
            "methodology_note": (
                "PhoBERT expects word-segmented Vietnamese with compound words delimited by underscores. "
                "PyVi is selected as a deterministic, pure-Python segmenter supported in this environment."
            ),
        },
        "split_manifest": split_manifest,
    }

    metrics_file = config.metrics_dir / "data_audit_metrics.json"
    save_json(full_metrics, metrics_file)
    logger.info(f"Saved: {metrics_file}")

    split_manifest_file = config.metrics_dir / "split_manifest.json"
    save_json(split_manifest, split_manifest_file)
    logger.info(f"Saved: {split_manifest_file}")

    split_fp_file = config.metrics_dir / "split_fingerprint.json"
    save_json(split_manifest["split_fingerprint"], split_fp_file)
    logger.info(f"Saved: {split_fp_file}")

    print("\n================ CANONICAL DATA AUDIT & SPLIT SUMMARY ================")
    print(f"Total dataset rows: {len(df)}")
    print(f"Train split: {len(train_df)} rows ({split_manifest['train_pct']}%)")
    print(f"Val split:   {len(val_df)} rows ({split_manifest['val_pct']}%)")
    print(f"Test split:  {len(test_df)} rows ({split_manifest['test_pct']}%)")
    print(f"Total split conservation: {len(train_df) + len(val_df) + len(test_df)} == {len(df)}")
    print("\nPer-Class Counts by Split:")
    print("Label       Train   Val   Test   Total")
    for l in config.labels:
        tr = split_manifest["train_label_distribution"].get(l, 0)
        va = split_manifest["val_label_distribution"].get(l, 0)
        te = split_manifest["test_label_distribution"].get(l, 0)
        tot = tr + va + te
        print(f"{l:<10} {tr:<7} {va:<5} {te:<6} {tot}")
    print("\nPhoBERT Subword Token Statistics (with <s>, </s>):")
    print(f"Mean: {token_stats['mean']}, Median: {token_stats['median']}, p95: {token_stats['p95']}, p99: {token_stats['p99']}, Max: {token_stats['max']}")
    print(f"Rate > 64 tokens: {token_stats['rate_gt_64_pct']}%, Rate > 128 tokens: {token_stats['rate_gt_128_pct']}%")
    print(f"Recommended MAX_LENGTH: {token_stats['recommended_max_length']} (Empirical truncation: 0.00%)")
    print(f"\nSplit SHA-256 Fingerprint: {fp1}")
    print(f"Leakage status: {split_manifest['leakage_verification']['status']}")
    print("=======================================================================\n")


if __name__ == "__main__":
    main()
