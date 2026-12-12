"""Explore prepared records from local files."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re
import string
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.contracts import PipelineConfig, PreparedData, Record
from src.data import get_split, prepare_data

PLOT_DIR = Path("eda_plots")


def prepare_eda(inputs: dict[str, Path], cfg: PipelineConfig) -> PreparedData:
    """Use the shared recipe and expose the full lineage manifest to the notebook."""
    return prepare_data(inputs, cfg)


def _plot_frame(records: tuple[Record, ...], role: str):
    import pandas as pd

    frame = pd.DataFrame((asdict(record) for record in records), columns=list(Record.__dataclass_fields__))
    frame["text_length"] = frame["text"].str.len()
    frame["word_count"] = frame["text"].str.split().str.len()
    frame["model_type"] = frame["label"].map({0: "human", 1: "machine"})
    frame["model"] = frame["generator"]
    frame["split"] = role
    return frame


def load_data(train_path: Path, validation_path: Path):
    """Return legacy plot frames while retaining original IDs and canonical groups."""
    data = prepare_eda({"train": train_path, "validation": validation_path}, PipelineConfig())
    return tuple(_plot_frame(get_split(data, role), role) for role in ("train", "validation"))


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_plot(plt, filename):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_label_distribution(df, dev):
    """Phân phối nhãn train vs dev."""
    plt = _pyplot()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Label Distribution — Train vs Dev", fontsize=13, fontweight="bold")

    for ax, data, title in zip(axes, [df, dev], ["Train Set", "Dev Set"]):
        counts = data["label"].value_counts().sort_index()
        bars   = ax.bar(["Human (0)", "Machine (1)"], counts.values,
                        color=["#4CAF50", "#F44336"], edgecolor="white", linewidth=1.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Số mẫu")
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                    f"{val:,}\n({val/len(data)*100:.1f}%)", ha="center", fontsize=10)
        ax.set_ylim(0, max(counts.values) * 1.2)
        ax.grid(axis="y", alpha=0.3)

    _save_plot(plt, "1_label_distribution.png")
    print("[PLOT] 1_label_distribution.png")


def plot_source_distribution(df, dev):
    """Phân phối source × label cho train và dev."""
    plt = _pyplot()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Source Distribution by Label", fontsize=13, fontweight="bold")

    for ax, data, title in zip(axes, [df, dev], ["Train", "Dev"]):
        pivot = data.groupby(["source", "label"]).size().unstack(fill_value=0)
        pivot.plot(kind="bar", ax=ax, color=["#4CAF50","#F44336"],
                   edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Source")
        ax.set_ylabel("Số mẫu")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(["Human (0)", "Machine (1)"])
        ax.grid(axis="y", alpha=0.3)

    _save_plot(plt, "2_source_distribution.png")
    print("[PLOT] 2_source_distribution.png")


def plot_model_distribution(df):
    """Phân phối AI model trong tập train."""
    import seaborn as sns

    plt = _pyplot()

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("AI Model Distribution — Train Set", fontsize=13, fontweight="bold")

    # Count per model
    model_counts = df["model"].value_counts()
    axes[0].bar(model_counts.index, model_counts.values,
                color=plt.cm.Set3(range(len(model_counts))), edgecolor="white")
    axes[0].set_title("Số mẫu theo Model")
    axes[0].set_xticklabels(model_counts.index, rotation=35, ha="right")
    axes[0].set_ylabel("Số mẫu")
    axes[0].grid(axis="y", alpha=0.3)
    for i, (m, v) in enumerate(model_counts.items()):
        axes[0].text(i, v + 100, f"{v:,}", ha="center", fontsize=8)

    # Model × Source heatmap
    pivot = df.groupby(["model", "source"]).size().unstack(fill_value=0)
    sns.heatmap(pivot, ax=axes[1], annot=True, fmt="d", cmap="YlOrRd",
                linewidths=0.5, cbar_kws={"label": "Count"})
    axes[1].set_title("Model × Source Heatmap")
    axes[1].set_xlabel("Source")
    axes[1].set_ylabel("Model")
    axes[1].tick_params(axis="x", rotation=30)

    _save_plot(plt, "3_model_distribution.png")
    print("[PLOT] 3_model_distribution.png")


def plot_text_length(df, dev):
    """Phân phối text length: violin + histogram + boxplot."""
    from matplotlib import gridspec
    import seaborn as sns

    plt = _pyplot()

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("Text Length Analysis — Human vs Machine", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig)

    # 1. Violin — train
    ax1 = fig.add_subplot(gs[0, 0])
    sns.violinplot(x="model_type", y="word_count", data=df,
                   palette={"human": "#4CAF50", "machine": "#F44336"},
                   inner="box", ax=ax1)
    ax1.set_title("Word Count — Train (Violin)")
    ax1.set_xlabel(""); ax1.set_ylabel("Word Count")

    # 2. Histogram — train (density)
    ax2 = fig.add_subplot(gs[0, 1])
    for mtype, color in [("human", "#4CAF50"), ("machine", "#F44336")]:
        data = df[df["model_type"] == mtype]["word_count"]
        ax2.hist(data, bins=60, density=True, alpha=0.6, color=color,
                 label=mtype, edgecolor="none")
    ax2.set_title("Word Count Density — Train")
    ax2.set_xlabel("Word Count"); ax2.set_ylabel("Density")
    ax2.set_xlim(0, 1000)
    ax2.legend()

    # 3. Boxplot per source — train
    ax3 = fig.add_subplot(gs[0, 2])
    sns.boxplot(x="source", y="word_count", hue="model_type", data=df,
                palette={"human": "#4CAF50", "machine": "#F44336"},
                fliersize=2, ax=ax3)
    ax3.set_title("Word Count per Source — Train")
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=30, ha="right")
    ax3.set_xlabel(""); ax3.set_ylabel("Word Count")
    ax3.legend(loc="upper right")

    # 4. Violin — dev
    ax4 = fig.add_subplot(gs[1, 0])
    sns.violinplot(x="model_type", y="word_count", data=dev,
                   palette={"human": "#4CAF50", "machine": "#F44336"},
                   inner="box", ax=ax4)
    ax4.set_title("Word Count — Dev (Violin)")
    ax4.set_xlabel(""); ax4.set_ylabel("Word Count")

    # 5. Histogram — dev
    ax5 = fig.add_subplot(gs[1, 1])
    for mtype, color in [("human", "#4CAF50"), ("machine", "#F44336")]:
        data = dev[dev["model_type"] == mtype]["word_count"]
        ax5.hist(data, bins=40, density=True, alpha=0.6, color=color,
                 label=mtype, edgecolor="none")
    ax5.set_title("Word Count Density — Dev")
    ax5.set_xlabel("Word Count"); ax5.set_ylabel("Density")
    ax5.legend()

    # 6. Summary stats table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    stats = df.groupby("model_type")["word_count"].describe()[["mean","50%","std","min","max"]]
    stats.columns = ["Mean","Median","Std","Min","Max"]
    stats = stats.round(1)
    table = ax6.table(
        cellText  = stats.values,
        rowLabels = stats.index,
        colLabels = stats.columns,
        cellLoc   = "center",
        loc       = "center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    ax6.set_title("Word Count Stats — Train", pad=20)

    _save_plot(plt, "4_text_length.png")
    print("[PLOT] 4_text_length.png")


def plot_ngrams(df, top_n: int = 20):
    """Top N bi-gram và tri-gram cho human vs machine."""
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    plt = _pyplot()
    stop_words = set(stopwords.words("english"))

    def preprocess(text):
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\d+", "", text)
        tokens = word_tokenize(text)
        return [w for w in tokens if w not in stop_words and len(w) > 2]

    def get_ngrams(texts, n):
        all_tokens = [t for text in texts for t in preprocess(text)]
        ngrams = [tuple(all_tokens[i:i+n]) for i in range(len(all_tokens)-n+1)]
        return Counter(ngrams).most_common(top_n)

    print("Computing n-grams (có thể mất vài phút)...")
    human_texts   = df[df["model_type"] == "human"]["text"].tolist()
    machine_texts = df[df["model_type"] == "machine"]["text"].tolist()

    for n, name in [(2, "Bigram"), (3, "Trigram")]:
        human_ng   = get_ngrams(human_texts,   n)
        machine_ng = get_ngrams(machine_texts, n)

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        fig.suptitle(f"Top {top_n} {name}s — Human vs Machine", fontsize=13, fontweight="bold")

        for ax, ngrams, title, color in zip(
            axes, [human_ng, machine_ng],
            ["Human", "Machine"], ["#4CAF50", "#F44336"]
        ):
            labels = [" ".join(g) for g, _ in ngrams]
            counts = [c for _, c in ngrams]
            ax.barh(labels[::-1], counts[::-1], color=color, alpha=0.85, edgecolor="white")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Count")
            ax.grid(axis="x", alpha=0.3)

        fname = f"5_{name.lower()}_comparison.png"
        _save_plot(plt, fname)
        print(f"[PLOT] {fname}")


def main():
    global PLOT_DIR
    parser = argparse.ArgumentParser(description="Plot distributions from local prepared training and validation inputs.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    PLOT_DIR = args.output
    train, validation = load_data(args.train, args.validation)
    plot_label_distribution(train, validation)
    plot_source_distribution(train, validation)
    plot_model_distribution(train)
    plot_text_length(train, validation)
    plot_ngrams(train)


if __name__ == "__main__":
    main()
