"""Prepare local augmented inputs and retain optional exploratory collection helpers."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from src.contracts import PipelineConfig, PreparedData
from src.data import prepare_data

PEERREAD_DIR = "/content/PeerRead"
PLOT_DIR = Path("/content/drive/MyDrive/augmentation_plots")
SEED = 42
MAX_HUMAN_SAMPLES = 500
MAX_WORDS_PER_TEXT = 1500
MIN_WORDS_PER_TEXT = 50
GROQ_MODEL = "llama3-70b-8192"
GROQ_MAX_TOKENS = 800
API_DELAY_SEC = 0.6


def prepare_augmented_data(inputs: dict[str, Path], cfg: PipelineConfig) -> PreparedData:
    """Prepare local role files with supplied IDs and source metadata.

    Candidate generation and review are separate exploratory steps. The input
    corpus retains its supplied IDs and original document or prompt links.
    """
    return prepare_data(inputs, cfg)


def clone_peerread():
    """Clone PeerRead từ GitHub nếu chưa có."""
    if not os.path.exists(PEERREAD_DIR):
        print("Cloning PeerRead from GitHub...")
        subprocess.run(["git", "clone", "https://github.com/allenai/PeerRead.git", PEERREAD_DIR], check=True)
    else:
        print("PeerRead đã tồn tại, bỏ qua clone.")


def extract_human_reviews() -> pd.DataFrame:
    """
    Trích xuất human peer reviews từ các file JSON của PeerRead.
    Cấu trúc: PeerRead/data/{conference}/{split}/reviews/*.json
    Mỗi file JSON chứa field 'reviews' là list các dict có key 'comments'.
    """
    import pandas as pd

    print("\n--- [A] Trích xuất Human Reviews từ PeerRead ---")

    review_files = glob.glob(os.path.join(PEERREAD_DIR, "data", "*", "*", "reviews", "*.json"))
    print(f"  Tìm thấy {len(review_files)} file review JSON")

    reviews = []
    for fpath in review_files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "reviews" not in data:
                continue
            for review in data["reviews"]:
                text = review.get("comments", "").strip()
                if not text:
                    continue
                words = text.split()
                if len(words) < MIN_WORDS_PER_TEXT:
                    continue
                # Giới hạn độ dài
                text = " ".join(words[:MAX_WORDS_PER_TEXT])
                reviews.append(text)
        except Exception:
            continue

    print(f"  Trích xuất được {len(reviews):,} reviews hợp lệ")

    # Lấy ngẫu nhiên MAX_HUMAN_SAMPLES mẫu
    if len(reviews) > MAX_HUMAN_SAMPLES:
        reviews = random.Random(SEED).sample(reviews, MAX_HUMAN_SAMPLES)

    df_human = pd.DataFrame({
        "text"  : reviews,
        "label" : 0,
        "source": "peerread",
        "model" : "human",
    })

    print(f"  Số mẫu human sau sampling: {len(df_human):,}")
    return df_human


# ==============================================================================
# SECTION B — MACHINE DATA từ Groq API
# ==============================================================================
# 3 persona để tạo đa dạng văn phong AI
REVIEWER_PERSONAS = [
    {
        "role":        "harsh_critic",
        "label":       "Harsh Critic",
        "instruction": (
            "Write a harsh and critical academic peer review of the following abstract. "
            "Focus on weaknesses, lack of novelty, methodological flaws, and poor presentation. "
            "Be direct and unsparing. ONLY provide the review text itself — "
            "no greetings, no sign-off, no meta-commentary. "
            "Target length: 100–250 words."
        ),
    },
    {
        "role":        "constructive",
        "label":       "Constructive Reviewer",
        "instruction": (
            "Write a detailed and constructive academic peer review of the following abstract. "
            "Balance strengths and weaknesses, offer specific improvement suggestions. "
            "Maintain a professional tone. ONLY provide the review text itself — "
            "no greetings, no sign-off. "
            "Target length: 200–400 words."
        ),
    },
    {
        "role":        "brief",
        "label":       "Brief Reviewer",
        "instruction": (
            "Write a brief academic peer review of the following abstract. "
            "Mention one or two key strengths and one or two limitations. "
            "Keep it concise. ONLY provide the review text itself — no greetings, no sign-off. "
            "Target length: 50–120 words."
        ),
    },
]


def clean_ai_output(text: str) -> str:
    """
    Loại bỏ boilerplate AI thường thêm vào đầu/cuối bài review.
    """
    text = str(text).strip()

    # Các cụm mở đầu phổ biến của AI
    openers = [
        r"^(Here is|Here's|Below is|I've provided|I have provided|"
        r"As requested,|As an AI)[^\.]*[\.\:]\s*",
        r"^(Academic Review|Peer Review|Review of the Abstract):?\s*\n*",
        r"^(This is|The following is) an? (academic )?review[^\.]*\.\s*",
        r"^Abstract to review:\s*```.*?```\s*",
        r"^```.*?```\s*",
    ]
    for pat in openers:
        text = re.sub(pat, "", text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL).strip()

    # Cắt ở dấu câu cuối cùng nếu text bị cụt
    last = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    if last > len(text) * 0.5:   # Chỉ cắt nếu có ý nghĩa
        text = text[:last + 1]

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def generate_machine_reviews(abstracts: list, client, n_per_persona: int) -> pd.DataFrame:
    """
    Sinh AI reviews từ Groq API với 3 persona.
    Trả về DataFrame với columns: text, label, source, model.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    print(f"\n--- [B] Sinh Machine Reviews qua Groq API ---")
    print(f"  Persona: {[p['label'] for p in REVIEWER_PERSONAS]}")
    print(f"  Mỗi persona: {n_per_persona} mẫu → tổng {n_per_persona * len(REVIEWER_PERSONAS)} mẫu")

    machine_data = []
    abstract_pool = abstracts.copy()
    random.Random(SEED).shuffle(abstract_pool)
    abs_idx = 0

    for persona in REVIEWER_PERSONAS:
        success = 0
        print(f"\n  Generating [{persona['label']}]...")

        pbar = tqdm(total=n_per_persona, desc=f"  {persona['label']}")
        while success < n_per_persona:
            if abs_idx >= len(abstract_pool):
                print(f"  Hết abstract! Dừng ở {success} mẫu.")
                break

            abstract = abstract_pool[abs_idx]
            abs_idx += 1

            prompt = (
                f"{persona['instruction']}\n\n"
                f"Abstract:\n\"\"\"\n{abstract}\n\"\"\""
            )

            try:
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model      = GROQ_MODEL,
                    temperature= 0.8,
                    max_tokens = GROQ_MAX_TOKENS,
                )
                raw_text  = response.choices[0].message.content
                clean_txt = clean_ai_output(raw_text)

                # Lọc output quá ngắn hoặc chứa lỗi API
                if len(clean_txt.split()) < MIN_WORDS_PER_TEXT:
                    continue

                machine_data.append({
                    "text"  : clean_txt,
                    "label" : 1,
                    "source": "peerread",
                    "model" : f"llama3-70b-{persona['role']}",
                })
                success += 1
                pbar.update(1)
                time.sleep(API_DELAY_SEC)

            except Exception as e:
                print(f"  [API Error] {e} — retrying in 3s...")
                time.sleep(3)
                continue

        pbar.close()

    df_machine = pd.DataFrame(machine_data)
    print(f"\n  Tổng mẫu machine sinh được: {len(df_machine):,}")
    return df_machine


def extract_abstracts_from_peerread() -> list:
    """Lấy abstract từ PeerRead để làm prompt cho Groq."""
    abstract_files = glob.glob(os.path.join(PEERREAD_DIR, "data", "*", "*", "*.json"))
    abstracts = []
    for fpath in abstract_files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            abstract = data.get("abstract", "").strip()
            if abstract and len(abstract.split()) > 30:
                abstracts.append(abstract)
        except Exception:
            continue
    print(f"  Tìm thấy {len(abstracts):,} abstract từ PeerRead")
    return abstracts


def plot_augmentation_summary(df_before, df_after):
    """So sánh phân phối trước và sau augmentation."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Data Augmentation — Trước vs Sau", fontsize=13, fontweight="bold")

    # Side-by-side label count
    labels_before = df_before["label"].value_counts().sort_index()
    labels_after  = df_after["label"].value_counts().sort_index()

    x = np.arange(2)
    w = 0.35
    axes[0].bar(x - w/2, labels_before.values, w, label="Trước", color="#2196F3", alpha=0.8)
    axes[0].bar(x + w/2, labels_after.values,  w, label="Sau",   color="#4CAF50", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Human (0)", "Machine (1)"])
    axes[0].set_title("Label Distribution")
    axes[0].set_ylabel("Số mẫu")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Source distribution after
    source_counts = df_after.groupby(["source", "label"]).size().unstack(fill_value=0)
    source_counts.plot(kind="bar", ax=axes[1],
                       color=["#4CAF50","#F44336"], edgecolor="white")
    axes[1].set_title("Source Distribution (Sau augmentation)")
    axes[1].set_xlabel("")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right")
    axes[1].legend(["Human","Machine"])
    axes[1].grid(axis="y", alpha=0.3)

    # Word count distribution before vs after (machine only)
    df_before = df_before.assign(word_count=df_before["text"].str.split().str.len())
    df_after = df_after.assign(word_count=df_after["text"].str.split().str.len())
    for df, label, color in [
        (df_before[df_before["label"]==1], "Machine (trước)", "#F44336"),
        (df_after[df_after["label"]==1],   "Machine (sau)",   "#FF9800"),
    ]:
        axes[2].hist(df["word_count"].clip(0, 800), bins=50, alpha=0.6,
                     label=label, color=color, density=True, edgecolor="none")
    axes[2].set_title("Machine Text Length (Trước vs Sau)")
    axes[2].set_xlabel("Word Count"); axes[2].set_ylabel("Density")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOT_DIR / "augmentation_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {out}")
