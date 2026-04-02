#!/usr/bin/env python3
"""
Cyberbullying Detector — Inference Script
==========================================
Model : riyan001/cyberbullying-detector-v2  (HuggingFace Hub)
Module: CO4804 — Masters Project

Usage:
    pip install transformers torch
    python inference.py

The model weights (~499 MB) are downloaded automatically on the
first run and cached locally by HuggingFace.
"""

from transformers import pipeline

# ── Load model from HuggingFace Hub ─────────────────────────────
clf = pipeline(
    "text-classification",
    model="riyan001/cyberbullying-detector-v2",
    device=-1,  # CPU by default; set to 0 for GPU
)

# ── Human-readable label mapping ────────────────────────────────
LABEL_DISPLAY = {
    "not_cyberbullying":                     "Not Cyberbullying",
    "Hate speech (targeting groups)":        "Hate Speech",
    "Harassment (insults, personal attacks)": "Harassment",
}


def predict(text: str) -> None:
    """Classify a single text and print the result."""
    result = clf(text, truncation=True, max_length=128)[0]
    label  = LABEL_DISPLAY.get(result["label"], result["label"])
    bar    = "█" * int(result["score"] * 20)
    print(f"\n  Text  : {text}")
    print(f"  Label : {label}")
    print(f"  Conf  : {bar} {result['score']:.1%}")
    print("  " + "─" * 55)


# ── Demo examples ───────────────────────────────────────────────
if __name__ == "__main__":
    examples = [
        "Good luck to all teams today!",
        "Just watched the game, what a result",
        "All women are inferior and should stay home",
        "People like them don't belong in this country",
        "Those people are destroying our culture",
        "you are such a pathetic ugly loser nobody likes you",
        "@user you are the dumbest person I have ever met",
        "go kill yourself you worthless piece of garbage",
    ]

    print("\n" + "═" * 57)
    print("  CYBERBULLYING DETECTOR  —  riyan001/cyberbullying-detector-v2")
    print("═" * 57)
    for text in examples:
        predict(text)

    # ── Interactive mode ────────────────────────────────────────
    print("\n  Type your own text below (blank line to quit):\n")
    while True:
        try:
            text = input("  >>> ").strip()
            if not text:
                break
            predict(text)
        except (EOFError, KeyboardInterrupt):
            break
