# 🛡️ Detection of Cyberbullying on Twitter (X)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-ffcc00)
![License](https://img.shields.io/badge/License-MIT-green)

A comprehensive Machine Learning project aimed at detecting and classifying cyberbullying on Twitter. This project fine-tunes a Transformer-based language model to accurately identify instances of cyberbullying, categorizing them into distinct classes to aid in automated moderation and protection.

**HuggingFace Model:** [riyan001/cyberbullying-detector-v2](https://huggingface.co/riyan001/cyberbullying-detector-v2)

---

## 🚀 Features
- **High Accuracy:** Fine-tuned on a substantial dataset of over 44,000 tweets.
- **Multi-Class Classification:** Differentiates between normal tweets, general harassment, and group-targeted hate speech.
- **Ready-to-Use Inference:** Simple Python script to classify input text in real-time.
- **HuggingFace Integration:** Model weights are hosted on HuggingFace Hub for seamless downloading and caching.

---

## 📂 Project Structure

```
.
├── notebooks/
│   └── cyberbullying_training.ipynb        # Comprehensive training pipeline and EDA
├── data/
│   ├── final_dataset.csv                   # Main dataset (44,109 rows)
│   └── gpt_labeled.csv                     # Dataset refined via GPT-4o reclassification
├── evaluation/
│   └── confusion_matrix.png                # Visual performance evaluation on test set
├── inference/
│   └── inference.py                        # Standalone script for real-time inference
└── README.md                               # Project documentation
```

---

## 🛠️ Installation & Usage

It is highly recommended to use a virtual environment. 

### 1. Install Dependencies
```bash
pip install transformers torch
```

### 2. Run Inference
The `inference/inference.py` script automatically downloads the model weights (~499 MB) from the HuggingFace Hub on the first run. 

```bash
python inference/inference.py
```

*Example Output:*
```text
═*57
  CYBERBULLYING DETECTOR  —  riyan001/cyberbullying-detector-v2
═*57

  Text  : you are such a pathetic ugly loser nobody likes you
  Label : Harassment
  Conf  : ████████████████████ 99.4%
  ───────────────────────────────────────────────────────
```
You can also run the script in interactive mode to test your own sentences!

---

## 📊 Dataset & Methodology

The dataset comprises **44,109 tweets** categorized into 3 distinct classes. To ensure high data quality and address ambiguities in the initial dataset, **GPT-4o** was utilized for reclassification and label refinement, creating a highly robust training corpus. 

- **Training Details:** The model was trained using HuggingFace's `Trainer` API, applying techniques like dynamic padding and learning rate scheduling to optimize performance.
- **Evaluation:** The model demonstrates strong performance across all classes. See `evaluation/confusion_matrix.png` for a detailed breakdown of predictions vs. actual labels.

---

## 🎓 About
This project was developed as part of a University Masters Project (CO4804). 
