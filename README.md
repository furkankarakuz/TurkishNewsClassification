# TurkishNewsClassification

Fine-tuned BERTurk model for **Turkish news category classification** (13 categories) — training notebook, reusable source modules, and a Gradio app.

🤗 **Model:** `username/turkish-news-classifier` (update after training and pushing to the Hub)

## Overview

This project fine-tunes [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased)
to classify Turkish news articles into one of thirteen categories. It is based on the
[TurkishEmotionClassification](https://github.com/furkankarakuz/TurkishEmotionClassification) project —
same code structure, training pipeline, and evaluation approach, adapted to a different dataset and label set.

Dataset: [42000 Turkish News Texts in 13 Classes](https://www.kaggle.com/datasets/oktayozturk010/42000-news-text-in-13-classes)
(YTÜ KEMİK NLP Group corpus, ~42K raw Turkish news articles).

> **Status: data pipeline not yet run on the real dataset.** The `data/` CSV in this
> repo is a 4-row placeholder built from sample files, used only to verify the code
> path end-to-end. Replace it with the real converted dataset (see `prepare_data.py`)
> before training.

## Categories

The model predicts one of thirteen classes. The exact label strings and their
distribution depend on the real dataset's folder names — **update this table**
once `prepare_data.py` has been run on the full corpus. Based on the dataset's
own documentation, the approximate distribution is:

| Label (tentative) | Approx. count |
|---|---:|
| `spor` | 9,997 |
| `genel` | 6,673 |
| `guncel` | 5,847 |
| `dunya` | 3,724 |
| `ekonomi` | 3,265 |
| `magazin` | 2,792 |
| `planet` | 1,953 |
| `turkiye` | 1,939 |
| `siyaset` | 1,849 |
| `saglik` | 1,383 |
| `kultursanat` | 1,155 |
| `teknoloji` | ? |
| (13th class) | ? |

⚠️ Classes are **imbalanced** (~9x between the largest and smallest) — this is why
the class-weighted loss in `src/trainer.py` matters more here than it did for the
(fairly balanced) emotion dataset.

## Project structure

```
TurkishNewsClassification/
├── data/            # Dataset (CSV) — currently a 4-row placeholder
├── notebooks/        # Training notebook (data prep, fine-tuning, evaluation)
├── src/               # Reusable Python modules (data processing, training, evaluation, visualization) — unchanged from the emotion project
├── prepare_data.py    # One-off script: 13-folder raw txt dataset -> single CSV
├── app.py             # Gradio app to try the model interactively
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/TurkishNewsClassification.git
cd TurkishNewsClassification
pip install -r requirements.txt
```

## Usage

### Prepare the data

Download the [Kaggle dataset](https://www.kaggle.com/datasets/oktayozturk010/42000-news-text-in-13-classes)
(13 folders of raw `.txt` files) and convert it to a single CSV:

```bash
python prepare_data.py --data_dir /path/to/news --output data/turkish_news_13class_dataset.csv
```

### Use the model directly

```python
from transformers import pipeline

pipe = pipeline("text-classification", model="username/turkish-news-classifier")
print(pipe("Galatasaray, derbi maçında rakibini 3-1 yendi."))
# [{'label': 'spor', 'score': 0.97}]
```

### Run the Gradio app

```bash
python app.py
```

### Train it yourself

Open the notebook under `notebooks/` and run the cells. It covers data cleaning,
a stratified train/validation/test split, class-weighted fine-tuning, and
evaluation on the test set.

## Model details

| | |
|--------------------|------------------------------------------|
| Base model | `dbmdz/bert-base-turkish-cased` |
| Task | Single-label, multi-class classification |
| Language | Turkish (`tr`) |
| Classes | 13 |
| Max sequence length | 256 (dynamic padding) — tentative, revisit once real text-length stats are known |
| Batch size | 32 |
| Learning rate | 2e-5 (linear, warmup ratio 0.1) |
| Epochs | 10 (early stopping, patience 2) |
| Loss | class-weighted cross-entropy |
| Best-model metric | macro-F1 |
| Seed | 42 |

## Results

*Pending — fill in after training on the real dataset (accuracy, macro-F1,
per-class precision/recall/F1, confusion matrix, per-epoch validation table,
same format as the emotion project's README).*

## Limitations

The model is trained on Turkish news articles collected between roughly 2010–2013
and may not reflect current topics, entities, or writing style. Category boundaries
in the raw 13-class corpus can overlap (e.g. `genel`/`guncel`/`turkiye`); if that
proves too noisy in practice, consider collapsing to the cleaner, better-known
7-class TTC-4900 subset (`dunya`, `ekonomi`, `kultur`, `saglik`, `siyaset`, `spor`,
`teknoloji`) derived from the same corpus. It is not intended for languages other
than Turkish or for categories outside the trained set.
