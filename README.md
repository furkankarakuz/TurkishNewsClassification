# TurkishNewsClassification

Fine-tuned BERTurk model for **Turkish news category classification** (13 categories) — training notebook, reusable source modules, and a Gradio app.

🤗 **Model:** `username/turkish-news-classifier` (update after training and pushing to the Hub)

## Overview

This project fine-tunes [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) to classify Turkish news articles into one of thirteen categories. It is based on the [TurkishEmotionClassification](https://github.com/furkankarakuz/TurkishEmotionClassification) project — same code structure, training pipeline, and evaluation approach, adapted to a different dataset and label set.

Dataset: 42000 Turkish News Texts in 13 Classes (YTÜ KEMİK NLP Group corpus, ~42K raw Turkish news articles).

> **Status: real dataset added.** The `data/` folder now contains the full
> converted dataset (~40,000 rows), produced by running `prepare_data.py` on the
> raw 13-folder Kaggle corpus. The old 4-row placeholder CSV has been replaced.
> Training can now be run directly from the notebook under `notebooks/`.

## Project structure

```
TurkishNewsClassification/
├── data/            # Dataset (CSV) — full ~40,000-row dataset
├── notebooks/        # Training notebook (data prep, fine-tuning, evaluation)
├── src/               # Reusable Python modules (data processing, training, evaluation, visualization) — unchanged from the emotion project
├── prepare_data.py    # One-off script: 13-folder raw txt dataset -> single CSV
├── app.py             # Gradio app to try the model interactively
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```
git clone https://github.com/<your-username>/TurkishNewsClassification.git
cd TurkishNewsClassification
pip install -r requirements.txt
```

## Usage

### Prepare the data

Download the Kaggle dataset (13 folders of raw `.txt` files) and convert it to a single CSV:

```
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

```
python app.py
```

## Model details

|                     |                                                                                  |
| ------------------- | -------------------------------------------------------------------------------- |
| Base model          | `dbmdz/bert-base-turkish-cased`                                                  |
| Task                | Single-label, multi-class classification                                         |
| Language            | Turkish (`tr`)                                                                   |
| Classes             | 13                                                                               |
| Max sequence length | 256 (dynamic padding) — tentative, revisit once real text-length stats are known |
| Batch size          | 32                                                                               |
| Learning rate       | 2e-5 (linear, warmup ratio 0.1)                                                  |
| Epochs              | 10 (early stopping, patience 2)                                                  |
| Loss                | class-weighted cross-entropy                                                     |
| Best-model metric   | macro-F1                                                                         |
| Seed                | 42                                                                               |

## Limitations

The model is trained on Turkish news articles collected between roughly 2010–2013 and may not reflect current topics, entities, or writing style. Category boundaries in the raw 13-class corpus can overlap (e.g. `genel`/`guncel`/`turkiye`); if that proves too noisy in practice, consider collapsing to the cleaner, better-known 7-class TTC-4900 subset (`dunya`, `ekonomi`, `kultur`, `saglik`, `siyaset`, `spor`, `teknoloji`) derived from the same corpus. It is not intended for languages other than Turkish or for categories outside the trained set.
