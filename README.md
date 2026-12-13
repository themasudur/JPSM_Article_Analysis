# JPSM Article Analysis

A Python workflow for extracting article text and training a BERTopic model for the *Journal of Pain and Symptom Management* articles. The study compares two citation windows: 
- 2005–2014 (D1) and
- 2015–2024 (D2)

The data contains 102 entries per window, 27 shared DOIs, and 177 unique articles.

- [`extract_data.py`](extract_data.py): reads data, selects articles, extracts text from local PDFs or saved extracted text, and prepares corpus.
- [`run_bertopic.py`](run_bertopic.py): embeds the extracted text, fits BERTopic, ranks distinct topic terms, and assigns articles by citation window.

## Setup

```bash
python3.12 -m venv .venv
python -m pip install -r requirements.txt
```
The BERTopic model normally downloads the `sentence-transformers/all-MiniLM-L6-v2` checkpoint on first use. If you already have the pinned checkpoint locally, pass `--model-path /path/to/checkpoint`.

## Navigation

```bash
python extract_data.py --study \
  --citations 'data/raw/data_citation.csv' \
  --ranked-d1 data/raw/top100_citationD1.csv \
  --ranked-d2 data/raw/top100_citationD2.csv \
  --pdf-dir data/raw/pdfs \
  --output data/processed

python run_bertopic.py --study \
  --corpus data/processed/corpus.jsonl \
  --baseline-package data/raw/BERTopic_K10.zip \
  --output results/
```
