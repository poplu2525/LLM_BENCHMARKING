# Minimal Multi-Modal LLM Benchmarking (API-only)

This repository is a **very simple** starter for benchmarking document/vision tasks across multiple VLM APIs.

No local model training. No model downloads. API calls only.

## What this does

- Runs the same small set of tasks against configured models/APIs:
  - OCR
  - Visual Grounding
  - Table Extraction
  - Key-Value Extraction
  - Entity Extraction
  - Document Understanding (VQA)
- Computes lightweight metrics:
  - WER (OCR)
  - IoU (Grounding)
  - F1 / Precision / Recall (Extraction tasks)
  - VQA Accuracy
- Writes results to `outputs/results.json`.

## Project structure

- `app/config.py` - hardcoded config (models, paths, prompts)
- `app/models.py` - API wrappers (OpenAI-compatible and GLM)
- `app/metrics.py` - minimal metric functions
- `app/evaluate.py` - main benchmark script
- `datasets/` - place dataset JSONL files + images here

## Dataset download suggestions

Download these public datasets manually and place selected samples in `datasets/`.

### 1) DocVQA
- Source: https://www.docvqa.org/datasets
- Use for: OCR, KV extraction, entity extraction, doc understanding

### 2) ChartQA
- Source: https://github.com/vis-nlp/ChartQA
- Use for: document understanding / VQA on charts

### 3) InfographicVQA
- Source: https://github.com/nttmdlab-nlp/InfographicVQA
- Use for: complex visual reasoning

### 4) In-the-wild documents (your own)
- Invoices / receipts / PDFs converted to images
- Place images under `datasets/images/`

## Required local dataset format

Create one JSONL file per task:

- `datasets/ocr.jsonl`
- `datasets/grounding.jsonl`
- `datasets/table_extraction.jsonl`
- `datasets/kv_extraction.jsonl`
- `datasets/entity_extraction.jsonl`
- `datasets/doc_understanding.jsonl`

Each line is one sample.

### OCR sample
```json
{"id":"ocr_1","image":"datasets/images/invoice1.png","question":"Read all text exactly.","ground_truth":"Invoice #123 ..."}
```

### Grounding sample
```json
{"id":"gr_1","image":"datasets/images/doc1.png","question":"Locate the Invoice Number field.","ground_truth":{"bbox":[100,200,250,260]}}
```

### Table extraction sample
```json
{"id":"tbl_1","image":"datasets/images/table1.png","question":"Extract table as JSON rows.","ground_truth":{"rows":[{"item":"Pen","qty":"2"}]}}
```

### KV extraction sample
```json
{"id":"kv_1","image":"datasets/images/invoice2.png","question":"Extract invoice_number, invoice_date, total_amount as JSON.","ground_truth":{"invoice_number":"12345","invoice_date":"2024-11-01","total_amount":"245.00"}}
```

### Entity extraction sample
```json
{"id":"ent_1","image":"datasets/images/form1.png","question":"Extract entities (name, date, total) as JSON.","ground_truth":{"name":"John Doe","date":"2024-02-02","total":"99.00"}}
```

### Doc understanding sample
```json
{"id":"vqa_1","image":"datasets/images/chart1.png","question":"What is the highest category value?","ground_truth":"Revenue"}
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API keys

Set environment variables used by `app/config.py`:

```bash
export OPENAI_API_KEY="..."
export GLM_API_KEY="..."
export QWEN_API_KEY="..."   # if using compatible endpoint
export PADDLE_API_KEY="..." # if using compatible endpoint
```

## Run benchmark

```bash
python -m app.evaluate
```

Output:
- `outputs/results.json`

## Notes

- Keep only a small curated sample set initially (e.g., 20-50 images per task) for quick iteration.
- You can add/remove models by editing only `app/config.py`.
