# Minimal Multi-Modal LLM Benchmarking (API-only)

This is a **simple, API-only** benchmark runner for document/vision tasks.

- No local model training
- No model weight downloads
- You only call model APIs

---

## 1) What this benchmark covers

Tasks:
- OCR
- Visual Grounding
- Table Extraction
- Key-Value Extraction
- Entity Extraction
- Document Understanding (VQA)

Metrics:
- OCR -> WER
- Grounding -> IoU
- Extraction tasks -> Precision / Recall / F1
- Doc understanding -> Accuracy

---

## 2) Folder layout you should follow (very important)

```text
LLM_BENCHMARKING/
  app/
  datasets/
    images/                 # your local images used by JSONL files
    ocr.jsonl
    grounding.jsonl
    table_extraction.jsonl
    kv_extraction.jsonl
    entity_extraction.jsonl
    doc_understanding.jsonl
  raw_datasets/             # full raw downloaded datasets go here
    ChartQA/
    DocVQA/
    InfographicVQA/
```

`raw_datasets/` is for downloaded original files.
`datasets/*.jsonl` are the files actually used by `python -m app.evaluate`.

---

## 3) Exactly what to download

### A) ChartQA
- Source: https://github.com/vis-nlp/ChartQA
- **Yes, download the full dataset package** (train/val/test) if possible.
- If storage is limited, at least keep `val` and `test` because those are used for evaluation.

### B) DocVQA
- Source: https://www.docvqa.org/datasets
- Download the dataset release files for document QA tasks.
- Keep all splits if possible; at least validation/test.

### C) InfographicVQA
- Source: https://github.com/nttmdlab-nlp/InfographicVQA
- Download full package if possible; minimum val/test for evaluation.

---

## 4) Where to place downloaded files

After downloading and extracting:

- Put ChartQA extracted folder under: `raw_datasets/ChartQA/`
- Put DocVQA extracted folder under: `raw_datasets/DocVQA/`
- Put InfographicVQA extracted folder under: `raw_datasets/InfographicVQA/`

Your final layout should look like:

```text
raw_datasets/
  ChartQA/
    ... (original files from download)
  DocVQA/
    ... (original files from download)
  InfographicVQA/
    ... (original files from download)
```

Do not rename internal files unless necessary.

---

## 5) Generate JSONL files after download (single command)

Run:

```bash
python -m app.build_jsonl
```

What this command does:
1. Scans `raw_datasets/` recursively for `*.json` in `val`/`test` filenames.
2. Auto-builds `datasets/doc_understanding.jsonl` from VQA-style records (`question`, `answer`, image path fields).
3. Creates empty starter files for:
   - `datasets/ocr.jsonl`
   - `datasets/grounding.jsonl`
   - `datasets/table_extraction.jsonl`
   - `datasets/kv_extraction.jsonl`
   - `datasets/entity_extraction.jsonl`

Why only doc_understanding is auto-generated:
- ChartQA/DocVQA/InfographicVQA are naturally QA-style datasets.
- OCR, grounding, table/KV/entity extraction usually need task-specific labels/format conversions.

---

## 6) How to fill remaining task JSONL files

These files are line-by-line JSON (`.jsonl`) where each line is one sample.

### OCR (`datasets/ocr.jsonl`)
```json
{"id":"ocr_1","image":"datasets/images/invoice1.png","question":"Read all text exactly.","ground_truth":"Invoice #123 ..."}
```

### Grounding (`datasets/grounding.jsonl`)
```json
{"id":"gr_1","image":"datasets/images/doc1.png","question":"Locate the Invoice Number field.","ground_truth":{"bbox":[100,200,250,260]}}
```

### Table extraction (`datasets/table_extraction.jsonl`)
```json
{"id":"tbl_1","image":"datasets/images/table1.png","question":"Extract table as JSON rows.","ground_truth":{"rows":[{"item":"Pen","qty":"2"}]}}
```

### KV extraction (`datasets/kv_extraction.jsonl`)
```json
{"id":"kv_1","image":"datasets/images/invoice2.png","question":"Extract invoice_number, invoice_date, total_amount as JSON.","ground_truth":{"invoice_number":"12345","invoice_date":"2024-11-01","total_amount":"245.00"}}
```

### Entity extraction (`datasets/entity_extraction.jsonl`)
```json
{"id":"ent_1","image":"datasets/images/form1.png","question":"Extract entities (name, date, total) as JSON.","ground_truth":{"name":"John Doe","date":"2024-02-02","total":"99.00"}}
```

### Doc understanding (`datasets/doc_understanding.jsonl`)
```json
{"id":"vqa_1","image":"raw_datasets/ChartQA/path/to/image.png","question":"What is the highest category value?","ground_truth":"Revenue"}
```

---

## 7) Setup and run

### Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### API keys
```bash
export OPENAI_API_KEY="..."
export GLM_API_KEY="..."
export QWEN_API_KEY="..."
```

### Generate JSONL
```bash
python -m app.build_jsonl
```

### Run benchmark
```bash
python -m app.evaluate
```

Output file:
- `outputs/results.json`

---

## 8) Very short checklist

1. Download full ChartQA / DocVQA / InfographicVQA.
2. Extract into `raw_datasets/ChartQA`, `raw_datasets/DocVQA`, `raw_datasets/InfographicVQA`.
3. Run `python -m app.build_jsonl`.
4. Manually fill non-VQA JSONL files (ocr/grounding/table/kv/entity).
5. Run `python -m app.evaluate`.
