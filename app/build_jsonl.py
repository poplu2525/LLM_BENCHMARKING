import json
from pathlib import Path

from app.config import TASK_FILES

RAW_ROOT = Path("raw_datasets")
USE_SPLITS = {"val", "test"}  # change if needed


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _iter_records(node):
    if isinstance(node, dict):
        if "question" in node and ("answer" in node or "answers" in node):
            yield node
        for v in node.values():
            yield from _iter_records(v)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_records(item)


def _pick_first(d, keys):
    for k in keys:
        if k in d and d[k]:
            return d[k]
    return None


def _to_text_answer(record):
    ans = _pick_first(record, ["answer", "answers", "label"])
    if isinstance(ans, list):
        return str(ans[0]) if ans else ""
    if isinstance(ans, dict):
        return json.dumps(ans, ensure_ascii=False)
    return str(ans or "")


def _resolve_image(raw_root: Path, image_value):
    if not image_value:
        return None
    image_value = str(image_value)
    p = raw_root / image_value
    if p.exists():
        return p
    by_name = list(raw_root.rglob(Path(image_value).name))
    return by_name[0] if by_name else None


def build_doc_understanding():
    out = []
    if not RAW_ROOT.exists():
        return out

    json_files = [p for p in RAW_ROOT.rglob("*.json") if any(s in p.name.lower() for s in USE_SPLITS)]

    idx = 0
    for jf in json_files:
        data = _load_json(jf)
        if data is None:
            continue

        for rec in _iter_records(data):
            q = _pick_first(rec, ["question", "query"])
            if not q:
                continue

            image_val = _pick_first(rec, ["image", "image_path", "img", "imgname", "image_local_name"])
            image_path = _resolve_image(RAW_ROOT, image_val)
            if not image_path:
                continue

            gt = _to_text_answer(rec)
            rel_img = image_path.as_posix()
            out.append(
                {
                    "id": f"auto_vqa_{idx}",
                    "image": rel_img,
                    "question": str(q),
                    "ground_truth": gt,
                }
            )
            idx += 1

    return out


def write_jsonl(path: str, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    # Auto-generate only doc_understanding reliably from common VQA-style datasets.
    doc_rows = build_doc_understanding()
    write_jsonl(TASK_FILES["doc_understanding"], doc_rows)

    # Keep other task files present and empty by default; fill manually for task-specific GT.
    for task in ["ocr", "grounding", "table_extraction", "kv_extraction", "entity_extraction"]:
        write_jsonl(TASK_FILES[task], [])

    print(f"Generated {len(doc_rows)} rows -> {TASK_FILES['doc_understanding']}")
    print("Created empty starter files for: ocr, grounding, table_extraction, kv_extraction, entity_extraction")


if __name__ == "__main__":
    main()
