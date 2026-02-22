import json
from pathlib import Path

from app.config import MAX_SAMPLES_PER_TASK, MODELS, OUTPUT_FILE, TASK_FILES, TASK_PROMPTS
from app.metrics import exact_accuracy, iou, prf1, wer
from app.models import call_model


def read_jsonl(path: str):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score(task: str, pred: str, truth):
    if task == "ocr":
        return {"wer": wer(pred, truth)}
    if task == "grounding":
        pred_bbox = None
        try:
            pred_bbox = json.loads(pred).get("bbox")
        except Exception:
            pred_bbox = None
        true_bbox = truth.get("bbox") if isinstance(truth, dict) else None
        return {"iou": iou(pred_bbox, true_bbox)}
    if task in {"table_extraction", "kv_extraction", "entity_extraction"}:
        return prf1(pred, truth)
    if task == "doc_understanding":
        return {"accuracy": exact_accuracy(pred, truth)}
    return {}


def main():
    all_results = []

    for model in MODELS:
        if not model.get("api_key"):
            print(f"Skipping {model['name']} (missing API key)")
            continue

        for task, file_path in TASK_FILES.items():
            samples = read_jsonl(file_path)[:MAX_SAMPLES_PER_TASK]
            if not samples:
                continue

            for sample in samples:
                prompt = f"{TASK_PROMPTS[task]}\n\nUser task: {sample.get('question', '')}"
                image_path = sample["image"]
                truth = sample.get("ground_truth")
                try:
                    pred = call_model(model, prompt, image_path)
                    metrics = score(task, pred, truth)
                    all_results.append(
                        {
                            "model": model["name"],
                            "task": task,
                            "id": sample.get("id"),
                            "prediction": pred,
                            "ground_truth": truth,
                            "metrics": metrics,
                        }
                    )
                    print(f"Done: {model['name']} | {task} | {sample.get('id')}")
                except Exception as e:
                    all_results.append(
                        {
                            "model": model["name"],
                            "task": task,
                            "id": sample.get("id"),
                            "error": str(e),
                        }
                    )
                    print(f"Error: {model['name']} | {task} | {sample.get('id')} | {e}")

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_FILE).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
