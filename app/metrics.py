import json
import re


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().lower())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1]


def wer(pred: str, truth: str) -> float:
    p = _norm_text(pred).split()
    t = _norm_text(truth).split()
    if not t:
        return 0.0
    return levenshtein(" ".join(p), " ".join(t)) / max(1, len(" ".join(t)))


def iou(pred_bbox, true_bbox) -> float:
    if not pred_bbox or not true_bbox:
        return 0.0
    px1, py1, px2, py2 = pred_bbox
    tx1, ty1, tx2, ty2 = true_bbox
    ix1, iy1 = max(px1, tx1), max(py1, ty1)
    ix2, iy2 = min(px2, tx2), min(py2, ty2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    p_area = max(0, px2 - px1) * max(0, py2 - py1)
    t_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)
    union = p_area + t_area - inter
    return inter / union if union > 0 else 0.0


def _json_obj(x):
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x)
    except Exception:
        return {}


def prf1(pred, truth):
    p = _json_obj(pred)
    t = _json_obj(truth)
    p_items = set((k, str(v).strip().lower()) for k, v in p.items())
    t_items = set((k, str(v).strip().lower()) for k, v in t.items())
    tp = len(p_items & t_items)
    fp = len(p_items - t_items)
    fn = len(t_items - p_items)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def exact_accuracy(pred: str, truth: str) -> float:
    return 1.0 if _norm_text(pred) == _norm_text(truth) else 0.0
