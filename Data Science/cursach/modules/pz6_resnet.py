# ============================================================
#  modules/pz6_resnet.py — ПЗ6: классификация сцен (ResNet50)
# ============================================================

import os
import numpy as np
from config import RESNET_TOPK

_model      = None
_preprocess = None
_categories = None

def _get_model():
    global _model, _preprocess, _categories
    if _model is None:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T

        print("[pz6] Загрузка ResNet50 (ImageNet)…")
        weights    = models.ResNet50_Weights.IMAGENET1K_V2
        _model     = models.resnet50(weights=weights)
        _model.eval()

        _preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225]),
        ])
        _categories = weights.meta["categories"]
        print("[pz6] ✓ Модель загружена")

    return _model, _preprocess, _categories


def classify_frame(frame_data: dict, topk: int = RESNET_TOPK) -> list[dict]:
    """
    Классифицирует кадр с помощью ResNet50.
    Возвращает топ-K классов:
      [{ "label": str, "confidence": float }, …]
    """
    import torch

    model, preprocess, categories = _get_model()
    image = frame_data.get("original")

    # BGR → RGB
    rgb    = image[:, :, ::-1].copy()
    tensor = preprocess(rgb).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    top_probs, top_idxs = probs.topk(topk)

    results = []
    for prob, idx in zip(top_probs.tolist(), top_idxs.tolist()):
        results.append({
            "label":       categories[idx],
            "confidence":  round(prob, 4),
            "frame_index": frame_data.get("frame_index", -1),
            "source_path": frame_data.get("path", ""),
        })

    return results


def classify_batch(frames_data: list[dict],
                   topk: int = RESNET_TOPK,
                   step: int = 5) -> list[dict]:
    """
    Классифицирует каждый step-й кадр (не нужно каждый — они похожи).
    Возвращает плоский список результатов.
    """
    all_results = []

    subset = frames_data[::step]
    print(f"[pz6] Классификация {len(subset)} кадров (каждый {step}-й)…")

    for i, frame_data in enumerate(subset):
        preds = classify_frame(frame_data, topk)
        all_results.extend(preds)

    # Топ сцен по всему видео
    from collections import Counter
    counts = Counter(r["label"] for r in all_results)
    print(f"[pz6] ✓ Топ сцены: {counts.most_common(5)}")

    return all_results


# ── Точка входа ──────────────────────────────────────────────

if __name__ == "__main__":
    import cv2, glob
    from config import FRAMES_DIR
    from modules.pz1_preprocess import preprocess_frame

    paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))[:20]
    frames = []
    for i, p in enumerate(paths):
        f = cv2.imread(p)
        if f is not None:
            d = preprocess_frame(f)
            d["frame_index"] = i
            d["path"] = p
            frames.append(d)

    results = classify_batch(frames)
    for r in results[:5]:
        print(f"  [{r['frame_index']}] {r['label']} ({r['confidence']})")
