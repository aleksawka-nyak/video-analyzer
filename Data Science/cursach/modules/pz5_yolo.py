# ============================================================
#  modules/pz5_yolo.py — ПЗ5: детекция объектов (YOLOv8)
# ============================================================

import os
import numpy as np
from config import YOLO_MODEL, YOLO_CONFIDENCE

_model = None

def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        print(f"[pz5] Загрузка YOLO: {YOLO_MODEL} …")
        _model = YOLO(YOLO_MODEL)
    return _model


def detect_objects_frame(frame_data: dict,
                          confidence: float = YOLO_CONFIDENCE) -> list[dict]:
    """
    Запускает YOLO на одном кадре.
    frame_data — словарь из pz1_preprocess (используем ключ 'original').
    Возвращает список объектов:
      [{ "label": str, "confidence": float, "bbox": [x1,y1,x2,y2] }, …]
    """
    model  = _get_model()
    image  = frame_data.get("original")

    results = model.predict(image, conf=confidence, verbose=False)

    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "label":       r.names[int(box.cls)],
                "confidence":  round(float(box.conf), 3),
                "bbox":        [round(x, 1) for x in box.xyxy[0].tolist()],
                "frame_index": frame_data.get("frame_index", -1),
                "source_path": frame_data.get("path", ""),
            })

    return detections


def detect_objects_batch(frames_data: list[dict],
                          confidence: float = YOLO_CONFIDENCE) -> list[dict]:
    """
    Прогоняет YOLO по всем кадрам.
    Возвращает плоский список всех детекций.
    """
    all_detections = []

    for i, frame_data in enumerate(frames_data):
        dets = detect_objects_frame(frame_data, confidence)
        all_detections.extend(dets)

        if (i + 1) % 10 == 0:
            print(f"[pz5] YOLO: {i+1}/{len(frames_data)} кадров…")

    # Статистика по классам
    from collections import Counter
    counts = Counter(d["label"] for d in all_detections)
    print(f"[pz5] ✓ Всего детекций: {len(all_detections)}")
    print(f"[pz5]   Топ объекты: {counts.most_common(5)}")

    return all_detections


# ── Точка входа ──────────────────────────────────────────────

if __name__ == "__main__":
    import cv2, glob
    from config import FRAMES_DIR
    from modules.pz1_preprocess import preprocess_frame

    paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))[:10]
    frames = []
    for i, p in enumerate(paths):
        f = cv2.imread(p)
        if f is not None:
            d = preprocess_frame(f)
            d["frame_index"] = i
            d["path"] = p
            frames.append(d)

    detections = detect_objects_batch(frames)
    for d in detections[:10]:
        print(f"  [{d['frame_index']}] {d['label']} ({d['confidence']})")
