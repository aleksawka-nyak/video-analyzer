# ============================================================
#  modules/pz3_ocr.py — ПЗ3: распознавание текста с кадров
#  Использует EasyOCR; ориентирован на субтитры и надписи
# ============================================================

import os
import numpy as np

from config import OCR_LANGUAGES, OCR_GPU

# EasyOCR инициализируется один раз — это дорогая операция
_reader = None

def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        print("[pz3] Инициализация EasyOCR…")
        _reader = easyocr.Reader(OCR_LANGUAGES, gpu=OCR_GPU, verbose=False)
    return _reader


def extract_text_from_frame(frame_data: dict,
                             min_confidence: float = 0.4) -> list[dict]:
    """
    Принимает словарь из pz1_preprocess (ключ 'ocr_ready' или 'original').
    Возвращает список распознанных текстовых блоков:
      [{ "text": str, "confidence": float, "bbox": list }, …]
    """
    reader = _get_reader()

    # Пробуем сначала ocr_ready (бинаризованный), потом оригинал
    ocr = frame_data.get("ocr_ready"); image = ocr if ocr is not None else frame_data.get("original")

    raw = reader.readtext(image, detail=1)

    blocks = []
    for (bbox, text, conf) in raw:
        text = text.strip()
        if conf >= min_confidence and len(text) > 1:
            blocks.append({
                "text":       text,
                "confidence": round(conf, 3),
                "bbox":       bbox,
                "frame_index": frame_data.get("frame_index", -1),
                "source_path": frame_data.get("path", ""),
            })

    return blocks


def extract_text_from_batch(frames_data: list[dict],
                             min_confidence: float = 0.4) -> list[dict]:
    """
    Прогоняет OCR по всем кадрам.
    Возвращает плоский список всех найденных текстовых блоков.
    """
    all_blocks = []

    for i, frame_data in enumerate(frames_data):
        blocks = extract_text_from_frame(frame_data, min_confidence)
        all_blocks.extend(blocks)

        if (i + 1) % 10 == 0:
            print(f"[pz3] OCR: обработано {i+1}/{len(frames_data)} кадров…")

    print(f"[pz3] ✓ Всего текстовых блоков найдено: {len(all_blocks)}")
    return all_blocks


# ── Точка входа ──────────────────────────────────────────────

if __name__ == "__main__":
    import glob
    import cv2
    from modules.pz1_preprocess import preprocess_frame

    from config import FRAMES_DIR

    paths  = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))[:20]
    frames = [preprocess_frame(cv2.imread(p)) for p in paths if cv2.imread(p) is not None]
    for i, f in enumerate(frames):
        f["frame_index"] = i

    blocks = extract_text_from_batch(frames)
    for b in blocks[:10]:
        print(f"  [{b['frame_index']}] {b['text']}  (conf={b['confidence']})")