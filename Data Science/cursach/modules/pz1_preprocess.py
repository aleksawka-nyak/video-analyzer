# ============================================================
#  modules/pz1_preprocess.py — ПЗ1: предобработка кадров
#  Переработано: убрана привязка к счётчику,
#  теперь универсальная подготовка кадров для OCR и детекции
# ============================================================

import os
import cv2
import numpy as np

from config import FRAMES_DIR


def preprocess_frame(frame: np.ndarray) -> dict:
    """
    Принимает кадр (numpy array BGR).
    Возвращает словарь с обработанными версиями:
      - original   : исходный кадр
      - gray       : оттенки серого
      - enhanced   : улучшенный контраст (CLAHE)
      - ocr_ready  : бинаризованный для OCR
      - detect_ready: нормализованный для детекции объектов
    """
    # Серый
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Улучшение контраста через CLAHE (хорошо работает на тёмных сценах)
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced  = clahe.apply(gray)

    # Для OCR: адаптивный порог
    ocr_ready = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    # Для детекции: масштабируем в 640x640 (стандарт YOLO), нормализуем
    resized       = cv2.resize(frame, (640, 640))
    detect_ready  = resized.astype(np.float32) / 255.0

    return {
        "original":     frame,
        "gray":         gray,
        "enhanced":     enhanced,
        "ocr_ready":    ocr_ready,
        "detect_ready": detect_ready,
    }


def preprocess_batch(frame_paths: list[str],
                     save_preprocessed: bool = False,
                     output_dir: str = FRAMES_DIR) -> list[dict]:
    """
    Обрабатывает список кадров (путей к файлам).
    Возвращает список словарей с обработанными версиями каждого кадра.

    save_preprocessed=True — дополнительно сохраняет enhanced версии на диск
    (удобно для отладки).
    """
    results = []

    if save_preprocessed:
        prep_dir = os.path.join(output_dir, "preprocessed")
        os.makedirs(prep_dir, exist_ok=True)

    for i, path in enumerate(frame_paths):
        frame = cv2.imread(path)
        if frame is None:
            print(f"[pz1] Пропуск (не читается): {path}")
            continue

        processed = preprocess_frame(frame)
        processed["path"] = path          # сохраняем исходный путь для трассировки
        processed["frame_index"] = i

        if save_preprocessed:
            out_path = os.path.join(prep_dir, f"enhanced_{i:06d}.jpg")
            cv2.imwrite(out_path, processed["enhanced"])

        results.append(processed)

    print(f"[pz1] ✓ Предобработано кадров: {len(results)}")
    return results


# ── Точка входа (для ручного запуска / отладки) ───────────────

if __name__ == "__main__":
    import glob

    pattern = os.path.join(FRAMES_DIR, "*.jpg")
    paths   = sorted(glob.glob(pattern))

    if not paths:
        print(f"Кадры не найдены в {FRAMES_DIR}")
    else:
        print(f"Найдено кадров: {len(paths)}")
        batch = preprocess_batch(paths, save_preprocessed=True)
        print(f"Обработано: {len(batch)}")
