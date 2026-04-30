# ============================================================
#  modules/pz8_postprocess.py — ПЗ8: постобработка результатов
#  - Дедупликация текстов (OCR + Whisper)
#  - Склейка детекций объектов (YOLO)
# ============================================================

from difflib import SequenceMatcher
from collections import defaultdict
from config import TEXT_DEDUP_THRESHOLD, DETECTION_MERGE_GAP


# ── Дедупликация текста ───────────────────────────────────────

def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def deduplicate_texts(blocks: list[dict],
                       threshold: float = TEXT_DEDUP_THRESHOLD) -> list[dict]:
    """
    Удаляет почти одинаковые текстовые блоки (OCR).
    Два блока считаются дублями, если similarity >= threshold.
    Возвращает очищенный список уникальных блоков.
    """
    if not blocks:
        return []

    unique = []
    for block in blocks:
        text = block.get("text", "").strip()
        if not text:
            continue

        is_dup = any(
            _similarity(text, u.get("text", "")) >= threshold
            for u in unique
        )
        if not is_dup:
            unique.append(block)

    print(f"[pz8] Текст: {len(blocks)} блоков → {len(unique)} уникальных")
    return unique


def deduplicate_whisper_segments(segments: list[dict],
                                  threshold: float = TEXT_DEDUP_THRESHOLD) -> list[dict]:
    """
    Дедуплицирует сегменты Whisper (бывают повторы при тишине).
    """
    unique = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        is_dup = any(
            _similarity(text, u.get("text", "")) >= threshold
            for u in unique
        )
        if not is_dup:
            unique.append(seg)

    print(f"[pz8] Whisper: {len(segments)} сегментов → {len(unique)} уникальных")
    return unique


# ── Склейка детекций ──────────────────────────────────────────

def merge_detections(detections: list[dict],
                     gap: int = DETECTION_MERGE_GAP) -> list[dict]:
    """
    Склеивает срабатывания одного и того же объекта на соседних кадрах.
    Если объект 'person' найден на кадрах 1,2,3,4,5 — это одно событие,
    а не пять отдельных.

    Возвращает список событий:
      [{ "label": str, "first_frame": int, "last_frame": int,
         "duration_frames": int, "max_confidence": float }, …]
    """
    if not detections:
        return []

    # Группируем по метке
    by_label = defaultdict(list)
    for d in detections:
        by_label[d["label"]].append(d)

    events = []

    for label, items in by_label.items():
        # Сортируем по номеру кадра
        items.sort(key=lambda x: x["frame_index"])

        # Склеиваем пробелы <= gap
        start     = items[0]["frame_index"]
        end       = items[0]["frame_index"]
        max_conf  = items[0]["confidence"]

        for item in items[1:]:
            fi = item["frame_index"]
            if fi - end <= gap:
                end      = fi
                max_conf = max(max_conf, item["confidence"])
            else:
                events.append({
                    "label":            label,
                    "first_frame":      start,
                    "last_frame":       end,
                    "duration_frames":  end - start + 1,
                    "max_confidence":   round(max_conf, 3),
                })
                start    = fi
                end      = fi
                max_conf = item["confidence"]

        # Последнее событие
        events.append({
            "label":            label,
            "first_frame":      start,
            "last_frame":       end,
            "duration_frames":  end - start + 1,
            "max_confidence":   round(max_conf, 3),
        })

    events.sort(key=lambda x: x["first_frame"])
    print(f"[pz8] Детекции: {len(detections)} срабатываний → {len(events)} событий")
    return events


# ── Финальная сборка данных ───────────────────────────────────

def build_summary(
    ocr_blocks:     list[dict],
    whisper_result: dict,
    yolo_detections: list[dict],
    resnet_results:  list[dict],
    llm_analysis:    dict,
) -> dict:
    """
    Собирает все постобработанные данные в единый словарь-сводку.
    """
    clean_ocr      = deduplicate_texts(ocr_blocks)
    clean_whisper  = deduplicate_whisper_segments(
        whisper_result.get("segments", [])
    )
    merged_objects = merge_detections(yolo_detections)

    # Топ-5 сцен по ResNet
    from collections import Counter
    scene_counts = Counter(r["label"] for r in resnet_results)
    top_scenes   = [{"scene": k, "count": v}
                    for k, v in scene_counts.most_common(5)]

    return {
        "ocr_unique_texts":   [b["text"] for b in clean_ocr],
        "speech_text":        whisper_result.get("text", ""),
        "speech_language":    whisper_result.get("language", ""),
        "speech_segments":    clean_whisper,
        "object_events":      merged_objects,
        "top_scenes":         top_scenes,
        "llm_summary":        llm_analysis.get("summary", ""),
        "llm_topics":         llm_analysis.get("detected_topics", []),
        "llm_content_type":   llm_analysis.get("content_type", ""),
        "llm_risk":           llm_analysis.get("risk_assessment", ""),
        "llm_risk_reasons":   llm_analysis.get("risk_reasons", ""),
        "llm_confidence":     llm_analysis.get("confidence", ""),
    }
