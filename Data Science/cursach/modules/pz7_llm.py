# ============================================================
#  modules/pz7_llm.py — ПЗ7: анализ контента через LLM (Groq)
# ============================================================

import os
import json
from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL, GROQ_MAX_TOKENS


def _get_client() -> Groq:
    key = GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
    if not key:
        raise ValueError("[pz7] GROQ_API_KEY не задан. Установите переменную окружения.")
    return Groq(api_key=key)


def analyze_content(
    ocr_texts:    list[str],
    whisper_text: str,
    yolo_objects: list[str],
    resnet_scenes: list[str],
) -> dict:
    """
    Отправляет собранные данные в LLM и получает структурированный анализ.
    Возвращает словарь:
      {
        "summary":         str,   # краткое описание видео
        "detected_topics": list,  # основные темы
        "content_type":    str,   # тип контента (информационный / развлекательный / …)
        "risk_assessment": str,   # оценка на деструктивность
        "confidence":      str,   # уверенность модели
        "raw_response":    str,   # сырой ответ LLM
      }
    """
    client = _get_client()

    # Готовим краткое резюме собранных данных для промпта
    ocr_sample    = "; ".join(set(ocr_texts[:30]))[:500]
    yolo_sample   = ", ".join(set(yolo_objects[:50]))[:300]
    resnet_sample = ", ".join(set(resnet_scenes[:20]))[:300]
    whisper_sample = whisper_text[:800]

    prompt = f"""
Ты — аналитическая система видеомодерации. На вход поступают результаты автоматического анализа видеофайла.

ДАННЫЕ АНАЛИЗА:
- Текст с кадров (OCR): {ocr_sample or 'нет данных'}
- Речь из аудио (Whisper): {whisper_sample or 'нет данных'}
- Объекты на кадрах (YOLO): {yolo_sample or 'нет данных'}
- Классификация сцен (ResNet): {resnet_sample or 'нет данных'}

Выполни анализ и верни ответ СТРОГО в формате JSON (без markdown, только JSON):
{{
  "summary": "краткое описание содержимого видео (2-3 предложения)",
  "detected_topics": ["тема1", "тема2", "тема3"],
  "content_type": "тип контента",
  "risk_assessment": "оценка: безопасный / требует проверки / деструктивный",
  "risk_reasons": "объяснение оценки",
  "confidence": "высокая / средняя / низкая"
}}
""".strip()

    print("[pz7] Отправка запроса в LLM…")
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=GROQ_MAX_TOKENS,
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()

    # Парсим JSON
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Если вдруг модель добавила markdown — чистим
        import re
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        try:
            parsed = json.loads(clean)
        except Exception:
            parsed = {"summary": raw, "raw_response": raw}

    parsed["raw_response"] = raw
    print(f"[pz7] ✓ Оценка контента: {parsed.get('risk_assessment', '?')}")
    return parsed


# ── Точка входа ──────────────────────────────────────────────

if __name__ == "__main__":
    result = analyze_content(
        ocr_texts     = ["DUNE", "PART TWO", "Coming Soon"],
        whisper_text  = "The future is uncertain. We must fight for our survival.",
        yolo_objects  = ["person", "person", "horse", "car"],
        resnet_scenes = ["seashore", "sandbar", "cliff"],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
