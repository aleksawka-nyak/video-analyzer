# ============================================================
#  report/generator.py — генерация финального HTML-отчёта
# ============================================================

import os
import json
from datetime import datetime
from config import REPORT_DIR


def generate_report(summary: dict, video_name: str = "video") -> str:
    """
    Генерирует HTML-отчёт и JSON-дамп по результатам анализа.
    Возвращает путь к HTML-файлу.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = os.path.join(REPORT_DIR, f"report_{timestamp}.html")
    json_path = os.path.join(REPORT_DIR, f"report_{timestamp}.json")

    # Сохраняем JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Цвет риска
    risk = summary.get("llm_risk", "").lower()
    if "безопасный" in risk:
        risk_color = "#27ae60"
        risk_icon  = "✅"
    elif "деструктивный" in risk:
        risk_color = "#e74c3c"
        risk_icon  = "🚫"
    else:
        risk_color = "#f39c12"
        risk_icon  = "⚠️"

    # Строки объектов
    obj_rows = ""
    for ev in summary.get("object_events", []):
        obj_rows += f"""
        <tr>
          <td>{ev['label']}</td>
          <td>{ev['first_frame']} – {ev['last_frame']}</td>
          <td>{ev['duration_frames']}</td>
          <td>{ev['max_confidence']}</td>
        </tr>"""

    # Строки сцен
    scene_rows = ""
    for sc in summary.get("top_scenes", []):
        scene_rows += f"<li>{sc['scene']} — {sc['count']} кадров</li>"

    # Тексты
    ocr_list = "".join(f"<li>{t}</li>" for t in summary.get("ocr_unique_texts", [])[:30])

    # Сегменты речи
    seg_rows = ""
    for s in summary.get("speech_segments", [])[:20]:
        seg_rows += f"<tr><td>{s['start']}s</td><td>{s['end']}s</td><td>{s['text']}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <title>Отчёт анализа видео — {video_name}</title>
  <style>
    body     {{ font-family: Arial, sans-serif; margin: 30px; background: #f5f5f5; color: #333; }}
    h1       {{ color: #2c3e50; }}
    h2       {{ color: #34495e; border-bottom: 2px solid #bdc3c7; padding-bottom: 6px; }}
    .card    {{ background: white; border-radius: 8px; padding: 20px;
                margin: 16px 0; box-shadow: 0 2px 6px rgba(0,0,0,.08); }}
    .risk    {{ font-size: 1.4em; font-weight: bold; color: {risk_color}; }}
    table    {{ border-collapse: collapse; width: 100%; }}
    th, td   {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
    th       {{ background: #ecf0f1; }}
    ul       {{ margin: 0; padding-left: 20px; }}
    .meta    {{ color: #888; font-size: 0.9em; }}
  </style>
</head>
<body>
  <h1>📊 Отчёт анализа видео</h1>
  <p class="meta">Файл: <b>{video_name}</b> &nbsp;|&nbsp; Сгенерировано: {datetime.now().strftime("%d.%m.%Y %H:%M:%S")}</p>

  <!-- Оценка LLM -->
  <div class="card">
    <h2>🤖 Оценка LLM (Groq / Llama)</h2>
    <p class="risk">{risk_icon} {summary.get("llm_risk", "—")}</p>
    <p><b>Описание:</b> {summary.get("llm_summary", "—")}</p>
    <p><b>Тип контента:</b> {summary.get("llm_content_type", "—")}</p>
    <p><b>Причина оценки:</b> {summary.get("llm_risk_reasons", "—")}</p>
    <p><b>Темы:</b> {", ".join(summary.get("llm_topics", []))}</p>
    <p><b>Уверенность модели:</b> {summary.get("llm_confidence", "—")}</p>
  </div>

  <!-- Объекты (YOLO) -->
  <div class="card">
    <h2>🔍 Обнаруженные объекты (YOLO)</h2>
    <table>
      <tr><th>Объект</th><th>Кадры</th><th>Длительность (кадров)</th><th>Макс. уверенность</th></tr>
      {obj_rows or "<tr><td colspan='4'>Объекты не обнаружены</td></tr>"}
    </table>
  </div>

  <!-- Сцены (ResNet) -->
  <div class="card">
    <h2>🖼️ Топ сцен (ResNet)</h2>
    <ul>{scene_rows or "<li>Нет данных</li>"}</ul>
  </div>

  <!-- Аудио (Whisper) -->
  <div class="card">
    <h2>🎙️ Транскрипция речи (Whisper)</h2>
    <p><b>Язык:</b> {summary.get("speech_language", "—")}</p>
    <p><b>Полный текст:</b> {summary.get("speech_text", "—") or "—"}</p>
    <details>
      <summary>Сегменты по таймкодам</summary>
      <table>
        <tr><th>Начало</th><th>Конец</th><th>Текст</th></tr>
        {seg_rows or "<tr><td colspan='3'>Нет данных</td></tr>"}
      </table>
    </details>
  </div>

  <!-- Текст с кадров (OCR) -->
  <div class="card">
    <h2>📝 Текст с кадров (OCR)</h2>
    <ul>{ocr_list or "<li>Текст не найден</li>"}</ul>
  </div>

  <p class="meta">JSON-отчёт: {json_path}</p>
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[report] ✓ HTML-отчёт: {html_path}")
    print(f"[report] ✓ JSON-отчёт: {json_path}")
    return html_path
