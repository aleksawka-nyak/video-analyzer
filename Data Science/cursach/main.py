# ============================================================
#  main.py — главный pipeline
#  Запуск: python main.py
# ============================================================

import os
import sys
import warnings
warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Добавляем корень проекта в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.pz2_extractor   import download_video, extract_frames, extract_audio
from modules.pz1_preprocess  import preprocess_batch
from modules.pz3_ocr         import extract_text_from_batch
from modules.pz4_whisper     import transcribe_audio
from modules.pz5_yolo        import detect_objects_batch
from modules.pz6_resnet      import classify_batch
from modules.pz7_llm         import analyze_content
from modules.pz8_postprocess import build_summary
from report.generator        import generate_report


def run_pipeline(video_source: str) -> str:
    """
    Полный pipeline анализа видео.
    video_source — URL (YouTube/Rutube/…) или путь к локальному файлу.
    Возвращает путь к HTML-отчёту.
    """
    print("\n" + "="*60)
    print("  🎬 VIDEO ANALYZER — запуск pipeline")
    print("="*60)

    # ── Шаг 1: получаем видеофайл ────────────────────────────
    print("\n[1/7] Получение видеофайла…")
    if video_source.startswith("http"):
        video_path = download_video(video_source, save_dir="downloads")
    else:
        if not os.path.exists(video_source):
            raise FileNotFoundError(f"Файл не найден: {video_source}")
        video_path = video_source

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"  Файл: {video_path}")

    # ── Шаг 2: нарезаем на кадры + извлекаем аудио ──────────
    print("\n[2/7] Нарезка видео на кадры + извлечение аудио…")
    frame_paths = extract_frames(video_path)
    audio_path  = extract_audio(video_path)

    # ── Шаг 3: предобработка кадров (OpenCV) ─────────────────
    print("\n[3/7] Предобработка кадров (OpenCV)…")
    frames_data = preprocess_batch(frame_paths)

    # ── Шаг 4: OCR + Whisper (параллельно по смыслу) ─────────
    print("\n[4/7] Распознавание текста (OCR + Whisper)…")
    ocr_blocks     = extract_text_from_batch(frames_data)
    whisper_result = transcribe_audio(audio_path)

    # ── Шаг 5: детекция объектов ──────────────────────────────
    print("\n[5/7] Детекция объектов (YOLO)…")
    yolo_detections = detect_objects_batch(frames_data)

    # ── Шаг 6: классификация сцен ────────────────────────────
    print("\n[6/7] Классификация сцен (ResNet)…")
    resnet_results = classify_batch(frames_data)

    # ── Шаг 7: LLM-анализ ────────────────────────────────────
    print("\n[7/7] Анализ контента через LLM (Groq)…")
    llm_analysis = analyze_content(
        ocr_texts     = [b["text"] for b in ocr_blocks],
        whisper_text  = whisper_result.get("text", ""),
        yolo_objects  = [d["label"] for d in yolo_detections],
        resnet_scenes = [r["label"] for r in resnet_results],
    )

    # ── Постобработка + отчёт ─────────────────────────────────
    print("\n[+] Постобработка и генерация отчёта…")
    summary   = build_summary(ocr_blocks, whisper_result,
                               yolo_detections, resnet_results, llm_analysis)
    html_path = generate_report(summary, video_name=video_name)

    print("\n" + "="*60)
    print(f"  ✅ Готово! Отчёт: {html_path}")
    print("="*60 + "\n")

    return html_path


# ── Точка входа ──────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("  VIDEO ANALYZER")
    print("="*60)
    print("Введите ссылку на YouTube/Rutube или путь к локальному файлу.")
    source = input("Источник видео: ").strip()

    if not source:
        print("Источник не указан. Выход.")
        sys.exit(1)

    report = run_pipeline(source)
    print(f"\nОткройте отчёт в браузере: {report}")
