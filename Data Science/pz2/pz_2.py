import os
import sys
import cv2
import yt_dlp


# ──────────────────────────────────────────────
# Настройки по умолчанию
# ──────────────────────────────────────────────
DEFAULT_OUTPUT_DIR = "extracted_frames"
DEFAULT_FRAME_RATE = 1        # кадров в секунду
DEFAULT_QUALITY    = "best"   # варианты: best / worst / bestvideo / 720 / 1080 и т.д.


# ──────────────────────────────────────────────
# Вспомогательные функции
# ──────────────────────────────────────────────
def build_quality_format(quality: str) -> str:
    """Преобразует читаемое название качества в формат yt-dlp."""
    presets = {
        "best":  "bestvideo[ext=mp4]+bestaudio/best",
        "worst": "worstvideo+worstaudio/worst",
        "1080":  "bestvideo[height<=1080][ext=mp4]+bestaudio/best[height<=1080]",
        "720":   "bestvideo[height<=720][ext=mp4]+bestaudio/best[height<=720]",
        "480":   "bestvideo[height<=480][ext=mp4]+bestaudio/best[height<=480]",
        "360":   "bestvideo[height<=360][ext=mp4]+bestaudio/best[height<=360]",
    }
    return presets.get(quality.lower(), presets["best"])


def fetch_stream_url(page_url: str, quality: str = DEFAULT_QUALITY) -> str:
    """Возвращает прямой URL потока без скачивания файла."""
    opts = {
        "quiet":  True,
        "format": build_quality_format(quality),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        meta = ydl.extract_info(page_url, download=False)
        # Для форматов с объединённым потоком (avc+aac) url один
        direct = meta.get("url") or meta["requested_formats"][0]["url"]
    return direct


def download_video(page_url: str, save_dir: str, quality: str = DEFAULT_QUALITY) -> str:
    """Скачивает видео и возвращает путь к файлу."""
    os.makedirs(save_dir, exist_ok=True)
    opts = {
        "quiet":           False,
        "format":          build_quality_format(quality),
        "outtmpl":         os.path.join(save_dir, "%(title)s.%(ext)s"),
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        meta = ydl.extract_info(page_url, download=True)
        filename = ydl.prepare_filename(meta)
        # после merge расширение может смениться на .mp4
        if not os.path.exists(filename):
            filename = os.path.splitext(filename)[0] + ".mp4"
    return filename


# ──────────────────────────────────────────────
# Основная логика нарезки
# ──────────────────────────────────────────────

def slice_video(video_source: str,
                output_dir: str = DEFAULT_OUTPUT_DIR,
                target_fps: float = DEFAULT_FRAME_RATE) -> int:
    """
    Нарезает видео на кадры с заданной частотой.

    :param video_source: путь к файлу или прямой URL потока
    :param output_dir:   папка для сохранения кадров
    :param target_fps:   сколько кадров извлекать за каждую секунду видео
    :return:             количество сохранённых кадров
    """
    os.makedirs(output_dir, exist_ok=True)

    capture = cv2.VideoCapture(video_source)
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть источник: {video_source}")

    native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native_fps / target_fps))

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    label = f"{total_frames} кадров" if total_frames > 0 else "неизвестно"
    print(f"  FPS источника : {native_fps:.2f}")
    print(f"  Всего кадров  : {label}")
    print(f"  Сохраняется каждый {step}-й кадр  →  ~{native_fps/step:.2f} fps на выходе")

    idx = saved = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if idx % step == 0:
            out_path = os.path.join(output_dir, f"frame_{saved:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        idx += 1

    capture.release()
    print(f"  ✓ Сохранено кадров: {saved}  →  {output_dir}\n")
    return saved


def slice_folder(folder: str,
                 output_root: str = DEFAULT_OUTPUT_DIR,
                 target_fps: float = DEFAULT_FRAME_RATE) -> None:
    """Обрабатывает все видеофайлы в указанной папке."""
    extensions = {".mp4", ".avi", ".mkv", ".webm", ".mov", ".flv"}
    files = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in extensions]

    if not files:
        print("Видеофайлы не найдены в указанной папке.")
        return

    for filename in files:
        video_path = os.path.join(folder, filename)
        stem       = os.path.splitext(filename)[0]
        out_dir    = os.path.join(output_root, stem)
        print(f"Обработка: {filename}")
        slice_video(video_path, out_dir, target_fps)


# ──────────────────────────────────────────────
# Точка входа
# ──────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  Нарезка видео на кадры")
    print("=" * 50)
    print("Режимы работы:")
    print("  1 — Скачать видео по ссылке (Rutube / YouTube / …)")
    print("  2 — Обработать папку с видеофайлами")
    print("  3 — Нарезать один локальный файл")

    mode = input("\nВыберите режим [1/2/3]: ").strip()

    target_fps = float(input("Частота кадров для извлечения (кадр/сек, например 1): ").strip())
    output_dir = input(f"Папка для кадров [{DEFAULT_OUTPUT_DIR}]: ").strip() or DEFAULT_OUTPUT_DIR

    if mode == "1":
        url = input("Введите ссылку на видео: ").strip()

        print("\nДоступные уровни качества: best / 1080 / 720 / 480 / 360 / worst")
        quality = input(f"Качество [{DEFAULT_QUALITY}]: ").strip() or DEFAULT_QUALITY

        action = input("Скачать файл (d) или читать поток напрямую (s)? [d/s]: ").strip().lower()

        if action == "s":
            print("\nПолучение URL потока…")
            stream = fetch_stream_url(url, quality)
            print("Поток получен. Начинаем нарезку…\n")
            slice_video(stream, output_dir, target_fps)
        else:
            dl_dir = input(f"Папка для скачивания [downloads]: ").strip() or "downloads"
            print("\nСкачивание видео…")
            video_file = download_video(url, dl_dir, quality)
            print(f"Файл сохранён: {video_file}\nНачинаем нарезку…\n")
            slice_video(video_file, output_dir, target_fps)

    elif mode == "2":
        folder = input("Путь к папке с видео: ").strip()
        if not os.path.isdir(folder):
            print("Ошибка: папка не найдена.")
            sys.exit(1)
        slice_folder(folder, output_dir, target_fps)

    elif mode == "3":
        video_path = input("Путь к видеофайлу: ").strip()
        if not os.path.isfile(video_path):
            print("Ошибка: файл не найден.")
            sys.exit(1)
        slice_video(video_path, output_dir, target_fps)

    else:
        print("Неверный режим. Завершение.")
        sys.exit(1)

    print("Готово!")


if __name__ == "__main__":
    main()