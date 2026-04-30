# ============================================================
#  modules/pz2_extractor.py — ПЗ2: нарезка видео на кадры
#  + извлечение аудио (новое, нужно для ПЗ4/Whisper)
# ============================================================

import os
import cv2
import yt_dlp

from config import FRAMES_DIR, AUDIO_DIR, FRAME_RATE, VIDEO_QUALITY


# ── Вспомогательные ─────────────────────────────────────────

def _quality_to_format(quality: str) -> str:
    presets = {
        "best":  "bestvideo[ext=mp4]+bestaudio/best",
        "worst": "worstvideo+worstaudio/worst",
        "1080":  "bestvideo[height<=1080][ext=mp4]+bestaudio/best[height<=1080]",
        "720":   "bestvideo[height<=720][ext=mp4]+bestaudio/best[height<=720]",
        "480":   "bestvideo[height<=480][ext=mp4]+bestaudio/best[height<=480]",
        "360":   "bestvideo[height<=360][ext=mp4]+bestaudio/best[height<=360]",
    }
    return presets.get(quality.lower(), presets["best"])


def _get_ffmpeg_path() -> str:
    """Берёт ffmpeg из imageio-ffmpeg (ставится через pip, без ручной установки)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


# ── Скачивание видео ─────────────────────────────────────────

def download_video(url: str, save_dir: str = "downloads",
                   quality: str = VIDEO_QUALITY) -> str:
    """
    Скачивает видео по ссылке (YouTube, Rutube, …).
    Возвращает путь к скачанному файлу.
    """
    os.makedirs(save_dir, exist_ok=True)
    opts = {
        "quiet":               False,
        "format":              _quality_to_format(quality),
        "outtmpl":             os.path.join(save_dir, "%(title)s.%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location":     _get_ffmpeg_path(),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        meta     = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(meta)
        if not os.path.exists(filename):
            filename = os.path.splitext(filename)[0] + ".mp4"

    print(f"[pz2] Видео скачано: {filename}")
    return filename


# ── Нарезка на кадры ─────────────────────────────────────────

def extract_frames(video_path: str,
                   output_dir: str = FRAMES_DIR,
                   target_fps: float = FRAME_RATE) -> list[str]:
    """
    Нарезает видео на кадры с заданной частотой.
    Возвращает список путей к сохранённым кадрам.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"[pz2] Не удалось открыть видео: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step       = max(1, round(native_fps / target_fps))
    total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[pz2] FPS источника  : {native_fps:.2f}")
    print(f"[pz2] Всего кадров   : {total}")
    print(f"[pz2] Сохраняем каждый {step}-й  →  ~{native_fps/step:.2f} fps")

    saved_paths = []
    idx = saved = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            path = os.path.join(output_dir, f"frame_{saved:06d}.jpg")
            cv2.imwrite(path, frame)
            saved_paths.append(path)
            saved += 1
        idx += 1

    cap.release()
    print(f"[pz2] ✓ Сохранено кадров: {saved}  →  {output_dir}")
    return saved_paths


# ── Извлечение аудио ─────────────────────────────────────────

def extract_audio(video_path: str,
                  output_dir: str = AUDIO_DIR) -> str:
    """
    Извлекает аудиодорожку из видео в WAV (16kHz моно).
    Использует moviepy + imageio-ffmpeg (pip install moviepy imageio-ffmpeg).
    """
    from moviepy import VideoFileClip

    os.makedirs(output_dir, exist_ok=True)

    stem     = os.path.splitext(os.path.basename(video_path))[0]
    out_path = os.path.join(output_dir, f"{stem}.wav")

    print(f"[pz2] Извлечение аудио из {video_path} …")
    with VideoFileClip(video_path) as clip:
        if clip.audio is None:
            raise RuntimeError("[pz2] В видео нет аудиодорожки.")
        clip.audio.write_audiofile(out_path, fps=16000, nbytes=2,
                                   ffmpeg_params=["-ac", "1"], logger=None)

    print(f"[pz2] ✓ Аудио извлечено: {out_path}")
    return out_path


# ── Точка входа (для ручного запуска) ────────────────────────

if __name__ == "__main__":
    url = input("Введите ссылку на видео (или путь к файлу): ").strip()

    if url.startswith("http"):
        video_file = download_video(url)
    else:
        video_file = url

    frames = extract_frames(video_file)
    audio  = extract_audio(video_file)

    print(f"\nГотово! Кадров: {len(frames)}, аудио: {audio}")