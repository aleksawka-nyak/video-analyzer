# ============================================================
#  modules/pz4_whisper.py — ПЗ4: расшифровка аудио (Whisper)
#  Загружаем WAV через scipy — ffmpeg не нужен совсем
# ============================================================

import os
import numpy as np
from config import WHISPER_MODEL

_model = None

def _get_model():
    global _model
    if _model is None:
        import whisper
        print(f"[pz4] Загрузка модели Whisper '{WHISPER_MODEL}'…")
        _model = whisper.load_model(WHISPER_MODEL)
    return _model


def _load_wav(audio_path: str) -> np.ndarray:
    """
    Загружает WAV-файл в numpy float32 массив (16kHz моно).
    Использует scipy — никакого ffmpeg не нужно.
    """
    from scipy.io import wavfile
    rate, data = wavfile.read(audio_path)

    # Стерео → моно
    if data.ndim > 1:
        data = data.mean(axis=1)

    # int → float32
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)

    # Ресемплинг если нужен 16kHz
    if rate != 16000:
        from scipy.signal import resample
        num_samples = int(len(data) * 16000 / rate)
        data = resample(data, num_samples).astype(np.float32)

    return data


def transcribe_audio(audio_path: str) -> dict:
    """
    Расшифровывает WAV-файл.
    Возвращает словарь:
      { "text": str, "language": str, "segments": list[dict] }
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"[pz4] Аудиофайл не найден: {audio_path}")

    model = _get_model()

    print(f"[pz4] Загрузка аудио: {audio_path} …")
    audio_array = _load_wav(audio_path)

    print(f"[pz4] Транскрибирование …")
    result = model.transcribe(audio_array, verbose=False)

    output = {
        "text":     result.get("text", "").strip(),
        "language": result.get("language", "unknown"),
        "segments": [
            {
                "start": round(s["start"], 2),
                "end":   round(s["end"],   2),
                "text":  s["text"].strip(),
            }
            for s in result.get("segments", [])
        ],
    }

    print(f"[pz4] ✓ Язык: {output['language']}")
    print(f"[pz4] ✓ Сегментов: {len(output['segments'])}")
    print(f"[pz4] ✓ Текст (первые 200 символов): {output['text'][:200]}")
    return output


if __name__ == "__main__":
    from config import AUDIO_DIR
    import glob

    files = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
    if not files:
        print(f"WAV-файлы не найдены в {AUDIO_DIR}")
    else:
        result = transcribe_audio(files[0])
        print("\nПолный текст:")
        print(result["text"])