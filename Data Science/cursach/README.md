# 🎬 Video Analyzer — Курсовая по анализу данных

Система автоматического анализа видеоконтента. Загружаешь видео → получаешь структурированный отчёт с распознанными объектами, текстом, речью и оценкой от LLM.

## 📁 Структура проекта

```
video_analyzer/
├── main.py                   # главный pipeline (точка входа)
├── config.py                 # все настройки
├── requirements.txt
├── modules/
│   ├── pz1_preprocess.py     # ПЗ1: обработка кадров (OpenCV)
│   ├── pz2_extractor.py      # ПЗ2: нарезка видео + аудио
│   ├── pz3_ocr.py            # ПЗ3: распознавание текста (EasyOCR)
│   ├── pz4_whisper.py        # ПЗ4: расшифровка речи (Whisper)
│   ├── pz5_yolo.py           # ПЗ5: детекция объектов (YOLOv8)
│   ├── pz6_resnet.py         # ПЗ6: классификация сцен (ResNet50)
│   ├── pz7_llm.py            # ПЗ7: анализ контента (Groq / Llama)
│   └── pz8_postprocess.py    # ПЗ8: дедупликация + склейка детекций
└── report/
    └── generator.py          # генерация HTML + JSON отчёта
```

## 🔄 Pipeline

```
[Видео / URL]
     │
     ▼
pz2: нарезка кадров + извлечение аудио
     │                    │
     ▼                    ▼
pz1: предобработка     pz4: Whisper → текст речи
     │
     ├── pz3: EasyOCR → тексты с экрана
     ├── pz5: YOLO    → объекты на кадрах
     └── pz6: ResNet  → классификация сцен
               │
               ▼
          pz7: LLM (Groq) → оценка контента
               │
               ▼
          pz8: постобработка
               │
               ▼
          [HTML + JSON отчёт]
```

## 🚀 Установка и запуск

### 1. Зависимости

```bash
pip install -r requirements.txt
```

> Также нужен **ffmpeg** для извлечения аудио:
> - Windows: скачать с https://ffmpeg.org/download.html, добавить в PATH
> - Linux: `sudo apt install ffmpeg`

### 2. API ключ Groq

Установите переменную окружения перед запуском:

```bash
# Windows (cmd)
set GROQ_API_KEY=ваш_ключ_здесь

# Windows (PowerShell)
$env:GROQ_API_KEY="ваш_ключ_здесь"

# Linux / Mac
export GROQ_API_KEY=ваш_ключ_здесь
```

Или впишите ключ прямо в `config.py` в строку `GROQ_API_KEY`.

### 3. Запуск

```bash
python main.py
```

Вводите ссылку на YouTube/Rutube или путь к локальному файлу.

## ⚙️ Настройки (config.py)

| Параметр | По умолчанию | Описание |
|---|---|---|
| `FRAME_RATE` | 1 | Кадров в секунду извлекать |
| `VIDEO_QUALITY` | 720 | Качество скачиваемого видео |
| `WHISPER_MODEL` | base | Размер модели Whisper |
| `YOLO_MODEL` | yolov8n.pt | Модель YOLO (n=nano, s=small…) |
| `GROQ_MODEL` | llama-3.3-70b-versatile | LLM модель |
| `TEXT_DEDUP_THRESHOLD` | 0.85 | Порог дедупликации текста |
| `DETECTION_MERGE_GAP` | 5 | Склейка детекций (кадров) |

## 📊 Выходные данные

- `output/frames/` — извлечённые кадры
- `output/audio/` — аудиодорожка WAV
- `output/reports/report_TIMESTAMP.html` — HTML-отчёт
- `output/reports/report_TIMESTAMP.json` — JSON-дамп всех данных
