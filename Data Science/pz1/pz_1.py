import warnings
warnings.filterwarnings("ignore")

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import easyocr

# ========== НАСТРОЙКИ ==========
IMAGE_PATH = r"A:\Projects\MAI\pz1\dataset\392297.png"
OUTPUT_FOLDER = r"A:\Projects\MAI\pz1\output"
# ================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

img = cv2.imread(IMAGE_PATH)
if img is None:
    print("Ошибка: файл не найден:", IMAGE_PATH)
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

binary = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    11, 2
)

cv2.imwrite(os.path.join(OUTPUT_FOLDER, "binary.jpg"), binary)

reader = easyocr.Reader(['en'], gpu=False, verbose=False)
results = reader.readtext(binary)

meter_number = ""
for (bbox, text, prob) in results:
    digits = ''.join(filter(str.isdigit, text))
    if len(digits) == 6:
        meter_number = digits
        break

if meter_number:
    print("Показания счётчика:", meter_number)
else:
    print("Номер счётчика не найден.")