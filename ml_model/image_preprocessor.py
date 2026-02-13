import cv2
import numpy as np

def preprocess_for_ocr(image_path):
    """
    Улучшает изображение для OCR
    """
    # Читаем изображение
    img = cv2.imread(image_path)
    
    # Конвертируем в оттенки серого
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Удаляем шум
    denoised = cv2.fastNlMeansDenoising(gray, h=30)
    
    # Увеличиваем контраст
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(denoised)
    
    # Бинаризация
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Сохраняем обработанное изображение
    output_path = image_path.replace('.', '_processed.')
    cv2.imwrite(output_path, binary)
    
    return output_path

import re

def postprocess_text(text):
    """
    Исправляет типичные ошибки распознавания
    """
    # Заменяем типичные ошибки
    replacements = {
        '0': 'о',
        '1': 'л',
        '4': 'ч',
        '6': 'б',
        '8': 'в',
        '9': 'д',
        'с': 'с',  # и т.д.
    }
    
    # Убираем лишние пробелы
    text = re.sub(r'\s+', ' ', text)
    
    # Исправляем регистр (первая буква заглавная)
    sentences = text.split('. ')
    corrected = []
    for sentence in sentences:
        if sentence:
            sentence = sentence[0].upper() + sentence[1:].lower()
            corrected.append(sentence)
    
    return '. '.join(corrected)