import cv2
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
import os

class LineLevelHandwritingRecognizer:
    """
    Распознавание рукописного текста на уровне строк
    """
    
    def __init__(self):
        print("🔄 Загрузка модели TrOCR для русского рукописного текста...")
        
        # Загружаем модель (ту же самую)
        self.processor = TrOCRProcessor.from_pretrained(
            "kazars24/trocr-base-handwritten-ru"
        )
        self.model = VisionEncoderDecoderModel.from_pretrained(
            "kazars24/trocr-base-handwritten-ru"
        )
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"✅ Модель загружена на {self.device}")
    
    def detect_text_lines(self, image_path):
        """
        Находит строки текста на изображении
        """
        # Читаем изображение
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Применяем пороговую обработку
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Увеличиваем изображение для лучшего обнаружения
        scale_factor = 2
        enlarged = cv2.resize(thresh, None, fx=scale_factor, fy=scale_factor, 
                              interpolation=cv2.INTER_CUBIC)
        
        # Находим контуры
        contours, _ = cv2.findContours(enlarged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Фильтруем контуры и собираем строки
        lines = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Фильтруем слишком маленькие контуры
            if h < 20 or w < 50:  # Настраивайте под свой размер текста
                continue
            
            # Сохраняем координаты строки
            lines.append({
                'y': y // scale_factor,  # Возвращаем к оригинальному масштабу
                'x': x // scale_factor,
                'w': w // scale_factor,
                'h': h // scale_factor
            })
        
        # Сортируем строки сверху вниз
        lines.sort(key=lambda line: line['y'])
        
        # Объединяем строки, которые слишком близко (части одной строки)
        merged_lines = []
        for line in lines:
            if not merged_lines:
                merged_lines.append(line)
            else:
                last_line = merged_lines[-1]
                # Если строки перекрываются по вертикали или очень близко
                if abs(line['y'] - last_line['y']) < 30:
                    # Объединяем
                    last_line['h'] = max(last_line['h'], line['y'] + line['h'] - last_line['y'])
                    last_line['w'] = max(last_line['w'], line['x'] + line['w'])
                else:
                    merged_lines.append(line)
        
        return merged_lines
    
    def recognize_lines(self, image_path):
        """
        Распознает текст построчно
        """
        # Находим строки
        lines = self.detect_text_lines(image_path)
        print(f"🔍 Найдено строк: {len(lines)}")
        
        if not lines:
            # Если строки не найдены, пробуем распознать всё изображение
            return self.recognize_full_image(image_path)
        
        # Загружаем оригинальное изображение
        img = Image.open(image_path).convert("RGB")
        
        # Распознаем каждую строку
        recognized_lines = []
        for i, line_coords in enumerate(lines):
            print(f"  Строка {i+1}: y={line_coords['y']}, h={line_coords['h']}")
            
            # Вырезаем строку с небольшим отступом
            y1 = max(0, line_coords['y'] - 10)
            y2 = min(img.height, line_coords['y'] + line_coords['h'] + 10)
            x1 = max(0, line_coords['x'] - 10)
            x2 = min(img.width, line_coords['x'] + line_coords['w'] + 10)
            
            line_img = img.crop((x1, y1, x2, y2))
            
            # Распознаем строку
            text = self.recognize_single_line(line_img)
            recognized_lines.append(text)
        
        # Склеиваем строки
        return '\n'.join(recognized_lines)
    
    def recognize_single_line(self, line_image):
        """
        Распознает одну строку текста
        """
        # Подготавливаем для модели
        pixel_values = self.processor(images=line_image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)
        
        # Генерируем текст
        generated_ids = self.model.generate(pixel_values)
        generated_text = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )[0]
        
        return generated_text.strip()
    
    def recognize_full_image(self, image_path):
        """
        Запасной вариант - распознавание всего изображения
        """
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)
        
        generated_ids = self.model.generate(pixel_values)
        generated_text = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )[0]
        
        return generated_text

# Для обратной совместимости
class RussianHandwritingRecognizer(LineLevelHandwritingRecognizer):
    """Сохраняем старое имя класса для совместимости"""
    pass

# Тестирование
if __name__ == "__main__":
    recognizer = LineLevelHandwritingRecognizer()
    
    # Тест на вашем изображении
    test_image = "path_to_your_image.jpg"  # Укажите путь к тестовому изображению
    if os.path.exists(test_image):
        result = recognizer.recognize_lines(test_image)
        print("\n📝 Распознанный текст:")
        print(result)