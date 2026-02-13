from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import os


class RussianHandwritingRecognizer:
    """
    Класс для распознавания русского рукописного текста
    с использованием предобученной модели TrOCR
    """

    def __init__(self):
        print("🔄 Загрузка модели TrOCR для русского рукописного текста...")

        # Загружаем процессор и модель с Hugging Face
        # Эта модель уже обучена на русских рукописных текстах
        self.processor = TrOCRProcessor.from_pretrained(
            "kazars24/trocr-base-handwritten-ru"
        )
        self.model = VisionEncoderDecoderModel.from_pretrained(
            "kazars24/trocr-base-handwritten-ru"
        )

        # Переключаем на CPU (или GPU, если есть)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        print(f"✅ Модель загружена! Используется устройство: {self.device}")

    def recognize(self, image_path):
        """
        Распознает текст на изображении
        """
        try:
            # Открываем изображение
            image = Image.open(image_path).convert("RGB")

            # Подготавливаем для модели
            pixel_values = self.processor(
                images=image, return_tensors="pt"
            ).pixel_values
            pixel_values = pixel_values.to(self.device)

            # Генерируем текст
            generated_ids = self.model.generate(pixel_values)
            generated_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            return generated_text.strip()

        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")
            return ""


# Пример использования
if __name__ == "__main__":
    recognizer = RussianHandwritingRecognizer()
    text = recognizer.recognize("path/to/your/image.jpg")
    print(f"Распознанный текст: {text}")
