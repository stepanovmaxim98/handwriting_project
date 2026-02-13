import os
import sys
import re
import cv2
import numpy as np
from pathlib import Path
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.conf import settings
from .forms import RegistrationForm, ImageUploadForm, TextEditForm
from .models import RecognizedText

print("\n" + "=" * 60)
print("🚀 ЗАПУСК ПРИЛОЖЕНИЯ")
print("=" * 60)

# Находим корень проекта
BASE_DIR = Path(settings.BASE_DIR).resolve().parent  # handwriting_project
ML_MODEL_DIR = BASE_DIR / 'ml_model'

print(f"📁 BASE_DIR (проект): {BASE_DIR}")
print(f"📁 ML_MODEL_DIR: {ML_MODEL_DIR}")

# Проверяем существование папки с моделью
if not ML_MODEL_DIR.exists():
    print(f"❌ Папка ml_model не найдена по пути: {ML_MODEL_DIR}")
    print(f"📂 Содержимое {BASE_DIR}:")
    for item in BASE_DIR.iterdir():
        print(f"  - {item.name}")
    MODEL_LOADED = False
    recognizer = None
else:
    print(f"✅ Папка ml_model найдена")
    
    # Добавляем путь в sys.path
    if str(ML_MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(ML_MODEL_DIR))
        print(f"✅ Путь добавлен в sys.path")
    
    # Пробуем импортировать улучшенную модель (построчное распознавание)
    try:
        # Сначала пробуем импортировать улучшенный распознаватель строк
        from advanced_recognizer import LineLevelHandwritingRecognizer
        print(f"✅ Класс LineLevelHandwritingRecognizer импортирован")
        
        # Пробуем создать экземпляр
        print(f"🔄 Загружаем улучшенную модель TrOCR с построчным распознаванием...")
        recognizer = LineLevelHandwritingRecognizer()
        MODEL_LOADED = True
        print(f"✅ Улучшенная модель успешно загружена!")
        
    except ImportError as e:
        print(f"⚠️ Не удалось загрузить улучшенную модель: {e}")
        print(f"🔄 Пробуем загрузить простую модель...")
        
        try:
            from advanced_model import RussianHandwritingRecognizer
            print(f"✅ Класс RussianHandwritingRecognizer импортирован")
            
            print(f"🔄 Загружаем простую модель TrOCR...")
            recognizer = RussianHandwritingRecognizer()
            MODEL_LOADED = True
            print(f"✅ Простая модель успешно загружена!")
            
        except ImportError as e2:
            print(f"❌ Ошибка импорта: {e2}")
            print(f"📂 Файлы в ml_model: {[f.name for f in ML_MODEL_DIR.iterdir()]}")
            MODEL_LOADED = False
            recognizer = None
        except Exception as e2:
            print(f"❌ Ошибка при создании модели: {e2}")
            import traceback
            traceback.print_exc()
            MODEL_LOADED = False
            recognizer = None
            
    except Exception as e:
        print(f"❌ Ошибка при создании улучшенной модели: {e}")
        import traceback
        traceback.print_exc()
        MODEL_LOADED = False
        recognizer = None

print("=" * 60 + "\n")

# Функции для предобработки изображения
def preprocess_image_for_ocr(image_path):
    """
    Улучшает изображение для OCR
    """
    try:
        # Читаем изображение
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Не удалось прочитать изображение: {image_path}")
            return image_path
        
        # Конвертируем в оттенки серого
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Увеличиваем изображение для лучшего распознавания мелкого текста
        height, width = gray.shape
        if height < 1000:  # Если изображение маленькое
            scale_factor = 2
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # Удаляем шум
        denoised = cv2.fastNlMeansDenoising(gray, h=30)
        
        # Увеличиваем контраст с помощью CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Адаптивная бинаризация
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Морфологические операции для улучшения связности букв
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Сохраняем обработанное изображение
        output_path = image_path.replace('.', '_processed.')
        cv2.imwrite(output_path, binary)
        
        print(f"✅ Изображение предобработано: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"❌ Ошибка при предобработке: {e}")
        return image_path

def postprocess_text(text):
    """
    Исправляет типичные ошибки распознавания
    """
    if not text:
        return text
    
    # Заменяем типичные ошибки (цифры вместо букв)
    replacements = {
        '0': 'о',
        '1': 'л',
        '2': 'з', 
        '3': 'з',
        '4': 'ч',
        '5': 'б',
        '6': 'б',
        '7': 'т',
        '8': 'в',
        '9': 'д',
        'a': 'а',
        'c': 'с',
        'e': 'е',
        'o': 'о',
        'p': 'р',
        'x': 'х',
        'y': 'у',
    }
    
    # Применяем замены
    for digit, letter in replacements.items():
        text = text.replace(digit, letter)
    
    # Убираем лишние пробелы
    text = re.sub(r'\s+', ' ', text)
    
    # Разбиваем на предложения и исправляем регистр
    sentences = re.split(r'[.!?]', text)
    corrected_sentences = []
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            # Первая буква заглавная
            if len(sentence) > 1:
                sentence = sentence[0].upper() + sentence[1:].lower()
            elif len(sentence) == 1:
                sentence = sentence.upper()
            corrected_sentences.append(sentence)
    
    # Собираем обратно с точками
    result = '. '.join(corrected_sentences)
    if result and not result.endswith('.'):
        result += '.'
    
    return result

# Функция распознавания (улучшенная версия)
def recognize_text(image_path):
    """
    Распознает текст на изображении с предобработкой и постобработкой
    """
    if not MODEL_LOADED:
        return "⚠️ Модель не загружена. Проверьте консоль для деталей ошибки."
    
    try:
        print(f"🔄 Начинаем распознавание изображения: {image_path}")
        
        # Шаг 1: Предобработка изображения
        processed_path = preprocess_image_for_ocr(image_path)
        
        # Шаг 2: Распознавание
        print(f"🔄 Распознаем текст...")
        
        # Проверяем, есть ли у recognizer метод recognize_lines (улучшенная модель)
        if hasattr(recognizer, 'recognize_lines'):
            result = recognizer.recognize_lines(processed_path)
        else:
            # Если только простая модель
            result = recognizer.recognize(processed_path)
        
        print(f"✅ Сырой результат: {result}")
        
        # Шаг 3: Постобработка текста
        if result and len(result) > 3:  # Если результат не пустой
            result = postprocess_text(result)
            print(f"✅ После постобработки: {result}")
        else:
            print(f"⚠️ Результат слишком короткий или пустой")
        
        # Шаг 4: Удаляем временный файл
        if processed_path != image_path and os.path.exists(processed_path):
            os.remove(processed_path)
            print(f"✅ Временный файл удален")
        
        return result
        
    except Exception as e:
        print(f"❌ Ошибка распознавания: {e}")
        import traceback
        traceback.print_exc()
        
        # Пробуем простой метод как запасной вариант
        try:
            if hasattr(recognizer, 'recognize'):
                result = recognizer.recognize(image_path)
                return result
        except:
            pass
            
        return f"⚠️ Ошибка распознавания. Пожалуйста, попробуйте другое изображение."

# Функция для тестирования распознавания (можно вызвать из консоли)
def test_recognition(image_path):
    """
    Тестирует распознавание на конкретном изображении
    """
    print(f"\n🔍 ТЕСТИРОВАНИЕ РАСПОЗНАВАНИЯ")
    print(f"Файл: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Файл не найден: {image_path}")
        return
    
    result = recognize_text(image_path)
    print(f"\n📝 РЕЗУЛЬТАТ:")
    print(result)
    print("\n" + "=" * 60)
    return result

# Представления (views)
def home(request):
    """Главная страница"""
    return render(request, "handwriting_app/home.html")

def register_view(request):
    """Регистрация пользователя"""
    if request.method == "POST":
        form = RegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect("dashboard")
    else:
        form = RegistrationForm()

    return render(request, "handwriting_app/register.html", {"form": form})

@login_required
def dashboard_view(request):
    """Панель управления - загрузка изображений и список заметок"""
    # Получаем все тексты пользователя
    texts = RecognizedText.objects.filter(user=request.user).order_by("-created_at")

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            # Сохраняем загруженное изображение
            text_obj = form.save(commit=False)
            text_obj.user = request.user

            # Сохраняем файл
            text_obj.save()

            # Распознаем текст
            image_path = text_obj.original_image.path
            recognized = recognize_text(image_path)

            # Обновляем объект
            text_obj.recognized_text = recognized
            text_obj.corrected_text = recognized  # Изначально corrected_text равен recognized_text
            text_obj.save()

            return redirect("edit_text", text_id=text_obj.id)
    else:
        form = ImageUploadForm()

    return render(
        request, "handwriting_app/dashboard.html", 
        {
            "form": form, 
            "texts": texts,
            "model_loaded": MODEL_LOADED
        }
    )

@login_required
def edit_text_view(request, text_id):
    """Редактирование распознанного текста"""
    text_obj = get_object_or_404(RecognizedText, id=text_id, user=request.user)

    if request.method == "POST":
        form = TextEditForm(request.POST, instance=text_obj)
        if form.is_valid():
            form.save()
            return redirect("dashboard")
    else:
        form = TextEditForm(instance=text_obj)

    return render(
        request, "handwriting_app/edit_text.html", 
        {
            "form": form, 
            "text_obj": text_obj,
            "model_loaded": MODEL_LOADED
        }
    )

@login_required
def delete_text_view(request, text_id):
    """Удаление заметки"""
    text_obj = get_object_or_404(RecognizedText, id=text_id, user=request.user)

    if request.method == "POST":
        # Удаляем файл изображения
        if text_obj.original_image:
            if os.path.isfile(text_obj.original_image.path):
                os.remove(text_obj.original_image.path)

        text_obj.delete()
        return redirect("dashboard")

    return render(
        request, "handwriting_app/delete_confirm.html", {"text_obj": text_obj}
    )

@login_required
def logout_view(request):
    """Выход из системы"""
    logout(request)
    return redirect("home")

# Обработчик ошибок 404
def handler404(request, exception):
    return render(request, 'handwriting_app/404.html', status=404)

# Обработчик ошибок 500
def handler500(request):
    return render(request, 'handwriting_app/500.html', status=500)