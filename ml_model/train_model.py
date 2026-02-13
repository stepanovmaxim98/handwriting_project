import tensorflow as tf
from tensorflow import keras
from data_loader import load_data
import os
import numpy as np

def create_model(num_classes, input_shape=(28, 28, 1)):
    """
    Создает модель нейронной сети для распознавания символов
    """
    model = keras.Sequential([
        # Входной слой
        keras.layers.Input(shape=input_shape),
        
        # Сверточные слои для извлечения признаков
        keras.layers.Conv2D(32, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        
        # Преобразование в одномерный вектор
        keras.layers.Flatten(),
        
        # Полносвязные слои
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),  # Для предотвращения переобучения
        
        keras.layers.Dense(64, activation='relu'),
        
        # Выходной слой - вероятность каждой буквы
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """
    Обучает модель на загруженных данных
    """
    print("Загрузка данных...")
    (X_train, y_train), (X_test, y_test), (char_to_num, num_to_char) = load_data()
    
    print(f"Количество классов: {len(char_to_num)}")
    print(f"Форма данных: {X_train.shape}")
    
    # Создаем модель
    model = create_model(num_classes=len(char_to_num))
    
    print("Архитектура модели:")
    model.summary()
    
    # Обучаем модель
    print("\nНачало обучения...")
    history = model.fit(
        X_train, y_train,
        epochs=10,  # Количество проходов по данным
        batch_size=32,  # Размер пакета
        validation_split=0.2,  # Часть данных для проверки
        verbose=1
    )
    
    # Проверяем на тестовых данных
    print("\nОценка на тестовых данных...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"Точность на тестах: {test_acc:.4f}")
    
    # Сохраняем модель
    model.save('ml_model/handwriting_model.h5')
    print("Модель сохранена как 'ml_model/handwriting_model.h5'")
    
    # Тестируем на нескольких примерах
    print("\nТестирование на нескольких примерах:")
    for i in range(5):
        prediction = model.predict(X_test[i:i+1])
        predicted_idx = np.argmax(prediction[0])
        true_idx = y_test[i]
        
        print(f"Пример {i+1}:")
        print(f"  Предсказано: '{num_to_char[predicted_idx]}' (вероятность: {prediction[0][predicted_idx]:.2%})")
        print(f"  Фактическое: '{num_to_char[true_idx]}'")
        print(f"  Правильно: {predicted_idx == true_idx}")
    
    return model, history, char_to_num, num_to_char

if __name__ == "__main__":
    # Устанавливаем seed для воспроизводимости
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Запускаем обучение
    model, history, char_to_num, num_to_char = train_model()