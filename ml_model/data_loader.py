import cv2
import pandas as pd
import numpy as np
import os

def load_data(data_path=None, img_size=(28, 28)):
    """
    Загружает данные из папок train и test
    """
    # Определяем путь к папке dataset
    if data_path is None:
        # Поднимаемся на один уровень вверх из ml_model в handwriting_project
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(current_dir)  # handwriting_project
        data_path = os.path.join(project_dir, 'dataset')
    
    print(f"🔍 Ищем данные в: {data_path}")
    
    # Проверяем существование папки
    if not os.path.exists(data_path):
        raise Exception(f"❌ Папка {data_path} не найдена!")
    
    # Проверяем наличие TSV файлов
    train_tsv = os.path.join(data_path, 'train.tsv')
    test_tsv = os.path.join(data_path, 'test.tsv')
    
    print(f"📄 Проверяем train.tsv: {train_tsv}")
    if not os.path.exists(train_tsv):
        # Возможно файлы называются по-другому?
        files_in_dataset = os.listdir(data_path)
        print(f"Файлы в папке dataset: {files_in_dataset}")
        raise Exception(f"❌ Файл train.tsv не найден!")
    
    # Загружаем метки
    print("✅ Загружаем train.tsv...")
    train_labels = pd.read_csv(train_tsv, sep='\t', header=None)
    
    print("✅ Загружаем test.tsv...")
    test_labels = pd.read_csv(test_tsv, sep='\t', header=None)
    
    print(f"📊 Загружено {len(train_labels)} обучающих меток")
    print(f"📊 Загружено {len(test_labels)} тестовых меток")
    
    # Функция для загрузки изображений
    def load_images(folder, labels):
        images = []
        label_list = []
        
        folder_path = os.path.join(data_path, folder)
        print(f"📁 Загружаем изображения из: {folder_path}")
        
        if not os.path.exists(folder_path):
            raise Exception(f"❌ Папка {folder_path} не найдена!")
        
        for idx, row in labels.iterrows():
            filename = row[0]
            label = row[1]
            
            img_path = os.path.join(folder_path, filename)
            
            if os.path.exists(img_path):
                # Читаем изображение
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    print(f"⚠️ Не удалось прочитать {img_path}")
                    continue
                
                # Обрабатываем изображение
                img = cv2.resize(img, img_size)
                img = img / 255.0
                img = img.reshape(img_size[0], img_size[1], 1)
                
                images.append(img)
                label_list.append(label)
            else:
                print(f"⚠️ Файл не найден: {img_path}")
        
        return np.array(images), np.array(label_list)
    
    # Загружаем данные
    print("\n🚀 Начинаем загрузку изображений...")
    X_train, y_train = load_images('train', train_labels)
    X_test, y_test = load_images('test', test_labels)
    
    print(f"✅ Загружено {len(X_train)} обучающих изображений")
    print(f"✅ Загружено {len(X_test)} тестовых изображений")
    
    # Преобразуем метки в числа
    all_labels = np.concatenate([y_train, y_test])
    unique_chars = sorted(set(all_labels))
    
    char_to_num = {char: idx for idx, char in enumerate(unique_chars)}
    num_to_char = {idx: char for idx, char in enumerate(unique_chars)}
    
    # Сохраняем классы
    class_names_path = os.path.join(os.path.dirname(current_dir), 'ml_model', 'class_names.txt')
    with open(class_names_path, 'w', encoding='utf-8') as f:
        for char in unique_chars:
            f.write(char + '\n')
    
    print(f"\n📝 Найдено {len(unique_chars)} уникальных символов")
    print(f"Примеры: {list(unique_chars)[:10]}")
    
    y_train_num = np.array([char_to_num[char] for char in y_train])
    y_test_num = np.array([char_to_num[char] for char in y_test])
    
    return (X_train, y_train_num), (X_test, y_test_num), (char_to_num, num_to_char)

if __name__ == "__main__":
    # Тестируем загрузку
    (X_train, y_train), (X_test, y_test), (char_to_num, num_to_char) = load_data()
    
    print(f"\n✅ УСПЕХ! Данные загружены:")
    print(f"Размер X_train: {X_train.shape}")
    print(f"Размер y_train: {y_train.shape}")
    print(f"Количество классов: {len(char_to_num)}")