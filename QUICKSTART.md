# Руководство по запуску проекта

## ✅ Проверка установки завершена!

Все компоненты проекта протестированы и работают корректно:
- ✅ Загрузка данных
- ✅ Preprocessing и нормализация
- ✅ Isolation Forest (классическая модель)
- ✅ LSTM Autoencoder (deep learning)

## 🚀 Как запустить полный пайплайн

### 1. Обучение классических моделей

```bash
# Isolation Forest
python main.py --model isolation_forest --dataset FD001

# One-Class SVM
python main.py --model ocsvm --dataset FD001

# Local Outlier Factor
python main.py --model lof --dataset FD001
```

**Время выполнения**: ~2-5 минут на модель

### 2. Обучение deep learning моделей

```bash
# LSTM Autoencoder (50 эпох)
python main.py --model lstm_ae --dataset FD001 --epochs 50

# LSTM VAE (100 эпох)
python main.py --model lstm_vae --dataset FD001 --epochs 100
```

**Время выполнения**: 
- LSTM-AE: ~10-15 минут (50 эпох на CPU)
- LSTM-VAE: ~20-30 минут (100 эпох на CPU)

### 3. Эксперименты на других датасетах

```bash
# FD002 (более сложный - 6 режимов работы)
python main.py --model lstm_ae --dataset FD002 --epochs 50

# FD003 (2 типа отказов)
python main.py --model lstm_ae --dataset FD003 --epochs 50

# FD004 (самый сложный - 6 режимов + 2 типа отказов)
python main.py --model lstm_ae --dataset FD004 --epochs 50
```

### 4. Jupyter Notebooks для анализа

```bash
# Запустить Jupyter
jupyter notebook

# Открыть ноутбуки в порядке:
# 1. notebooks/01_eda.ipynb - Exploratory Data Analysis
# 2. notebooks/02_preprocessing.ipynb - Preprocessing
# 3. notebooks/03_baselines.ipynb - Classical models
# 4. notebooks/04_lstm_autoencoder.ipynb - LSTM-AE
# 5. notebooks/05_lstm_vae.ipynb - LSTM-VAE
# 6. notebooks/06_evaluation.ipynb - Comparison
```

## 📊 Где найти результаты

После обучения результаты сохраняются в:

```
outputs/
├── metrics/
│   ├── isolation_forest_FD001_results.csv
│   ├── lstm_ae_FD001_results.csv
│   └── lstm_ae_FD001_predictions.csv
├── figures/
│   ├── rul_distribution.png
│   ├── sensor_trajectories.png
│   └── correlation_matrix.png
└── predictions/

models/
├── isolation_forest_FD001.pkl
├── lstm_ae_FD001_best.pth
└── lstm_ae_FD001_final.pth
```

## 🎯 Рекомендуемый порядок выполнения

### Для быстрой проверки (30 минут):
1. `python main.py --model isolation_forest --dataset FD001`
2. `python main.py --model lstm_ae --dataset FD001 --epochs 10`
3. Открыть `notebooks/01_eda.ipynb` и запустить все ячейки

### Для полного исследования (2-3 часа):
1. Обучить все 5 моделей на FD001
2. Обучить лучшую модель на FD002-FD004
3. Пройти все 6 ноутбуков
4. Сравнить результаты в `06_evaluation.ipynb`

## 📈 Ожидаемые результаты

### Isolation Forest (FD001):
- Precision: ~0.24
- Recall: ~0.73
- F1-Score: ~0.36
- ROC-AUC: ~0.92

### LSTM Autoencoder (50 эпох):
- Precision: ~0.40-0.60
- Recall: ~0.70-0.85
- F1-Score: ~0.50-0.70
- ROC-AUC: ~0.85-0.95

### LSTM VAE (100 эпох):
- Обычно немного лучше LSTM-AE
- Более стабильное обучение
- Лучше работает с малым количеством аномалий

## ⚙️ Настройка гиперпараметров

Вы можете изменить параметры в `src/config.py`:

```python
# Размер окна
window_size = 30  # попробуйте 20, 40, 50

# Порог аномалии
rul_threshold = 30  # попробуйте 20, 40, 50

# Архитектура LSTM
hidden_size = 128  # попробуйте 64, 256
latent_dim = 32    # попробуйте 16, 64
num_layers = 2     # попробуйте 1, 3
```

## 🐛 Устранение проблем

### Ошибка "Out of Memory"
```bash
# Уменьшите batch size
python main.py --model lstm_ae --dataset FD001 --batch_size 16
```

### Медленное обучение
```bash
# Уменьшите количество эпох для теста
python main.py --model lstm_ae --dataset FD001 --epochs 10
```

### Плохие результаты
- Увеличьте количество эпох (50-100)
- Попробуйте другой порог аномалии в config.py
- Измените размер окна (window_size)

## 📝 Для курсовой работы

### Что включить в отчет:

1. **Введение**
   - Описание задачи predictive maintenance
   - Обзор датасета NASA CMAPSS

2. **Методология**
   - Preprocessing pipeline
   - Описание моделей (Isolation Forest, LSTM-AE, LSTM-VAE)
   - Метрики оценки

3. **Эксперименты**
   - Результаты на FD001
   - Сравнение моделей
   - Визуализации из ноутбуков

4. **Результаты**
   - Таблица сравнения метрик
   - Графики ROC, PR curves
   - Примеры детекции аномалий

5. **Выводы**
   - Какая модель лучше и почему
   - Практическое применение
   - Направления улучшения

### Графики для отчета:
- `outputs/figures/rul_distribution.png`
- `outputs/figures/sensor_trajectories.png`
- `outputs/figures/correlation_matrix.png`
- ROC curves (создаются в ноутбуках)
- Reconstruction errors (создаются в ноутбуках)

## 🎓 Дополнительные эксперименты

Для более сильной работы можно добавить:

1. **Ablation study**: влияние размера окна
2. **Cross-validation**: на разных датасетах
3. **Ensemble**: комбинация нескольких моделей
4. **Attention mechanism**: добавить в LSTM
5. **Transfer learning**: обучить на FD001, тестировать на FD002

## 📚 Полезные команды

```bash
# Посмотреть структуру проекта
tree /F

# Проверить размер данных
python -c "from src.preprocessing import *; data = prepare_data_for_training(DataConfig(), 'FD001'); print(data['train_windows'].shape)"

# Быстрый тест всех моделей (по 5 эпох)
python main.py --model isolation_forest --dataset FD001
python main.py --model lstm_ae --dataset FD001 --epochs 5
python main.py --model lstm_vae --dataset FD001 --epochs 5
```

## ✨ Готово!

Проект полностью настроен и готов к использованию. Удачи с курсовой работой! 🚀
