# Titanic — Machine Learning from Disaster

Решение задачи бинарной классификации для соревнования (https://www.kaggle.com/competitions/titanic).

Цель проекта — предсказать, выжил ли пассажир Титаника, используя информацию о классе билета, поле, возрасте, стоимости билета, семье, каюте и билете.

## Краткое описание

В проекте реализован полный ML-pipeline:

- загрузка, проверка и оптимизация памяти данных;
- feature engineering и обработка пропусков;
- preprocessing, кодирование и scaling признаков;
- подбор гиперпараметров;
- кросс-валидация и трекинг экспериментов;
- обучение финальной модели и создание Kaggle submission;
- ансамблирование моделей через average, hard voting и stacking.

Лучший локальный результат среди проведённых экспериментов был получен для hard voting ансамбля: около `0.85 Accuracy` на 5-fold CV. Лучший зафиксированный результат на Kaggle leaderboard: `0.77990 Accuracy`.

## Данные

Используются стандартные файлы соревнования:

```text
data/train.csv
data/test.csv
```

Train-набор содержит 891 размеченного пассажира, test-набор — 418 пассажиров.

Target:

```text
Survived
```

- `0` — пассажир не выжил;
- `1` — пассажир выжил.

## Feature engineering

Из исходных признаков создаются дополнительные:

- `Title` — обращение пассажира, извлечённое из `Name`;
- `Deck` — палуба, извлечённая из `Cabin`;
- `TicketPrefix` — префикс билета;
- `TicketNumber` — числовая часть билета;
- `TicketGroupSize` — число пассажиров с одинаковым билетом.

После извлечения признаков исходные `Name`, `Cabin` и `Ticket` удаляются.

## Preprocessing

Pipeline выполняет следующие шаги:

- пропуски `Age` заполняются медианой;
- пропуски `Fare` заполняются медианой по группам `Pclass` и `Sex`;
- пропуски `Embarked` заполняются модой;
- к `Fare` применяется `log1p`-преобразование;
- категориальные признаки кодируются через One-Hot Encoding для моделей, которым нужны числовые признаки;
- `StandardScaler` применяется для KNN, Logistic Regression и DNN;
- CatBoost получает исходные категориальные признаки без One-Hot Encoding.

## Модели

В проекте были протестированы:

- Logistic Regression;
- K-Nearest Neighbors;
- Decision Tree;
- Random Forest;
- CatBoost;
- LightGBM;
- XGBoost;
- Deep Neural Network на PyTorch.

Для классических моделей используется `GridSearchCV`. Для DNN используется `RandomizedSearchCV`, поскольку полный перебор архитектур и параметров обучения слишком дорогой по времени.

## Deep Neural Network

Для нейросети реализован sklearn-совместимый классификатор на PyTorch.

```text
Input
→ Linear
→ BatchNorm (опционально)
→ Activation
→ Dropout (опционально)
→ Hidden layers
→ Linear(1)
```

Для обучения используются:

- `BCEWithLogitsLoss`;
- оптимизаторы `Adam`, `AdamW` или `SGD`;
- scheduler `CosineAnnealingLR`;
- фиксированный random seed;
- CPU или Apple MPS.

Подбираются размеры и число скрытых слоёв, функция активации, BatchNorm, Dropout, optimizer, learning rate, weight decay, batch size, число эпох и scheduler.

## Валидация

Для оценки моделей используется:

```text
StratifiedKFold, n_splits=5, shuffle=True, random_state=42
```

Основная метрика — `Accuracy`. Все preprocessing-операции обучаются только на train-части конкретного фолда, чтобы избежать утечки target.

Примерные лучшие локальные результаты:

- Logistic Regression: `~0.829`;
- Random Forest: `~0.837`;
- CatBoost: `~0.839`;
- LightGBM: `~0.847`;
- XGBoost: `~0.848`;
- Hard Voting Ensemble: `~0.850`.

Средняя accuracy, стандартное отклонение и score каждого фолда сохраняются в `experiments.csv`.

## Ансамбли

Реализованы следующие подходы:

- **Average Ensemble** — усреднение вероятностей базовых моделей;
- **Hard Voting** — итоговый класс определяется большинством голосов;
- **Stacking Linear** — мета-модель `LinearRegression`;
- **Stacking Ridge** — мета-модель `Ridge` с L2-регуляризацией.

Для stacking используются OOF-предсказания: каждая базовая модель предсказывает объект, target которого она не видела при обучении. Это предотвращает утечку данных в мета-модель.

Базовые модели ансамбля:

- Logistic Regression;
- CatBoost;
- LightGBM;
- XGBoost.

Каждая модель использует собственный preprocessing. Например, CatBoost работает с нативными категориями, Logistic Regression использует One-Hot Encoding и `StandardScaler`, а LightGBM/XGBoost используют One-Hot Encoding без scaling.

## Kaggle submission

После финального обучения создаётся файл:

```text
submission.csv
```

Его формат:

```text
PassengerId,Survived
892,0
893,1
...
```

Leaderboard в текущем Titanic Getting Started соревновании считается по всем 418 строкам test-набора. Для удобного сравнения моделей рекомендуется загружать файлы с понятными именами, например `submission_xgboost.csv` или `submission_hard_voting.csv`.

## Структура проекта

```text
data.py                    Загрузка данных и оптимизация памяти
data_validation.py         Проверка качества данных
feature_engineering.py     Создание признаков
preprocessing.py           Preprocessing pipeline
models.py                  Фабрика моделей
hyperparameter_tuning.py   GridSearchCV и RandomizedSearchCV
validation.py              Cross-validation
dnn.py                     Реализация PyTorch MLPClassifier
ensembles.py               Average, Voting и Stacking ансамбли
model_training.py          Финальное обучение и сохранение модели
inference.py               Предсказания и создание submission
experiment_tracking.py     Сохранение результатов экспериментов
config.yaml                Конфигурация проекта
main.py                    Точка входа
```

## Запуск

Установить зависимости:

```bash
pip install -r requirements.txt
```

Запустить обучение:

```bash
python main.py
```

В `config.yaml` можно переключать режим работы:

```yaml
run:
  mode: 'single_model'
```

или:

```yaml
run:
  mode: 'ensemble'
```

## Выводы

Titanic — небольшой табличный датасет, поэтому более сложная модель не обязательно превосходит более простую на Kaggle leaderboard. CV-score и leaderboard score могут различаться из-за малого размера train-набора, выбора гиперпараметров на одних и тех же фолдах и отличий test-набора.

Поэтому при выборе финального решения важно анализировать не только средний CV-score, но и разброс по фолдам, отдельные результаты моделей и устойчивость ансамбля.
