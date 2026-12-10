# Суррогатные модели СВЧ-фильтра

Модели предсказывают комплексные S11, S21 и S22 на 2001 частотной точке по 17 геометрическим размерам в миллиметрах. При сборке S-матрицы принимается S12 = S21.

| Папка | Содержимое |
|---|---|
| `methods/mlp + pca/` | MLP на 64 вещественных компонентах PCA |
| `methods/kriging + pca/` | Обычный кригинг с ядром Матерна 5/2 на том же базисе PCA |
| `methods/kan + pca/` | Сеть Колмогорова — Арнольда (KAN) на коэффициентах PCA |
| `methods/local ensemble + pca/` | Ансамбль локальных линейных регрессий по ближайшим соседям |
| `methods/polynomial ridge + pca/` | Полиномиальная Ridge для 64 координат PCA. Степень (2 или 3) и регуляризация выбираются по MAE на валидации. |
| `methods/kernel ridge + pca/` | Kernel Ridge для коэффициентов PCA с выбором между гауссовым и полиномиальным ядрами. |
| `methods/gradient boosting + pca/` | Градиентный бустинг из 250 деревьев с векторными листьями для коэффициентов PCA. |
| `methods/frequency mlp/` | Частотная MLP по геометрии и синусоидальным признакам частоты предсказывает шесть действительных и мнимых компонент. |
| `methods/vector fitting/` | Общие устойчивые полюса в нормированной полосе частот и кубическая Ridge для координат рационального отклика. |
| `utils/` | Чтение S2P, подготовка кэша, метрики и графики |
| `data/` | Исходные S2P и локальный кэш |

Исходные данные, кэш, обученные модели и папки `output/` остаются локально.

## Подготовка данных

Выполняйте команды из корня репозитория. Поместите в `data/` все 6000 исходных файлов `.s2p`. Сохраняйте относительные пути набора, поскольку индексы назначаются после сортировки по путям. Готовый кэш можно восстановить целиком в `data/cache/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m utils.prepare_data
```

## Обучение

```bash
python 'methods/mlp + pca/src/pca_mlp_64.py' train --depth 3 --width 128
```

MLP записывает чекпойнт, разбиение и метрики в `methods/mlp + pca/output/<дата_и_время>/`. В новом клоне скрипт генерирует те же индексы 5400/600 из seed `20261209`.

Для точного воспроизведения первого эксперимента с кригингом восстановите исходный прогон MLP в `methods/mlp + pca/output/2026-12-09_17-12-16_383852/`. Для сравнения с новым запуском передайте его каталог через `--reference-run`.

```bash
python 'methods/kriging + pca/src/pca_kriging.py' train \
  --reference-run 'methods/mlp + pca/output/<дата_и_время>'
```

### Взвешенный PCA

Добавьте `--weighted-pca` к команде обучения MLP. Перед PCA каждый центрированный канал масштабируется обратно пропорционально квадратному корню из его суммарной дисперсии на обучающей выборке. Один множитель используется для всех частот, действительной и мнимой частей канала. Это уравнивает суммарную дисперсию S11, S21 и S22 в пространстве PCA.

Передайте каталог этого прогона кригингу через `--reference-run`. Кригинг возьмёт из чекпойнта MLP базис, среднее и множители. Обе модели снимают масштабирование при восстановлении отклика и считают тестовые метрики на восстановленных S-параметрах.

## Прогноз кригинга

```bash
python 'methods/kriging + pca/src/pca_kriging.py' predict \
  --model 'methods/kriging + pca/output/<дата_и_время>/model.npz' \
  --s2p 'data/<вариант>.s2p' \
  --output prediction.npz
```

Для прогноза без файла замените `--s2p` и путь на `--geometry` и 17 размеров в порядке, указанном в `predict --help`.

## PCA + KAN

KAN обучает на каждом ребре линейную функцию и поправку из линейных B-сплайнов. По умолчанию сеть имеет размеры 17 → 64 → 64. Параметр `--hidden 128 64` задаёт два скрытых слоя шириной 128 и 64. Флаг `train --sweep` сравнивает семь архитектур на фиксированном разбиении 4800/600 внутри обучающей выборки, выбирает минимум MAE по модулю и переобучает победителя на всех 5400 вариантах. Базис PCA для всех кандидатов берётся из одного чекпойнта. Каталог прогона MLP определяет разбиение и преобразование PCA. Для сравнения со взвешенным PCA укажите прогон MLP с флагом `--weighted-pca`.

```bash
python 'methods/kan + pca/src/pca_kan.py' train \
  --reference-run 'methods/mlp + pca/output/<дата_и_время>'
python 'methods/kan + pca/src/pca_kan.py' predict \
  --model 'methods/kan + pca/output/<дата_и_время>/model.pt' \
  --s2p 'data/<вариант>.s2p' --output kan_prediction.npz
```

Для прогноза по размерам укажите `--geometry` и 17 чисел в порядке `PARAMETER_NAMES`.

## Ансамбль локальных регрессий + PCA

Каждый из 24 участников использует 90% обучающих геометрий и 15 из 17 признаков. Для каждой новой геометрии участник выбирает ближайших соседей, взвешивает их по расстоянию и строит локальную линейную регрессию. Модель усредняет 64 коэффициента PCA по участникам. Число соседей выбирается по MAE на внутренней валидации.

```bash
python 'methods/local ensemble + pca/src/local_ensemble.py' train \
  --reference-run 'methods/mlp + pca/output/<дата_и_время>'
python 'methods/local ensemble + pca/src/local_ensemble.py' predict \
  --model 'methods/local ensemble + pca/output/<дата_и_время>/model.npz' \
  --s2p 'data/<вариант>.s2p' --output ensemble_prediction.npz
```

## Обучение и прогноз остальных пяти методов

У каждого метода есть свой скрипт в `src/` и каталог `output/<дата_и_время>/` для моделей, метрик и графиков.

| Метод | Скрипт |
|---|---|
| polynomial ridge + pca | `methods/polynomial ridge + pca/src/pca_polynomial.py` |
| kernel ridge + pca | `methods/kernel ridge + pca/src/pca_kernel.py` |
| gradient boosting + pca | `methods/gradient boosting + pca/src/pca_boost.py` |
| frequency mlp | `methods/frequency mlp/src/frequency_mlp.py` |
| vector fitting | `methods/vector fitting/src/vector_fitting.py` |

Пример для полиномиальной Ridge. Для других методов подставьте соответствующие пути из таблицы.

```bash
method='methods/polynomial ridge + pca'
script="$method/src/pca_polynomial.py"
python "$script" train --reference-run 'methods/mlp + pca/output/<прогон MLP>'
python "$script" predict --model "$method/output/<прогон>/model.joblib" \
  --s2p 'data/<вариант>.s2p' --output prediction.npz
```

Режим `predict` также принимает `--geometry` и 17 размеров. Полиномиальная Ridge, Kernel Ridge и бустинг используют базис PCA выбранного прогона MLP. Частотная MLP и Vector Fitting обучаются по исходным откликам на том же разбиении.

## Графическое приложение

Из корня проекта запустите `python app.py` в окружении с зависимостями из `requirements.txt`. Выберите файл набора в формате GHz S RI с комментарием `! Parameters`, метод и обученный прогон из его каталога `output/`, затем нажмите **Рассчитать прогноз**. Модель получает только 17 геометрических параметров. Приложение сопоставляет исходные и предсказанные S11, S21 и S22 на общей сетке и показывает модули в дБ. Для файла рассчитываются MAE линейных модулей и RMSE комплексных откликов. MAE и R² на тестовой выборке берутся из сохранённых метрик выбранного прогона.

### Приложение для macOS

Откройте `dist/FilterViewer.app` двойным щелчком в Finder. В пакет входят Python, PyQt6 и локальные чекпойнты с метриками. Файл .s2p выбирается с диска после запуска.

Для повторной сборки на Mac с Apple Silicon установите зависимости проекта и выполните из его корня:

```bash
.venv/bin/python -m pip install pyinstaller==6.22.3
.venv/bin/python -m PyInstaller FilterViewer.spec
```
