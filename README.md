## Проверка ДЗ №1 — настройка проекта

Нужны Make и uv.

```bash
git clone https://github.com/Knohhon/ds_system_design.git
cd ds_system_design

make setup
make check
```

## Проверка ДЗ №2 — подготовка данных CIFAR-10

Нужны настроенный проект из ДЗ №1 и запущенный Docker с поддержкой Compose.

```bash
make s3-up
make ingest
make data
```

[Консоль RustFS](http://localhost:9001) · ключи из `.env` · бакет `ml-datasets`

- `raw/` — исходный архив.
- `processed/cifar10/v1/` — PNG, разметка, `stats.json` и `manifest.json`.

Остановка — `make s3-down`.

### [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

60 000 RGB-изображений 32×32. Классы — самолёт, автомобиль, птица, кошка, олень, собака, лягушка, лошадь, корабль, грузовик.

Из 50 000 обучающих примеров 5 000 выделены в val со стратификацией (`seed=42`). В train осталось 45 000, в test — исходные 10 000. Статистики RGB рассчитаны по train в диапазоне [0, 1].

## Проверка ДЗ №3 — обучение моделей и эксперименты в MLflow

Для запуска нужны Make, uv и Docker Compose. При первом запуске `make infra-up` создаёт `.env` из `.env.example`, поднимает RustFS и MLflow и собирает образ для обучения на CPU.

```bash
make setup
make infra-up

# Только если processed/cifar10/v1/ ещё нет в S3
make ingest
make data

make experiments CONFIG=configs/grid.yaml
```

Сначала обучается линейная модель из `configs/baseline.yaml`, затем шесть CNN из `configs/simple_cnn.yaml` с параметрами из `configs/grid.yaml`. Каждый запуск выполняется в отдельном контейнере. Все модели обучаются пять эпох на одной стратифицированной выборке из 10 000 изображений при `seed=42`. Для полного train укажите `data.max_train_samples: null`. Версия данных кешируется в `data/training-cache/`.

Для отдельного запуска измените параметры в YAML и выполните

```bash
docker compose run --rm -e GIT_COMMIT="$(git rev-parse HEAD)" trainer --config configs/simple_cnn.yaml
```

В [MLflow](http://localhost:5000) откройте эксперимент `cifar10-classification`. Для каждого запуска доступны параметры, метрики по эпохам, время обучения, матрица ошибок на val и лучший чекпоинт. Копии `model.pt`, `config.yaml` и `metrics.json` хранятся в `s3://mlflow/models/<experiment_name>/<run_name>/`. При повторном запуске к занятому имени добавляется часть идентификатора MLflow.

После серии команда печатает таблицу метрик и разницу между минимальным `val_loss` лучшей CNN и baseline. Отрицательная разница означает, что CNN лучше. Для каждого запуска test оценивается один раз после восстановления весов лучшей эпохи. Метрики test не участвуют в выборе модели.

### Результаты экспериментов

Жирным выделена конфигурация с минимальным `val_loss`. Для каждой модели указана эпоха лучшего чекпоинта.

| Модель | LR | Batch size | Эпоха | Val loss | Val accuracy | Val macro-F1 | Test loss | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear (baseline) | 0.001 | 128 | 3 | 1.8984 | 0.3472 | 0.3414 | 1.8967 | 0.3527 | 0.3457 |
| CNN | 0.0003 | 64 | 5 | 1.2526 | 0.5588 | 0.5615 | 1.2685 | 0.5566 | 0.5587 |
| CNN | 0.0003 | 128 | 5 | 1.3213 | 0.5364 | 0.5314 | 1.3280 | 0.5315 | 0.5263 |
| CNN | 0.001 | 64 | 5 | 1.1464 | 0.6000 | 0.6043 | 1.1602 | 0.5915 | 0.5965 |
| **CNN** | **0.001** | **128** | **5** | **1.1375** | **0.6046** | **0.6037** | **1.1573** | **0.5958** | **0.5937** |
| CNN | 0.003 | 64 | 5 | 1.2413 | 0.5652 | 0.5701 | 1.2627 | 0.5625 | 0.5668 |
| CNN | 0.003 | 128 | 5 | 1.1890 | 0.5908 | 0.5894 | 1.2138 | 0.5776 | 0.5747 |

Все конфигурации CNN показали лучшие результаты по сравнению с линейной моделью. По минимальному значению val_loss (1.1375) была выбрана CNN с lr=0.001 и batch_size=128. На тестовой выборке выбранная модель достигла accuracy 59,58%, ну такое себе.

Остановить сервисы с сохранением данных и истории запусков можно командой `make infra-down`.

## Проверка ДЗ №4 — Serving модели в Triton

В [configs/serving.yaml](configs/serving.yaml) выбран запуск `cnn-lr0.001-bs128-seed42-62beebe1` эксперимента `cifar10-classification`. У него минимальный `val_loss` из шести CNN в сетке ДЗ №3 — 1.137516 на эпохе 5.

- Артефакты — `s3://mlflow/models/cifar10-classification/cnn-lr0.001-bs128-seed42-62beebe1/`.
- Данные — `s3://ml-datasets/processed/cifar10/v1/`. Экспорт и проверка читают путь к версии из `config.yaml` запуска.
- Модель Triton — `cifar_cnn`, версия `1`. Два экземпляра позволяют обрабатывать запросы на CPU параллельно. Dynamic batching объединяет ожидающие запросы в батчи до 64 примеров с ожиданием до 500 мкс. Это начальные параметры для замеров.

### Запуск

В корне клона выполните

```bash
make setup
make infra-up
```

Если RustFS пуст, сначала восстановите данные и запуски ДЗ №3.

```bash
make ingest
make data VERSION=v1 VAL_SIZE=5000 SEED=42
make experiments CONFIG=configs/grid.yaml
```

Сверьте строку `Best CNN` с `model.s3_path` в конфигурации serving. В пустом S3 первый запуск с теми же параметрами получит имя `cnn-lr0.001-bs128-seed42` без суффикса. Если имя отличается, укажите фактический путь к победителю по `val_loss` в `configs/serving.yaml` перед экспортом. При наличии артефактов в S3 повторное обучение не требуется.

```bash
make export
make serve-up
curl --fail http://localhost:8000/v2/models/cifar_cnn/versions/1/ready
curl --fail http://localhost:8080/health
```

Для экспорта `uv run --locked` дополнительно устанавливает PyTorch 2.8.0 для CPU, ONNX 1.19.0 и ONNX Runtime 1.22.0 в отдельное окружение. Экспорт использует opset 17 и проверяет совпадение логитов для батчей 1 и 2. По умолчанию Compose запускает Triton 25.07 с той же [версией ONNX Runtime](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/introduction/compatibility.html).

Если Docker сообщает об ошибке `unexpected commit digest`, проверьте загрузку отдельно командой `docker compose pull triton`. Для проверки другой версии с ONNX Runtime 1.22.0 можно задать `TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.06-py3` в `.env` и повторить загрузку. При `403 Forbidden` проверьте доступ Docker к `nvcr.io`.

Все цели принимают `SERVING_CONFIG=configs/serving.yaml`. Пути `MODEL_REPOSITORY`, `SERVING_DATA`, адрес `TRITON_URL` и порт `SERVING_PORT` задаются в `.env`. В Compose обёртка обращается к `http://triton:8000`. Порты Triton на хосте — 8000 (HTTP), 8001 (gRPC), 8002 (метрики).

Пример с PNG из кеша ДЗ №3. На новой машине с готовым S3 команда `make verify` заполнит кеш перед первым запросом.

```bash
image=data/training-cache/ml-datasets/processed/cifar10/v1/images/test_00000.png
curl --fail -F "file=@$image" http://localhost:8080/predict
```

Сервис декодирует PNG и JPEG в RGB и при необходимости меняет размер до 32×32 билинейной интерполяцией. Нормализация совпадает с обучением — деление на 255, вычитание среднего и деление на стандартное отклонение каждого канала. Вероятности идут в порядке классов из разметки.

### Проверка метрик

`make verify` отправляет все 10 000 test-изображений через `POST /predict` и сравнивает результат с `metrics.json` в S3. Допуск для cross-entropy равен 0.0001 из-за округления операций FP32 в разных средах исполнения. При близких логитах возможна смена класса. Для accuracy и macro-F1 допуск равен 0.001 по шкале от 0 до 1. Для accuracy это разница в 10 правильных ответов.

| Метрика | Обучение | Сервис | Абсолютная разница |
|---|---:|---:|---:|
| loss | 1.157324517 | 1.157324519 | 0.000000002 |
| accuracy | 0.595800000 | 0.595800000 | 0.000000000 |
| macro_f1 | 0.593723489 | 0.593723489 | 0.000000000 |

Все три метрики прошли проверку на 10 000 тестовых изображениях. Accuracy и macro-F1 совпали с эталонными значениями из `metrics.json` в S3 до девятого знака после запятой. Абсолютная разница по loss составила 0.000000002 при допуске 0.0001.

Для проверки чувствительности к нормализации временно замените `mean` в `data/serving/stats.json` на `[0, 0, 0]`, выполните `docker compose restart serving` и после готовности повторите `make verify`. Ожидается ненулевой код возврата. Восстановите файл, перезапустите обёртку и повторите проверку.

### Нагрузка и остановка

`make load-test` выполняет 50 запросов прогрева и 1000 измерений для каждого уровня параллелизма (1, 2, 5, 10). Каждый запуск перезаписывает [отчёт](reports/load_test.md) и [сырые измерения](reports/load_test.csv).

Параметры обоих скриптов можно задать напрямую.

```bash
uv run --locked python -m ds_project.serving.verify --config configs/serving.yaml \
    --url http://localhost:8080 --loss-tolerance 0.0001 --accuracy-tolerance 0.001 --f1-tolerance 0.001
uv run --locked python -m ds_project.serving.load_test --config configs/serving.yaml \
    --url http://localhost:8080 --workers 1 2 5 10 --requests 1000 --warmup 50 --seed 42
```

`make serve-down` останавливает обёртку и Triton. Остальную инфраструктуру можно остановить отдельно командой `make infra-down`.

## Проверка ДЗ №5 — Демо

### Запуск

Нужны Docker Compose, uv, Make и подготовленные в ДЗ №3 данные и модель в S3.
Проверьте путь к запуску в `configs/serving.yaml`. Из корня репозитория выполните

```bash
make setup
make infra-up
make export
make demo-up
```

Если модель уже экспортирована и конфигурация не менялась, достаточно `make demo-up`.
Демо использует отдельное окружение Gradio 6. При первом запуске uv создаёт
`demo/uv.lock`, а Docker устанавливает зависимости из него с `--locked`.

Откройте [демо CIFAR-10](http://localhost:7860). Перетащите PNG или JPEG в окно либо
выберите файл и нажмите «Распознать». Нажатие на любой из четырёх примеров из
тестовой выборки сразу запускает распознавание. Рядом с изображением появятся пять
наиболее вероятных классов в процентах, имя и версия модели.

Gradio отправляет изображение в обёртку ДЗ №4 через `POST /predict`. Адрес внутри
Compose задаёт `DEMO_API_URL` (по умолчанию `http://serving:8080`), порт на хосте —
`DEMO_PORT` (по умолчанию `7860`). Порядок классов берётся из файла `classes.json`,
который `make export` извлекает из тестовой разметки.

### Фото вне CIFAR-10

Я взял мемы с 7tv.

HUH (ориг. https://7tv.app/emotes/01FKKW7C1G0008TM5NY9QEFEDW) - сервис ответил что собака, возможно из-за того что png из gif'ки оказалась довольно сильно сжатой.

Jokerge (ориг. https://7tv.app/emotes/01GB8R1ZF0000BX30STW7STTS2) - сервис ответил что корабль. Тут просто такого класса нет вообще, наверное под такую картинку подойдет только класс мемы.

### Остановка

Остановить демо, обёртку и Triton можно командой `make demo-down`.
Чтобы остановить и инфраструктуру обучения, выполните `make infra-down`.

### Скриншоты
![Скрин 1](reports/screenshots/hw5_airplane.png)
![Скрин 2](reports/screenshots/hw5_cat.png)
![Скрин HUH](reports/screenshots/hw5_huh.png)
![Скрин Jokerge](reports/screenshots/hw5_jokerge.png)
![Скрин ошибки](reports/screenshots/hw5_err.png)
