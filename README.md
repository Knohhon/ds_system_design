## Проверка ДЗ №1 — настройка проекта

Нужны Make и uv.

```bash
git clone https://github.com/Knohhon/ds_system_design.git
cd ds_system_design

make setup
make check
```

## Проверка ДЗ №2 — Данные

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

## Эксперименты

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

Остановить сервисы с сохранением данных и истории запусков можно командой `make infra-down`.
