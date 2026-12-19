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
