# Учебная практика МИФИ и МТС

Анализируем сессии Shanghai Telecom. Прогнозируем длительность, следующую станцию и нагрузку, ищем необычные перемещения и паузы между подключениями. Код моделей лежит в `src/telecom_baseline/`, графики и выводы сохранены в [notebooks/baseline.ipynb](notebooks/baseline.ipynb).

Для пересчёта распакуйте ZIP проекта и положите 12 файлов XLSX из [архива с данными](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view?usp=sharing) прямо в папку `Shanghai-Telcome-Six-Months-DataSet/` в корне проекта. Из той же папки, где лежит `pyproject.toml`, запустите команды с помощью [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --frozen --python 3.12
uv run --no-sync --python 3.12 jupyter lab notebooks/baseline.ipynb
```

В JupyterLab выберите **Run → Run All Cells**. При первом запуске ноутбук сохранит подготовленные таблицы в `data/processed/`. Сохранённые результаты можно посмотреть без загрузки данных.

