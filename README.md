# Оценка релевантности компаний поисковому запросу

Проект по курсу ML System Design в ИТМО. Автор — Александр Сафронов.

Система для DealRocket оценивает компании из готовой поисковой выдачи
по запросу пользователя, названию и описанию. Результат — **«подходит»**,
**«не подходит»** или **«недостаточно данных»**.
Сервис скрывает непроверенные обоснования.
Цель — ускорить ручной отбор компаний для B2B-продаж.

В ДЗ №1 подготовлены
[дизайн-документ](docs/ml_system_design_doc.md) и окружение разработки.
В ДЗ №2 собран снимок запросов и выдачи, проведён [EDA](reports/eda.md)
и описаны этапы подготовки данных и моделей.
В ДЗ №3 обучен бейзлайн TF-IDF и проверены две локальные модели Qwen2.5.
В [отчёте](reports/hw3.md) — результаты на 960 парах и решение о пилоте.
В ДЗ №4 сервис принимает пакеты по HTTP; результаты замеров приведены в разделе «Внедрение».
Первичный поиск, сбор контактов и изменение интерфейса не входят в проект.

## Структура

```text
docs/ml_system_design_doc.md  — требования, архитектура и план оценки
reports/eda.md               — EDA: выводы и графики (reports/figures/)
reports/eda_summary.json     — агрегаты EDA
scripts/                     — выгрузка данных и EDA
data/raw/                    — локальные выгрузки, не входят в Git
pyproject.toml               — версия Python и настройки Ruff
requirements-dev.txt         — инструменты разработки
requirements-eda.txt         — зависимости выгрузки и EDA
.pre-commit-config.yaml      — проверки перед коммитом
.markdownlint-cli2.yaml      — правила проверки Markdown
```

## Подготовка окружения

Python 3.11+ и Git. Команды для macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
pre-commit install
```

## Проверки

```bash
pre-commit run --all-files
ruff check .
ruff format --check .
```

Pre-commit проверяет Markdown, YAML, TOML, конфликтные маркеры, оформление файлов
и ограничивает размер новых файлов до 500 КБ. При первом запуске он устанавливает
изолированное окружение Markdown-линтера; требуется доступ к сети.
Ruff проверяет и форматирует Python-код. Автоисправление: `ruff check --fix .`
и `ruff format .`. Версии Ruff в `requirements-dev.txt`
и `.pre-commit-config.yaml` должны совпадать.

## Данные и EDA

Выгрузки содержат данные DealRocket и хранятся только локально в `data/raw/`.
Для доступа нужны токен API и сессия админки DealRocket; их выдаёт владелец сервиса.

```bash
python3.12 -m venv .venv-eda
.venv-eda/bin/pip install -r requirements-eda.txt
export DEALROCKET_ADMIN_COOKIE='...'   # cookie сессии админки
export DEALROCKET_TOKEN='...'          # токен API
.venv-eda/bin/python scripts/export_admin_dialogs.py
.venv-eda/bin/python scripts/fetch_dealrocket_results.py --source admin --queries 80
.venv-eda/bin/python scripts/eda.py --excel <книга запросов менеджеров>.xlsx
```

Выгрузка выдачи повторяет поиск заново и пишет результат после каждого запроса:
прерванный запуск продолжается с места остановки. Повторная выгрузка даёт
новый снимок, потому что база и справочники DealRocket меняются.

## ДЗ №1

[Условия задания](https://gist.github.com/pacifikus/47424379293e0874859354ecd130ba13).
Ветка — `hw_1`, PR — в `main`. Ментору предоставляется доступ к репозиторию.
После проверки автора — ревью ментора и двух студентов, исправления и слияние.
Для получения оценки также требуется проверить работы двух студентов.

## ДЗ №2

[Условия задания](https://gist.github.com/pacifikus/bada0e4b597852e4bb50512daf451929).
Ветка — `hw_2`. Результаты: [EDA](reports/eda.md) и раздел 3 дизайн-документа.

## ДЗ №3

[Результаты сравнения моделей](reports/hw3.md).
[Подготовка пилота](docs/ml_system_design_doc.md#4-подготовка-пилота).

## ДЗ №4. HTTP-инференс

[Условия задания](https://gist.github.com/pacifikus/4e73e517206777e5eda623ff915918bb)
и [раздел «Внедрение»](docs/ml_system_design_doc.md#5-внедрение).
Для запуска достаточно репозитория и локальных весов Qwen2.5 1.5B. Снимок DealRocket
и токен доступа к нему не требуются.

В первом терминале запустите Ollama. Для воспроизведения замера использована версия 0.40.16.
Если Ollama уже работает, задайте ей те же параметры и перезапустите процесс.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=5 OLLAMA_CONTEXT_LENGTH=4096 ollama serve > /tmp/hw4_ollama.log 2>&1
```

Во втором терминале из корня репозитория установите веса и запустите API.
Сервис проверяет digest тега перед оценкой.

```bash
ollama pull qwen2.5:1.5b
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-inference.txt
.venv/bin/python -m uvicorn --app-dir scripts inference_api:app --host 127.0.0.1 --port 18764 --no-access-log
```

В третьем терминале проверьте готовность и отправьте пакет:

```bash
curl -fsS http://127.0.0.1:18764/readyz
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/relevance.json http://127.0.0.1:18764/v1/relevance
```

Ответ содержит две строки в порядке запроса. У пустой карточки `demo-2` будет
`label: insufficient_data` и `attempts: 0`. Для проверки контракта и повторения нагрузки:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/hw4_load_test.py --out /tmp/hw4_load.json --ollama-log /tmp/hw4_ollama.log
```

Для измерения задержки самой модели на время теста Ollama должна обслуживать только
этот API. Чтобы измерить холодный старт, перед прогоном на выделенном стенде
выгрузите модель командой `ollama stop qwen2.5:1.5b` и добавьте к запуску теста
`--cold`. Скрипт проверит, что в памяти нет загруженных моделей.
Для отдельного клиента используйте `--network --url http://127.0.0.1:18764`
с локальным туннелем до API. В этой серии выполняются прогрев и десять пакетов.
Параметр `--ollama-log` добавляет в JSON распределение длительностей вызовов
основной серии. Для одних лишь клиентских замеров параметр можно опустить.

График из отчёта можно перестроить по сохранённым измерениям:

```bash
.venv/bin/python -m pip install matplotlib==3.10.7
.venv/bin/python scripts/hw4_plot.py reports/hw4_load.json /tmp/hw4_latency.png
```

Проверка с публичными примерами требует локального снимка и прогнозов ДЗ №3.
Запускайте её отдельно от нагрузки при работающем локальном API из этой версии.

```bash
.venv/bin/python scripts/hw4_quality.py --run data/work/review --out /tmp/hw4_quality.json
```
