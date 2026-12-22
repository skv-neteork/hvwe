# Внешний бенчмарк HVWE (скелет)

Отвечает на вопрос, который внутренний `benchmark_100` не может: **помогает ли результат HVWE реальной LLM?**

* Эталон считает **PyBullet** (независимый движок), а не формулы HVWE.
* Три руки: `llm_only` (вопрос), `llm_plus_hvwe` (тот же вопрос + вывод HVWE.imagine), `hvwe_direct` (HVWE без LLM против PyBullet).
* Зашитых baseline нет: baseline - это настоящая LLM без подсказки.
* Сценарии (`scenarios.py`): скольжение до остановки, падение кубика с края стола, столкновение двух кубиков. Добавить свой - функция `make_*` + функция эталона в `physics_gt.py` + ветка в `hvwe_arm.direct_answer`.
* Оценка: число в допуске (rel_tol/abs_tol сценария) или совпадение да/нет. Выход - JSONL, по строке на сценарий.

## Запуск локально
```bash
pip install -e ".[bench]"          # numpy + pybullet (на Linux pybullet собирается: нужен g++)
export PYTHONPATH=src
python benchmarks/external/run_benchmark.py --n 10 --no-llm      # только эталон и hvwe_direct
export HVWE_BENCH_BASE_URL=https://api.openai.com/v1   # любой OpenAI-совместимый
export HVWE_BENCH_MODEL=gpt-4o-mini
export HVWE_BENCH_API_KEY=sk-...
python benchmarks/external/run_benchmark.py --n 20 --out results.jsonl
```
Без `HVWE_BENCH_*` включается stub: ответы случайные, в JSONL стоит `stub: true` - это проверка конвейера, не результат.

## Colab с Qwen2.5-VL (или любой моделью с vLLM)
```python
!pip -q install pybullet vllm numpy
!git clone <ваш репозиторий> hvwe && cd hvwe && pip -q install -e .
# в отдельной ячейке/процессе поднять OpenAI-совместимый сервер:
!nohup python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-VL-3B-Instruct --port 8000 --max-model-len 4096 > vllm.log 2>&1 &
import os
os.environ.update(HVWE_BENCH_BASE_URL="http://localhost:8000/v1", HVWE_BENCH_MODEL="Qwen/Qwen2.5-VL-3B-Instruct", PYTHONPATH="src")
!python benchmarks/external/run_benchmark.py --n 30 --out results.jsonl
```
Для T4 берите 3B (или квантованную 7B). Сценарии текстовые, картинки не нужны; VLM используется как обычная LLM. A/B для чертежа (Set-of-Mark) - отдельная задача: добавить руку с изображением.

## Ограничения
* Малые выборки дают широкие доверительные интервалы: берите n >= 30 на тип и считайте интервалы Уилсона.
* HVWE и PyBullet по-разному решают контакты; расхождение hvwe_direct - тоже результат, а не баг бенчмарка.
* Подсказка HVWE может быть неверной: смотрите, исправляет ли LLM ошибки подсказки.
