# Стенд самообучения (HVWE v7.7.0a2)

Запуск (нужен PyBullet; в этом проекте — micromamba-окружение /workspace/hvwe_mamba/env, там же matplotlib):

    python stand.py --seeds 20 --episodes 50     # -> results.jsonl (~35 с на CPU)
    python report.py                             # -> learning_curves.png, results_numbers.md

Файлы: reality.py (PyBullet, скрытая физика), model.py (лёгкая модель мира + байесовские сетки убеждений), stand.py (4 руки),
report.py (таблицы и график). LLM: заглушка StubLLM; для настоящей модели задайте HVWE_BENCH_BASE_URL / HVWE_BENCH_MODEL / HVWE_BENCH_API_KEY.
