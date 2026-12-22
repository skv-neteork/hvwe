# HVWE clean_v2 — Шпаргалка для запуска в Google Colab (T4)

Все скрипты запускаются одной строкой в ячейке Colab (после подключения Google Диска или с автоматическим монтированием внутри скрипта).

## 1. Тесты матрицы самообучения + бенчмарк скорости (N = 50, 100, 300, 1000)

```python
%run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_hvwe_clean_bench.py
```

Скрипт сам распакует `hvwe_clean_v2.zip` в `/content/hvwe_clean_v2`, прогонит:
- все 5 новых тестов `test_hvwe_clean.py` (динамика `novelty`, плотность 64D-вектора, отсутствие кросс-тока, сохранение >16 пар после `sleep_homeostasis`, реальный 3D-поиск соседей в `route_focus`, единый слой `NeuralField + CorticalPairMemory`);
- все 8 исходных регрессионных тестов;
- живой бенчмарк скорости `RightHemisphere.step()` и `predict_horizon()` на 50, 100, 300 и 1000 объектах (в Colab автоматически подхватится `scipy.spatial.cKDTree`).

## 2. Тест готового моно-3D SLAM/реконструктора (VGGT-1B) на видео квартиры

```python
%run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_mono_slam_flat.py
```

Почему выбран **VGGT-1B** (`facebook/VGGT-1B`, CVPR 2025 Best Paper):
- Чистый PyTorch + HuggingFace — **нулевая сборка C++/CUDA-ядер** (ставится за 10 секунд на Colab T4).
- Работает в `torch.float16` на T4 (15 ГБ VRAM) без переполнения памяти.
- Автоматически находит `IMG_0233.MOV` в папке `видео для обучения ` на Диске, строит 6-DoF траекторию камеры и плотное 3D-облако точек.
- Сохраняет карту сверху и профиль высоты камеры в `hvwe_vsibench/clean_v2/slam_out/slam_topview.png` и `slam_report.json`, и сразу показывает картинку в ячейке.

## Что исправлено в `clean_v2`

1. **`foresight.py` + `spatial_hash.py` + `dynamometer.py` + `causal.py`**:
   - Убраны `self.core.fork()` (×2 на такт), питоновский O(N²) `find_support` и плотный тензор `(N, N, 3)` на 60 МБ.
   - `predict_horizon` переведён на плоские NumPy-массивы `(N, 3)` + пространственный индекс (`scipy.spatial.cKDTree` в Colab / быстрый pure-NumPy spatial hash grid без внешних зависимостей).
   - Векторизован поиск паттернов навыков `_find_pattern` (один матричный проход вместо Python-цикла).
   - Убраны O(N²) парные циклы в `dynamometer.py` и `causal.py`.
2. **`cortical_memory.py` + `neural_field.py` + `sdk.py`**:
   - Исправлена математика `familiarity` и `W_cort`: Widrow-Hoff delta-rule с сохранением знака `outer` (убран баг `np.abs(outer)`). Теперь `novelty` реально падает с `1.0 -> 0.65 -> 0.275 -> 0.075` за 0/1/3/6 повторений и остаётся `~0.995` для незнакомых пар.
   - Убраны 33/48 пустых поведенческих слотов: 32D семантики + 32D ортогональной (QR) проекции 16 плотных поведенческих признаков (все 64 слота активны).
   - Убран жёсткий лимит `LIMIT 16` во сне (`top_k=256` + мягкое забывание и delta-rule replay — проверено на 40/40 парах).
   - `route_focus` ищет ближайших соседей по реальным 3D-координатам через `spatial_hash` / `cKDTree`, а не по индексам `range(i+1, i+6)`.
   - Убран `commit()` SQLite на каждый вызов `record_experience` (батч-сброс через `flush()` на сне/закрытии).
   - `NeuralField` и `CorticalPairMemory` объединены в единый слой (`neural_field.attach_cortical(cortical_memory)` и `sleep_consolidate_unified()`) с полной обратной совместимостью API.
