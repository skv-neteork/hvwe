"""
run_hvwe_clean_bench.py — Запуск всех тестов и бенчмарка HVWE clean_v2 в Colab одной строкой:
  %run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_hvwe_clean_bench.py
"""
from __future__ import annotations
import importlib.util
import inspect
import os
import pathlib
import sys
import tempfile
import zipfile

DRIVE_DIR = "/content/drive/MyDrive/hvwe_vsibench/clean_v2"
ZIP_PATH = os.path.join(DRIVE_DIR, "hvwe_clean_v2.zip")
LOCAL_DIR = "/content/hvwe_clean_v2"


def ensure_unpacked() -> str:
    if os.path.isdir("/content") and not os.path.isdir("/content/drive/MyDrive"):
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception:
            pass

    if os.path.isfile(ZIP_PATH):
        need_extract = not os.path.isdir(os.path.join(LOCAL_DIR, "src", "hvwe"))
        if not need_extract:
            # Перераспаковать, если архив свежее локальной папки
            need_extract = os.path.getmtime(ZIP_PATH) > os.path.getmtime(LOCAL_DIR)
        if need_extract:
            os.makedirs(LOCAL_DIR, exist_ok=True)
            print(f"[HVWE] Распаковываю {ZIP_PATH} -> {LOCAL_DIR} ...")
            with zipfile.ZipFile(ZIP_PATH, "r") as zf:
                zf.extractall(LOCAL_DIR)
        return LOCAL_DIR

    # Локальный запуск (вне Colab)
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isdir(os.path.join(here, "src", "hvwe")):
        return here
    raise FileNotFoundError(f"Не найден {ZIP_PATH} и локальный src/hvwe")


def run_test_module(py_path: str) -> int:
    spec = importlib.util.spec_from_file_location("hvwe_test_mod", py_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    count = 0
    for name in sorted(dir(mod)):
        if name.startswith("test_") and callable(getattr(mod, name)):
            fn = getattr(mod, name)
            with tempfile.TemporaryDirectory() as td:
                if "tmp_path" in inspect.signature(fn).parameters:
                    fn(pathlib.Path(td))
                else:
                    fn()
            print(f"  [PASS] {os.path.basename(py_path)}::{name}")
            count += 1
    return count


def main():
    root = ensure_unpacked()
    src_dir = os.path.join(root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        import scipy.spatial
        backend = "scipy.spatial.cKDTree"
    except Exception:
        backend = "pure-NumPy spatial hash grid"
    print(f"[HVWE clean_v2] Root: {root} | Spatial backend: {backend}\n")

    import test_hvwe_clean
    bench = test_hvwe_clean.run_all()

    print("\n=== Original Regression Tests ===")
    total_orig = 0
    for rel in (
        "tests/test_cortical_memory.py",
        "tests/test_neural_field.py",
        "tests/test_sleep_consolidation.py",
    ):
        full = os.path.join(root, rel)
        if os.path.isfile(full):
            total_orig += run_test_module(full)
    print(f"\n[DONE] Все тесты пройдены (5 новых + {total_orig} регрессионных). N=1000 predict_horizon={bench[1000]['predict_horizon_ms']} ms, step={bench[1000]['step_ms']} ms.")


if __name__ == "__main__":
    main()
