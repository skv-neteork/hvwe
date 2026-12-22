from hvwe.self_test import run_self_tests
from hvwe.benchmark_100 import run_100_benchmark


def test_self_test_passes():
    assert run_self_tests()["status"] == "PASS"


def test_internal_consistency_benchmark_is_deterministic(tmp_path):
    a = run_100_benchmark(seed=42, log_path=str(tmp_path / "a.jsonl"))
    b = run_100_benchmark(seed=42, log_path=str(tmp_path / "b.jsonl"))
    assert a["hvwe_accuracy_pct"] == b["hvwe_accuracy_pct"]
    assert a["tasks_total"] == 100
