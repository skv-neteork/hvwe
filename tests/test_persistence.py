"""SQLite: память переживает перезапуск."""
import numpy as np
from hvwe import RightHemisphere, SensoryPulse

LAW = ("break_speed", ("bp", 7))


def test_instances_and_laws_roundtrip(tmp_path):
    path = str(tmp_path / "mem.db")
    b = RightHemisphere(memory_path=path, vector_dim=64)
    b.step([SensoryPulse(4, 101, 0.0, np.array([0.5, 0.5, 3.0], dtype=np.float32), name="box")])
    b.step([])
    b.loop.laws.register_law_hypothesis("break_speed", np.array([2.0], dtype=np.float32), scope=("bp", 7), from_book=True)
    for _ in range(4):
        b.loop.laws.update_law_evidence("break_speed", ("bp", 7), matched=True, sensor_weight=0.95)
    status = b.loop.laws.laws[LAW].status
    n_inst, refs = len(b.core.instances), dict(b.core.ext_refs)
    b.close()

    b2 = RightHemisphere(memory_path=path, vector_dim=64)
    try:
        assert len(b2.core.instances) == n_inst
        assert dict(b2.core.ext_refs) == refs
        law = b2.loop.laws.laws[LAW]
        assert law.status == status == 2
        assert float(law.value[0]) == 2.0
        assert law._bayes.confirmations == 4
    finally:
        b2.close()


def test_memory_path_is_isolated(tmp_path):
    b = RightHemisphere(memory_path=str(tmp_path / "a.db"), vector_dim=64)
    b.close()
    c = RightHemisphere(memory_path=":memory:", vector_dim=64)
    try:
        assert len(c.core.instances) == 1  # только сам агент
    finally:
        c.close()
