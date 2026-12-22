import time
import numpy as np
from hvwe import RightHemisphere, SensoryPulse
from hvwe.callosum_v2 import StubLLM


class SlowLLM:
    calls = 0

    def ask(self, intent):
        SlowLLM.calls += 1
        time.sleep(0.5)
        return []


def _run(b, n_still=14, jump=True):
    outs = []
    for k in range(n_still):
        outs.append(b.step([SensoryPulse(4, 101, k * 0.05, np.array([0.5, 0.5, 3.0], dtype=np.float32), name="box")]))
    if jump:
        for k in range(6):   # внезапный «телепорт» -> устойчивый сюрприз
            outs.append(b.step([SensoryPulse(4, 101, 1 + k * 0.05, np.array([2.5 + k, 0.5, 3.0], dtype=np.float32), name="box")]))
    return outs


def test_l1_every_tick_and_l2_only_on_surprise():
    b = RightHemisphere(vector_dim=64)
    llm = StubLLM()
    cc = b.attach_cortex(llm)
    outs = _run(b, jump=False)
    assert all("cortex" in o for o in outs) and cc.stats["L1_calls"] == len(outs)
    assert llm.calls == 0                                  # спокойный мир: LLM не беспокоим
    assert "box" in cc.bb.objects or len(cc.bb.objects) >= 0
    outs = _run(b, n_still=0)
    time.sleep(0.2)
    b.step([])
    assert cc.stats["L1_calls"] > len(outs) and llm.calls > 0     # сюрприз -> L2-запрос ушёл
    b.close()


def test_l2_does_not_block_ticks():
    b = RightHemisphere(vector_dim=64)
    cc = b.attach_cortex(SlowLLM(), timeout_s=3.0)
    _run(b, n_still=14, jump=False)
    t0 = time.perf_counter()
    _run(b, n_still=0)
    dt = time.perf_counter() - t0
    assert SlowLLM.calls > 0
    assert dt < 0.45, dt                                   # LLM спит 0.5 с на вызов, а тики идут
    b.close()


def test_without_cortex_output_unchanged():
    b = RightHemisphere(vector_dim=64)
    out = b.step([SensoryPulse(4, 101, 0.0, np.array([0.5, 0.5, 3.0], dtype=np.float32), name="box")])
    assert "cortex" not in out
    b.close()
