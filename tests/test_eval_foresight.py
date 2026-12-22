"""Синтетический тест обвязки eval_foresight_video: настоящее полушарие + искусственные импульсы (без YOLO/CLIP)."""
import importlib.util, os
import numpy as np
from hvwe import RightHemisphere
from hvwe.contracts import SensoryPulse

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_foresight_video.py")
_spec = importlib.util.spec_from_file_location("eval_foresight_video", _p)
ev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ev)


def _pulse(ref, name, xyz, v):
    ess = np.zeros(512, np.float32); ess[hash(name) % 500 + 1] = 1.0
    return SensoryPulse(source_type_id=4, external_ref=ref, timestamp=0.0, coords=np.array(xyz, np.float32),
                        velocity=np.array(v, np.float32), essence_vector=ess, name=name,
                        half_extents=np.array([0.3, 0.8, 0.3], np.float32), confidence=0.9)


def _stream(fps=10.0, secs=12.0):
    rng = np.random.default_rng(0)
    for i in range(int(secs * fps)):
        t = i / fps
        ps = [_pulse(1, "person", [-3 + 1.2 * t, 0.9, 8.0], [1.2, 0, 0]),
              _pulse(2, "person", [-1.0, 0.9, 8.5], [0, 0, 0]),
              _pulse(3, "car", [8.0 - 3.0 * t, 0.7, 7.0 + 0.0 * t], [-3.0, 0, 0])]
        if t >= 6.0:                                   # бегун появляется внезапно
            ps.append(_pulse(4, "person", [0.0, 0.9, 3.0 + 4.0 * (t - 6.0)], [0, 0, 4.0]))
        for p in ps:
            p.coords = (p.coords + rng.normal(0, 0.03, 3)).astype(np.float32)
        yield t, ps


def test_eval_pipeline_end_to_end(tmp_path):
    fps, N = 10.0, 10
    brain = RightHemisphere(memory_path=str(tmp_path / "e.db"), vector_dim=512, dt=1 / fps, horizon_steps=N)
    rec = ev.run_eval(_stream(fps), brain, 1 / fps, N)
    brain.close()
    assert rec.fc_missing < 0.2 * len(rec.t_of_tick)          # прогнозы читаются из last_forecast
    res = ev.evaluate(rec, 1 / fps, horizons=(0.25, 1.0), near_m=2.0)
    for h in ("0.25", "1.0"):
        bh = res["by_horizon"][h]
        assert bh["hvwe"]["n"] > 50 and bh["cv"]["n"] > 50
        assert np.isfinite(bh["hvwe"]["mean"]) and bh["still"]["mean"] > 0.1   # движущиеся объекты: «стоит» ошибается
    assert res["early_warning"]["methods"]["cv"]["events_total"] >= 1          # машина проезжает мимо человека
    assert res["surprise"]["objects"]
    ev.make_plot(res, str(tmp_path / "p.png")); ev.print_summary(res)
