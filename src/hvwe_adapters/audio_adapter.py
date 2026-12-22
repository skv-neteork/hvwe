import hashlib
import numpy as np
from typing import List, Optional
from hvwe.contracts import BaseAdapter, SensoryPulse, PolarUncertainty

class AudioAdapter(BaseAdapter):
    """
    Третий орган чувств (бинауральный / TDOA слух):
    Отдаёт направление (азимут, угол места) и грубую оценку дальности в СФЕРИЧЕСКИХ координатах.
    Ядро HVWE само разворачивает сферическую ошибку в дугу ковариации Sigma_xyz через Якобиан.
    """
    modality = "audio"
    source_type_id = 5

    def __init__(self, vector_dim: int = 512, azim_sigma_deg: float = 6.0,
                 elev_sigma_deg: float = 10.0, range_sigma_m: float = 1.4):
        self.vector_dim = vector_dim
        self.azim_rad = float(np.deg2rad(azim_sigma_deg))
        self.elev_rad = float(np.deg2rad(elev_sigma_deg))
        self.range_m = float(range_sigma_m)

    def _sound_essence(self, label: str) -> np.ndarray:
        v = np.zeros(self.vector_dim, dtype=np.float32)
        digest = hashlib.blake2b(f"audio:{label.strip().lower()}".encode("utf-8"), digest_size=8, person=b"hvwe_audio_v1").digest()
        h = int.from_bytes(digest, "little", signed=False)
        v[1 + (h % max(1, self.vector_dim - 1))] = 1.0
        return v

    def poll(self, raw_events: List[dict], timestamp: float) -> List[SensoryPulse]:
        """
        raw_events: список событий {"id": int, "azimuth_deg": float, "elevation_deg": float,
                                    "range_m": float, "label": str, "confidence": float, "essence"?: ndarray}
        """
        pulses: List[SensoryPulse] = list()
        for idx, ev in enumerate(raw_events, start=1):
            az = float(np.deg2rad(ev.get("azimuth_deg", 0.0)))
            el = float(np.deg2rad(ev.get("elevation_deg", 0.0)))
            r = max(0.15, float(ev.get("range_m", 3.0)))

            x = r * np.cos(el) * np.sin(az)
            y = r * np.sin(el)
            z = r * np.cos(el) * np.cos(az)

            ess = ev.get("essence")
            if ess is None:
                ess = self._sound_essence(str(ev.get("label", "sound")))

            unc = PolarUncertainty(
                mode="spherical",
                sigma=(
                    float(np.deg2rad(ev.get("azim_sigma_deg", np.rad2deg(self.azim_rad)))),
                    float(np.deg2rad(ev.get("elev_sigma_deg", np.rad2deg(self.elev_rad)))),
                    float(ev.get("range_sigma_m", self.range_m)),
                ),
            )
            pulses.append(SensoryPulse(
                source_type_id=self.source_type_id,
                external_ref=int(ev.get("id", idx)),
                timestamp=float(timestamp),
                coords=np.array(list((x, y, z)), dtype=np.float32),
                essence_vector=np.asarray(ess, dtype=np.float32),
                confidence=float(ev.get("confidence", 0.78)),
                frame_id="ego",
                modality="audio",
                uncertainty=unc,
                name=str(ev.get("label", f"sound_{idx}")),
            ))
        return pulses
