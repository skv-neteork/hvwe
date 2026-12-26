"""HVWE v0.3.0 — Lightweight Right-Hemisphere 3D Cognitive Coprocessor."""

__version__ = "0.3.0"

from .contracts import SensoryPulse, PolarUncertainty, BaseAdapter
from .bayes_laws import HypothesisEvidence
from .callosum import CallosumBus, P0_AUTONOMOUS, P1_INTERRUPT, P2_MANDATORY, P3_DESIRABLE
from .sdk import RightHemisphere

__all__ = [
    "__version__",
    "RightHemisphere",
    "SensoryPulse",
    "PolarUncertainty",
    "BaseAdapter",
    "HypothesisEvidence",
    "CallosumBus",
    "P0_AUTONOMOUS",
    "P1_INTERRUPT",
    "P2_MANDATORY",
    "P3_DESIRABLE",
]

from .experimental.neural_field import NeuralField

from .eyes import run_video, UnifiedEyes, UnifiedEyesConfig, FramePacket, Detection3D

from .mental_workspace import MentalWorkspace

from .anomaly_gate import PersistenceGate, FamiliarSceneMonitor, build_llm_delta
from .property_memory import PropertyMemory, INNATE_AXES
