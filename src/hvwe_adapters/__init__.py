"""Pluggable sensory adapters for HVWE v7.7.0a12b (text, audio, vision, cortex, MCP)."""
from .lexicon_store import LexiconStore, ExternalMemoryHook
from .scene_reporter import SceneReporter, EpisodeNarrator, describe_rgb, clean_concept_label, extract_wb_object_rgb
from .command_router import CommandRouter
from .text_bridge import HVWETextBridge
from .audio_adapter import AudioAdapter
from .mcp_server import HVWEMCPServer
from .habit_compiler import HabitCompiler, AXIS_MAP
from .cortex_knowledge import CortexAgentLoop, QwenColabBackend, HeuristicCortexBackend

__all__ = [
    "HVWETextBridge", "LexiconStore", "SceneReporter", "CommandRouter",
    "ExternalMemoryHook", "EpisodeNarrator",
    "describe_rgb", "clean_concept_label", "extract_wb_object_rgb",
    "AudioAdapter", "HVWEMCPServer", "HabitCompiler", "AXIS_MAP",
    "CortexAgentLoop", "QwenColabBackend", "HeuristicCortexBackend",
]
