from typing import Optional
import numpy as np
from .lexicon_store import LexiconStore, ExternalMemoryHook
from .scene_reporter import (
    SceneReporter, EpisodeNarrator,
    describe_rgb, clean_concept_label, extract_wb_object_rgb,
)
from .command_router import CommandRouter


class HVWETextBridge:
    """
    Чистый фасад Левого полушария (v7.3.0), собранный из 3 независимых модулей:
    - lexicon (LexiconStore): словарь имён, алиасов и кросс-модальных векторов.
    - reporter (SceneReporter): read-only слепки, спортивная аналитика и отчёты для LLM.
    - router (CommandRouter): разбор текстовых команд и перевод ответов ядра.
    Сохраняет 100% обратную совместимость со всеми вызовами v5.x–v7.2.
    """

    SOURCE_TYPE_ID = LexiconStore.SOURCE_TYPE_ID
    STATE_LABELS = CommandRouter.STATE_LABELS
    CONFLICT_LABELS = CommandRouter.CONFLICT_LABELS
    ORIENT_RU = SceneReporter.ORIENT_RU

    def __init__(self, core, lexicon_path: str = ":memory:", space_id: int = 1,
                 essence_dim: int = 64, text_encoder=None):
        self.core = core
        self.lexicon = LexiconStore(
            core, lexicon_path=lexicon_path, space_id=space_id,
            essence_dim=essence_dim, text_encoder=text_encoder,
        )
        self.reporter = SceneReporter(core, self.lexicon)
        self.router = CommandRouter(core, self.lexicon)

    @property
    def space_id(self) -> int:
        return self.lexicon.space_id

    @space_id.setter
    def space_id(self, value: int):
        self.lexicon.space_id = int(value)

    @property
    def db(self):
        return self.lexicon.db

    @property
    def name_to_id(self):
        return self.lexicon.name_to_id

    @property
    def id_to_name(self):
        return self.lexicon.id_to_name

    @property
    def essence_by_name(self):
        return self.lexicon.essence_by_name

    @property
    def last_core_response(self):
        return self.router.last_core_response

    def add_alias(self, alias: str, canonical_name: str):
        return self.lexicon.add_alias(alias, canonical_name)

    def get_instance_id(self, name: str):
        return self.lexicon.get_instance_id(name)

    def get_name(self, instance_id: int) -> str:
        return self.lexicon.get_name(instance_id)

    def bind_instance(self, name: str, instance_id: int, blueprint_id: Optional[int] = None):
        return self.lexicon.bind_instance(name, instance_id, blueprint_id)

    def resolve_concept_vector(self, concept: str, cross_modal_tau: float = 0.23) -> np.ndarray:
        return self.lexicon.resolve_concept_vector(concept, cross_modal_tau=cross_modal_tau)

    def ensure_base_blueprints(self) -> bool:
        return self.router.ensure_base_blueprints()

    def create_object(self, name: str, blueprint_id: Optional[int] = None,
                      container_id: int = 0, state_code: int = 1, confidence: float = 0.99) -> dict:
        return self.router.create_object(name, blueprint_id, container_id, state_code, confidence)

    def ensure_object(self, name: str, blueprint_id: Optional[int] = None,
                      container_id: int = 0, state_code: int = 1, confidence: float = 0.99) -> dict:
        return self.router.ensure_object(name, blueprint_id, container_id, state_code, confidence)

    def seed_it_domain(self) -> str:
        return self.router.seed_it_domain()

    def chat(self, user_text: str) -> str:
        return self.router.chat(user_text)

    def get_world_snapshot(self, space_id: Optional[int] = None) -> dict:
        return self.reporter.get_world_snapshot(space_id=space_id)

    def validate_async_proposal(self, snapshot_id: int, target_ids: list,
                                ttl_ticks: int = 150, max_drift_m: float = 1.8,
                                current_space_id: Optional[int] = None) -> dict:
        return self.reporter.validate_async_proposal(
            snapshot_id, target_ids, ttl_ticks=ttl_ticks,
            max_drift_m=max_drift_m, current_space_id=current_space_id,
        )

    def propose_hypothesis(self, predictor, snapshot_id: int, source_a, target_b,
                           outcome_val: float, approaching: bool = False,
                           ttl_ticks: int = 150, max_drift_m: float = 1.8,
                           current_space_id: Optional[int] = None) -> dict:
        vec_a, id_a = self.lexicon._resolve_arg_to_vec_and_id(source_a)
        vec_b, id_b = self.lexicon._resolve_arg_to_vec_and_id(target_b)
        if vec_a is None or vec_b is None:
            return {"accepted": False, "reason": "TARGET_NOT_FOUND"}
        check_ids = [i for i in (id_a, id_b) if i is not None]
        val_res = self.validate_async_proposal(
            snapshot_id=snapshot_id, target_ids=check_ids, ttl_ticks=ttl_ticks,
            max_drift_m=max_drift_m, current_space_id=current_space_id,
        )
        if not val_res["valid"]:
            return {"accepted": False, "reason": val_res["reason"]}
        rule = predictor.learn_from_book(
            vec_a=vec_a, vec_b=vec_b, outcome_val=float(outcome_val),
            approaching=bool(approaching), tick=int(self.core.tick_counter),
        )
        return {
            "accepted": True, "rule_id": rule.id, "status": rule.status,
            "prob": round(float(rule.prob), 3), "quarantined": (rule.status < 2),
        }

    def ask_what_if(self, imagination, snapshot_id: int, actor_id: int, threat_id: int,
                    option: dict, goal_pos: list, ttl_ticks: int = 150,
                    max_drift_m: float = 1.8, current_space_id: Optional[int] = None) -> dict:
        check_ids = [i for i in (actor_id, threat_id, option.get("tool_id"), option.get("second_tool_id")) if i is not None]
        val_res = self.validate_async_proposal(
            snapshot_id=snapshot_id, target_ids=check_ids, ttl_ticks=ttl_ticks,
            max_drift_m=max_drift_m, current_space_id=current_space_id,
        )
        if not val_res["valid"]:
            return {"simulated": False, "reason": val_res["reason"]}
        sim_res = imagination.simulate_option(actor_id=actor_id, threat_id=threat_id, option=option, goal_pos=goal_pos)
        return {"simulated": True, "result": sim_res}

    def get_limbic_report(self, limbic, self_id: int, forecast: Optional[dict] = None) -> dict:
        return self.reporter.get_limbic_report(limbic, self_id, forecast=forecast)

    def format_world_digest(self, brain, max_items: int = 25) -> str:
        return self.reporter.format_world_digest(brain, max_items=max_items)

    def build_scene_json_brief(self, brain) -> dict:
        return self.reporter.build_scene_json_brief(brain)

    def build_sports_json_brief(self, brain) -> dict:
        return self.reporter.build_scene_json_brief(brain)

    @staticmethod
    def describe_rgb(rgb: np.ndarray) -> str:
        return describe_rgb(rgb)

    @staticmethod
    def clean_concept_label(raw_name: str) -> str:
        return clean_concept_label(raw_name)

    @staticmethod
    def extract_wb_object_rgb(rgb_arr: np.ndarray, x1: int, y1: int, x2: int, y2: int, is_tall: bool = False) -> tuple:
        return extract_wb_object_rgb(rgb_arr, x1, y1, x2, y2, is_tall=is_tall)

    @classmethod
    def format_spatial_brief(cls, title: str, res: dict) -> str:
        return SceneReporter.format_spatial_brief(title, res)


__all__ = [
    "HVWETextBridge", "ExternalMemoryHook", "EpisodeNarrator",
    "LexiconStore", "SceneReporter", "CommandRouter",
]
