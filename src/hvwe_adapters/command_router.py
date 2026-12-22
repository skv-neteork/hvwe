from typing import Optional
import re
import numpy as np

import logging as _logging
_log = _logging.getLogger(__name__)


class CommandRouter:
    """
    Модуль 3 декомпозиции TextBridge:
    Разбор интерактивных текстовых команд (IT-домен и базовое управление объектами)
    и перевод числовых ответов ядра обратно в читаемый текст.
    """

    STATE_LABELS = {
        0: "упал / выключен / повреждён",
        1: "работает / активен",
        2: "деградирован",
    }

    CONFLICT_LABELS = {
        1: "конфликт контейнера",
        2: "запрещённое состояние / взаимоисключающий переход",
        3: "нарушение закона сохранения массы",
        4: "неизвестный класс / создан чертёж-кандидат",
        5: "конфликт пространства / несовпадение space_id",
        6: "устаревший импульс",
        7: "слабый сигнал отклонён плотным фактом",
        8: "разрыв зависимости",
    }

    DOWN_KEYWORDS = [
        "упал", "упала", "упало", "отключился", "отключилась", "отключилось",
        "сломался", "сломалась", "сломалось", "не работает", "авария",
        "остановлен", "остановлена", "остановлено",
    ]
    UP_KEYWORDS = [
        "работает", "поднялся", "поднялась", "поднялось", "включился", "включилась",
        "включилось", "включен", "включена", "включено", "жив", "жива", "живо",
        "восстановлен", "восстановлена", "восстановлено",
    ]
    DEGRADE_KEYWORDS = ["деградир", "деградац", "тормоз", "медленн", "лагает", "тупит"]
    DESTROY_KEYWORDS = ["уничтожить", "разрушить", "сжечь", "удалить", "демонтировать"]

    def __init__(self, core, lexicon):
        self.core = core
        self.lexicon = lexicon
        self.last_core_response = None

    def make_pulse(self, name: str, container_id: int, state_code: Optional[int] = None,
                   confidence: float = 0.99, blueprint_id: Optional[int] = None,
                   destroy: bool = False) -> dict:
        name = self.lexicon._norm(name)
        if blueprint_id is None and name in self.lexicon.name_to_id:
            inst = self.core.instances.get(self.lexicon.name_to_id[name])
            if inst is not None:
                blueprint_id = inst.blueprint_id

        external_ref = self.lexicon._get_or_create_ref(name, blueprint_id)
        essence = self.lexicon._get_or_create_essence(name, blueprint_id, external_ref)
        self.lexicon.timestamp += 1
        self.lexicon.pulse_seq += 1

        local_coords = [0.0, 0.0, 0.0]
        if name in self.lexicon.name_to_id:
            inst = self.core.instances.get(self.lexicon.name_to_id[name])
            if inst is not None:
                local_coords = inst.coords.tolist()

        pulse = {
            "pulse_id": self.lexicon.pulse_seq,
            "timestamp": self.lexicon.timestamp,
            "source_type_id": self.lexicon.SOURCE_TYPE_ID,
            "external_ref": external_ref,
            "confidence": confidence,
            "space_id": self.lexicon.space_id,
            "container_id": int(container_id),
            "essence_vector": essence.tolist(),
            "local_coords": local_coords,
        }
        if state_code is not None:
            pulse["state_code"] = int(state_code)
        if blueprint_id is not None:
            pulse["blueprint_id"] = int(blueprint_id)
        if destroy:
            pulse["destroy"] = True
        return pulse

    def ensure_base_blueprints(self) -> bool:
        try:
            from hvwe.core import Blueprint as BlueprintClass
        except Exception:
            _log.warning("Не удалось импортировать Blueprint", exc_info=True)
            return False
        eye = np.eye(4, self.lexicon.essence_dim, dtype=np.float32)
        for bp_id, mass in ((1, 100.0), (2, 10.0), (3, 1.0)):
            if bp_id not in self.core.blueprints:
                self.core.register_blueprint(BlueprintClass(
                    id=bp_id, space_id=self.lexicon.space_id, essence_anchor=eye[bp_id],
                    mass_default=mass, evidence=100.0, state_matrix=eye,
                    transition_rules={0: {1}, 1: {0, 2}, 2: {0, 1}},
                    excl_groups={0: 1, 1: 1, 2: 1},
                ))
        return True

    def create_object(self, name: str, blueprint_id: Optional[int] = None,
                      container_id: int = 0, state_code: int = 1, confidence: float = 0.99) -> dict:
        name = self.lexicon._norm(name)
        pulse = self.make_pulse(name, container_id, state_code, confidence, blueprint_id)
        res = self.core.commit([pulse])
        self.last_core_response = res
        if res.get("created"):
            inst_id = res["created"][0]["instance_id"]
            if inst_id not in self.lexicon.id_to_name:
                self.lexicon.bind_instance(name, inst_id, blueprint_id)
        return res

    def ensure_object(self, name: str, blueprint_id: Optional[int] = None,
                      container_id: int = 0, state_code: int = 1, confidence: float = 0.99) -> dict:
        iid = self.lexicon.get_instance_id(name)
        if iid is not None:
            return {"created": [], "changed": [], "destroyed": [], "conflicts": [], "focus_window": [], "instance_id": iid}
        res = self.create_object(name, blueprint_id, container_id, state_code, confidence)
        res["instance_id"] = self.lexicon.get_instance_id(name)
        return res

    def seed_it_domain(self) -> str:
        self.ensure_base_blueprints()
        self.ensure_object("VPS", blueprint_id=1, container_id=0, state_code=1)
        vps_id = self.lexicon.get_instance_id("VPS") or 0
        self.ensure_object("router_unit", blueprint_id=2, container_id=vps_id, state_code=1)
        sb_id = self.lexicon.get_instance_id("router_unit") or 0
        self.ensure_object("порт 17891", blueprint_id=3, container_id=sb_id, state_code=1)
        self.ensure_object("агент agy", blueprint_id=2, container_id=vps_id, state_code=1)
        for al, cn in (("порта 17891", "порт 17891"), ("порту 17891", "порт 17891"),
                       ("агента agy", "агент agy"), ("агенту agy", "агент agy")):
            self.lexicon.add_alias(al, cn)
        dep_id = self.lexicon.get_instance_id("агент agy")
        cause_id = self.lexicon.get_instance_id("порт 17891")
        if dep_id is not None and cause_id is not None:
            self.core.add_dependency(dependent_id=dep_id, dependency_id=cause_id, required_states={1})
        return "IT-домен готов: VPS, router_unit, порт 17891, агент agy."

    def _guess_blueprint(self, name: str) -> Optional[int]:
        name = self.lexicon._norm(name)
        if any(k in name for k in ("порт", "port")):
            return 3
        if any(k in name for k in ("сервер", "vps")):
            return 1
        if any(k in name for k in ("сервис", "прокси", "агент", "клиент", "процесс", "коробка", "приложение")):
            return 2
        return None

    def _extract_state(self, text: str) -> Optional[int]:
        if any(k in text for k in self.DOWN_KEYWORDS):
            return 0
        if any(k in text for k in self.UP_KEYWORDS):
            return 1
        if any(k in text for k in self.DEGRADE_KEYWORDS):
            return 2
        return None

    def _is_rumor(self, text: str) -> bool:
        return any(m in text for m in ("слух", "возможно", "кажется", "говорят", "подозрение", "не уверен", "неуверен"))

    def _state_label(self, state_code: int) -> str:
        return self.STATE_LABELS.get(state_code, f"состояние {state_code}")

    def _conflict_line(self, c: dict) -> str:
        code, inst_id = c.get("code"), c.get("instance_id")
        name = self.lexicon.get_name(inst_id) if inst_id is not None else None
        if code == 1:
            cid = c.get("container_id")
            cname = self.lexicon.get_name(cid) if cid is not None else "другой контейнер"
            return f"Конфликт контейнера: {name or 'объект'} нельзя переместить в {cname}."
        if code == 4:
            return f"Неизвестный класс: создан чертёж-кандидат #{c.get('blueprint_id')}."
        if code == 8:
            cause_id = c.get("cause")
            cause_name = self.lexicon.get_name(cause_id) if cause_id is not None else "причина"
            return f"Разрыв зависимости: {name} требует {cause_name} в допустимом состоянии."
        lbl = self.CONFLICT_LABELS.get(code, "неизвестный конфликт")
        return f"{lbl.capitalize()}: {name or 'объект'}."

    def translate(self, res: dict, action_note: Optional[str] = None) -> str:
        lines = [action_note] if action_note else []
        for c in res.get("created", []):
            lines.append(f"Создан: {self.lexicon.get_name(c.get('instance_id'))} [{self._state_label(c.get('state'))}]")
        for ch in res.get("changed", []):
            lines.append(f"{self.lexicon.get_name(ch.get('instance_id'))}: {self._state_label(ch.get('old_state'))} -> {self._state_label(ch.get('new_state'))}")
        for iid in res.get("destroyed", []):
            lines.append(f"Разрушен: {self.lexicon.get_name(iid)}")
        for c in res.get("conflicts", []):
            lines.append(self._conflict_line(c))
        if not (res.get("created") or res.get("changed") or res.get("destroyed") or res.get("conflicts")):
            lines.append("Без изменений.")
        focus = res.get("focus_window", [])
        if (res.get("created") or res.get("changed") or res.get("destroyed")) and focus:
            lines.append("В фокусе внимания: " + ", ".join(self.lexicon.get_name(i) for i in focus[:5]))
        return "\n".join(lines)

    def _handle_create(self, text: str) -> str:
        m = re.search(r"создать\s+(.+?)\s+в\s+(.+)$", text)
        if m:
            obj_name, container_name = m.group(1).strip(), m.group(2).strip()
        else:
            m = re.search(r"создать\s+(.+)$", text)
            if not m:
                return "Не понял, что создать. Попробуй: создать порт 8080 в router_unit."
            obj_name, container_name = m.group(1).strip(), None
        obj_name = self.lexicon._norm(obj_name)
        if not obj_name:
            return "Не понял имя создаваемого объекта."
        container_id = 0
        if container_name:
            cname = self.lexicon._norm(container_name)
            found = self.lexicon._find_best_known_name(cname)
            if found is None:
                return f"Контейнер «{cname}» мне неизвестен. Сначала создай его."
            container_id = self.lexicon.get_instance_id(found) or 0
        existing_id = self.lexicon.get_instance_id(obj_name)
        if existing_id is not None:
            st = self.core.instances[existing_id].state_code
            return f"Объект «{obj_name}» уже существует и сейчас: {self._state_label(st)}."
        res = self.create_object(obj_name, self._guess_blueprint(obj_name), container_id, 1, 0.99)
        return self.translate(res, action_note=f"Создание объекта: {obj_name}")

    def _handle_dependency(self, text: str) -> str:
        left, right = text.split("зависит от", 1)
        dep_name = self.lexicon._find_best_known_name(left)
        cause_name = self.lexicon._find_best_known_name(right)
        if dep_name is None or cause_name is None:
            return "Для зависимости нужны известные объекты."
        dep_id, cause_id = self.lexicon.get_instance_id(dep_name), self.lexicon.get_instance_id(cause_name)
        if dep_id is None or cause_id is None:
            return "Один из объектов зависимости ещё не создан."
        self.core.add_dependency(dependent_id=dep_id, dependency_id=cause_id, required_states={1})
        return f"Зависимость добавлена: {dep_name} зависит от {cause_name}."

    def _handle_state(self, text: str, state_code: int) -> str:
        name = self.lexicon._find_best_known_name(text)
        if name is None:
            return "Не знаю объект в этой фразе."
        inst_id = self.lexicon.get_instance_id(name)
        if inst_id is None:
            return f"Объект «{name}» ещё не создан."
        inst = self.core.instances.get(inst_id)
        cid = inst.parent_id if inst is not None else 0
        conf = 0.25 if self._is_rumor(text) else 0.99
        res = self.core.commit([self.make_pulse(name, cid, state_code, conf)])
        self.last_core_response = res
        note = f"Обновление состояния: {name}" + (" (слух / низкая уверенность)" if conf < 0.70 else "")
        return self.translate(res, action_note=note)

    def _handle_destroy(self, text: str) -> str:
        name = self.lexicon._find_best_known_name(text)
        if name is None:
            return "Не знаю, что именно разрушить."
        inst_id = self.lexicon.get_instance_id(name)
        if inst_id is None:
            return f"Объект «{name}» ещё не создан."
        inst = self.core.instances.get(inst_id)
        cid = inst.parent_id if inst is not None else 0
        res = self.core.commit([self.make_pulse(name, cid, None, 0.99, destroy=True)])
        self.last_core_response = res
        ans = self.translate(res, action_note=f"Разрушение объекта: {name}")
        if inst_id in res.get("destroyed", []):
            self.lexicon._unbind_instance(name, inst_id)
        return ans

    def chat(self, user_text: str) -> str:
        text = self.lexicon._norm(user_text)
        if not text:
            return "Пустой запрос."
        if any(k in text for k in ("помощь", "помоги", "что ты умеешь", "help")):
            return "Я понимаю команды: создать ..., <объект> упал/работает, <A> зависит от <B>, уничтожить ..."
        if "зависит от" in text:
            return self._handle_dependency(text)
        if "создать" in text:
            return self._handle_create(text)
        if any(k in text for k in self.DESTROY_KEYWORDS):
            return self._handle_destroy(text)
        sc = self._extract_state(text)
        if sc is not None:
            return self._handle_state(text, sc)
        return "Не понял команду."
