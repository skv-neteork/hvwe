from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

P0_AUTONOMOUS = 0   # Тихий автопилот (рефлекс, L1-рутина) — в LLM не шлётся
P1_INTERRUPT  = 1   # Срочное прерывание (угроза, жёсткое VETO) — перебивает речь LLM
P2_MANDATORY  = 2   # Обязательный запрос (сломался L1 -> нужен L2/сеть, союзник в беде, голод)
P3_DESIRABLE  = 3   # Желательно / фон (любопытство, опознать новый объект в фоне)

@dataclass(slots=True)
class CallosumMessage:
    priority: int
    kind: str
    payload: Dict[str, Any]
    tick: int
    ttl_ticks: int = 150

class CallosumBus:
    """
    Мозолистое тело (шина приоритетов между Правым и Левым полушариями):
    - Разделяет власть по времени (P0 — автопилот ядра, P1 — экстренное прерывание LLM).
    - Хранит неблокирующую очередь асинхронного опознания новых объектов (чтобы ядро не тормозило).
    """
    def __init__(self, maxlen: int = 200):
        self.queues: Dict[int, deque] = {
            P1_INTERRUPT: deque(maxlen=maxlen),
            P2_MANDATORY: deque(maxlen=maxlen),
            P3_DESIRABLE: deque(maxlen=maxlen),
        }
        self.autonomous_log: deque = deque(maxlen=100)
        self.pending_id_refs: set = set()  # чтобы не дублировать фоновые запросы на один и тот же новый объект

    def emit(self, priority: int, kind: str, payload: Dict[str, Any], tick: int, ttl_ticks: int = 150):
        msg = CallosumMessage(priority=priority, kind=kind, payload=payload, tick=tick, ttl_ticks=ttl_ticks)
        if priority == P0_AUTONOMOUS:
            self.autonomous_log.append(msg)
        elif priority in self.queues:
            self.queues[priority].append(msg)

    def request_async_identify(self, iid: int, bp_id: int, tick: int, coords: List[float]):
        """Ставит новый объект в фоновую очередь опознания без остановки основного цикла."""
        if iid in self.pending_id_refs:
            return
        self.pending_id_refs.add(iid)
        self.emit(
            P3_DESIRABLE, "IDENTIFY_NEW_OBJECT",
            {"iid": iid, "blueprint_id": bp_id, "coords": coords},
            tick=tick, ttl_ticks=300,
        )

    def mark_identified(self, iid: int):
        self.pending_id_refs.discard(iid)

    def poll_for_llm(self, current_tick: int, max_priority: int = P3_DESIRABLE) -> List[CallosumMessage]:
        """Забирает актуальные (не протухшие по TTL) сообщения в порядке строгого приоритета P1 -> P2 -> P3."""
        out: List[CallosumMessage] = []
        for prio in (P1_INTERRUPT, P2_MANDATORY, P3_DESIRABLE):
            if prio > max_priority:
                continue
            q = self.queues[prio]
            while q:
                msg = q.popleft()
                if (current_tick - msg.tick) <= msg.ttl_ticks:
                    out.append(msg)
        return out

    def pop_by_kind(self, kind: str, current_tick: int) -> List[CallosumMessage]:
        matched: List[CallosumMessage] = []
        for prio in (P1_INTERRUPT, P2_MANDATORY, P3_DESIRABLE):
            q = self.queues[prio]
            kept = deque(maxlen=q.maxlen)
            while q:
                msg = q.popleft()
                if (current_tick - msg.tick) > msg.ttl_ticks:
                    continue
                if msg.kind == kind:
                    matched.append(msg)
                else:
                    kept.append(msg)
            self.queues[prio] = kept
        return matched

    def has_interrupt(self) -> bool:
        return len(self.queues[P1_INTERRUPT]) > 0
