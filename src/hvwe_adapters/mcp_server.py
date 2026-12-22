"""
MCP-сервер HVWE (JSON-RPC 2.0 поверх stdio, только стандартная библиотека).

Запуск: python -m hvwe_adapters.mcp_server

Что гарантирует сервер:
* любой мусор на входе (битый JSON, не-словарь, неверные типы) даёт JSON-RPC ошибку,
  а не падение процесса;
* уведомления (запросы без "id") никогда не получают ответа;
* на вход наложены лимиты (число объектов/действий, длительность симуляции, размер строки),
  настраиваются переменными окружения HVWE_MCP_*;
* все ошибки и предупреждения идут в stderr (stdout занят протоколом).

Переменные окружения:
  HVWE_MCP_MAX_OBJECTS   (по умолчанию 64)   максимум объектов в сцене
  HVWE_MCP_MAX_ACTIONS   (по умолчанию 64)   максимум действий
  HVWE_MCP_MAX_DURATION  (по умолчанию 10.0) максимум duration_sec
  HVWE_MCP_MAX_LINE      (по умолчанию 1000000) максимум байт во входной строке
  HVWE_MEMORY_PATH       (по умолчанию :memory:) путь к SQLite-памяти
  HVWE_VECTOR_DIM        (по умолчанию 512)
  HVWE_LOG_LEVEL         (по умолчанию INFO)
"""
import json
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional, TextIO

from hvwe import RightHemisphere, __version__
from .text_bridge import HVWETextBridge

log = logging.getLogger("hvwe.mcp")

# Коды ошибок JSON-RPC 2.0
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL = "2024-11-05"


def _env_number(name: str, default: float, cast=float, minimum: float = 1):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return cast(default)
    try:
        val = cast(raw)
        if not math.isfinite(val) or val < minimum:
            raise ValueError("out of range")
        return val
    except (TypeError, ValueError):
        log.warning("Некорректное значение %s=%r, использую %r", name, raw, default)
        return cast(default)


# Значения по умолчанию (можно переопределить окружением или аргументами HVWEMCPServer)
MAX_OBJECTS = _env_number("HVWE_MCP_MAX_OBJECTS", 64, int)
MAX_ACTIONS = _env_number("HVWE_MCP_MAX_ACTIONS", 64, int)
MAX_DURATION_SEC = _env_number("HVWE_MCP_MAX_DURATION", 10.0, float, minimum=0.001)
MAX_LINE_BYTES = _env_number("HVWE_MCP_MAX_LINE", 1_000_000, int)
MAX_COORD = 1.0e4      # допустимый модуль координаты/скорости, м и м/с
MAX_SIZE = 1.0e3       # допустимый размер объекта, м
MAX_MASS = 1.0e7       # кг
MAX_STR = 128


class ToolArgError(ValueError):
    """Ошибка валидации аргументов инструмента -> JSON-RPC -32602."""


# ---------------------------------------------------------------- валидаторы

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _num(v: Any, field: str, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if not _is_number(v):
        raise ToolArgError(f"{field}: ожидается конечное число, получено {type(v).__name__}")
    v = float(v)
    if lo is not None and v < lo:
        raise ToolArgError(f"{field}: значение {v} меньше минимума {lo}")
    if hi is not None and v > hi:
        raise ToolArgError(f"{field}: значение {v} больше максимума {hi}")
    return v


def _int(v: Any, field: str, lo: Optional[int] = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ToolArgError(f"{field}: ожидается целое число, получено {type(v).__name__}")
    if lo is not None and v < lo:
        raise ToolArgError(f"{field}: значение {v} меньше минимума {lo}")
    return v


def _str(v: Any, field: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ToolArgError(f"{field}: ожидается непустая строка")
    if len(v) > MAX_STR:
        raise ToolArgError(f"{field}: строка длиннее {MAX_STR} символов")
    return v


def _bool(v: Any, field: str) -> bool:
    if not isinstance(v, bool):
        raise ToolArgError(f"{field}: ожидается true/false")
    return v


def _vec3(v: Any, field: str, lo: float = -MAX_COORD, hi: float = MAX_COORD) -> List[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ToolArgError(f"{field}: ожидается массив из 3 чисел")
    return [_num(x, f"{field}[{i}]", lo, hi) for i, x in enumerate(v)]


_OBJECT_KEYS = {"name", "concept", "blueprint_id", "pos", "size", "mass", "static", "on_top_of"}
_ACTION_KEYS = {"do", "target", "vel", "pos"}
_ACTION_KINDS = ("push", "move_to", "remove")


def validate_objects(objects: Any, max_objects: int) -> List[dict]:
    if not isinstance(objects, list):
        raise ToolArgError("objects: ожидается массив")
    if len(objects) > max_objects:
        raise ToolArgError(f"objects: слишком много объектов ({len(objects)} > {max_objects})")
    out, names = [], set()
    for i, spec in enumerate(objects):
        f = f"objects[{i}]"
        if not isinstance(spec, dict):
            raise ToolArgError(f"{f}: ожидается объект")
        extra = set(spec) - _OBJECT_KEYS
        if extra:
            raise ToolArgError(f"{f}: неизвестные поля {sorted(extra)}")
        name = _str(spec.get("name"), f"{f}.name")
        if name in names:
            raise ToolArgError(f"{f}.name: имя '{name}' повторяется")
        names.add(name)
        clean: Dict[str, Any] = {"name": name}
        if "concept" in spec:
            clean["concept"] = _str(spec["concept"], f"{f}.concept")
        if "blueprint_id" in spec and spec["blueprint_id"] is not None:
            clean["blueprint_id"] = _int(spec["blueprint_id"], f"{f}.blueprint_id", lo=0)
        if "pos" in spec:
            clean["pos"] = _vec3(spec["pos"], f"{f}.pos")
        if "size" in spec:
            clean["size"] = _vec3(spec["size"], f"{f}.size", lo=0.001, hi=MAX_SIZE)
        if "mass" in spec:
            clean["mass"] = _num(spec["mass"], f"{f}.mass", 0.001, MAX_MASS)
        if "static" in spec:
            clean["static"] = _bool(spec["static"], f"{f}.static")
        if "on_top_of" in spec and spec["on_top_of"] is not None:
            clean["on_top_of"] = _str(spec["on_top_of"], f"{f}.on_top_of")
        out.append(clean)
    return out


def validate_actions(actions: Any, max_actions: int) -> List[dict]:
    if not isinstance(actions, list):
        raise ToolArgError("actions: ожидается массив")
    if len(actions) > max_actions:
        raise ToolArgError(f"actions: слишком много действий ({len(actions)} > {max_actions})")
    out = []
    for i, act in enumerate(actions):
        f = f"actions[{i}]"
        if not isinstance(act, dict):
            raise ToolArgError(f"{f}: ожидается объект")
        extra = set(act) - _ACTION_KEYS
        if extra:
            raise ToolArgError(f"{f}: неизвестные поля {sorted(extra)}")
        kind = act.get("do")
        if kind not in _ACTION_KINDS:
            raise ToolArgError(f"{f}.do: допустимо одно из {list(_ACTION_KINDS)}")
        clean: Dict[str, Any] = {"do": kind, "target": _str(act.get("target"), f"{f}.target")}
        if kind == "push":
            if "vel" not in act:
                raise ToolArgError(f"{f}.vel: обязательно для push")
            clean["vel"] = _vec3(act["vel"], f"{f}.vel")
        elif kind == "move_to":
            if "pos" not in act:
                raise ToolArgError(f"{f}.pos: обязательно для move_to")
            clean["pos"] = _vec3(act["pos"], f"{f}.pos")
        out.append(clean)
    return out


def _require_args(args: dict, allowed: set, required: set, tool: str) -> None:
    missing = sorted(required - set(args))
    if missing:
        raise ToolArgError(f"{tool}: отсутствуют обязательные аргументы {missing}")
    extra = sorted(set(args) - allowed)
    if extra:
        raise ToolArgError(f"{tool}: неизвестные аргументы {extra}")


def _json_default(o: Any):
    """Сериализация numpy-значений, которые встречаются в ответах ядра."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_json_default)


def build_tools_schema(max_objects: int = MAX_OBJECTS, max_actions: int = MAX_ACTIONS,
                       max_duration: float = MAX_DURATION_SEC) -> List[dict]:
    vec3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    return [
        {
            "name": "hvwe_imagine_3d",
            "description": "Simulate a 3D physical scene in mind (gravity, collisions, lever tipping, learned material fragility) before answering.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array", "maxItems": max_objects,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"}, "concept": {"type": "string"},
                                "blueprint_id": {"type": "integer", "minimum": 0},
                                "pos": vec3, "size": vec3,
                                "mass": {"type": "number", "exclusiveMinimum": 0},
                                "static": {"type": "boolean"}, "on_top_of": {"type": "string"},
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    },
                    "actions": {
                        "type": "array", "maxItems": max_actions,
                        "items": {
                            "type": "object",
                            "properties": {
                                "do": {"type": "string", "enum": list(_ACTION_KINDS)},
                                "target": {"type": "string"}, "vel": vec3, "pos": vec3,
                            },
                            "required": ["do", "target"],
                            "additionalProperties": False,
                        },
                    },
                    "duration_sec": {"type": "number", "default": 1.0, "exclusiveMinimum": 0, "maximum": max_duration},
                },
                "required": ["objects", "actions"],
                "additionalProperties": False,
            },
        },
        {
            "name": "hvwe_get_world_and_drives",
            "description": "Inspect current 3D world state, subconscious instincts (WANT/DONT_WANT) and 250ms predictions.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "hvwe_propose_hypothesis",
            "description": "Submit a hypothesis into right-hemisphere quarantine (status=1) with TTL and SPRT verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "snapshot_id": {"type": "integer"},
                    "source_a": {"type": "string"},
                    "target_b": {"type": "string"},
                    "outcome_val": {"type": "number"},
                },
                "required": ["snapshot_id", "source_a", "target_b", "outcome_val"],
                "additionalProperties": False,
            },
        },
        {
            "name": "hvwe_filter_action",
            "description": "Check an action against survival instincts and fear VETO.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "integer"},
                    "urgency": {"type": "number", "default": 0.5, "minimum": 0, "maximum": 1},
                    "critical_override": {"type": "boolean", "default": False},
                },
                "required": ["target_id"],
                "additionalProperties": False,
            },
        },
    ]


TOOLS_SCHEMA = build_tools_schema()


def _error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class HVWEMCPServer:
    def __init__(self, memory_path: str = ":memory:", vector_dim: int = 512,
                 max_objects: Optional[int] = None, max_actions: Optional[int] = None,
                 max_duration_sec: Optional[float] = None, max_line_bytes: Optional[int] = None):
        self.max_objects = int(max_objects if max_objects is not None else MAX_OBJECTS)
        self.max_actions = int(max_actions if max_actions is not None else MAX_ACTIONS)
        self.max_duration_sec = float(max_duration_sec if max_duration_sec is not None else MAX_DURATION_SEC)
        self.max_line_bytes = int(max_line_bytes if max_line_bytes is not None else MAX_LINE_BYTES)
        self.tools_schema = build_tools_schema(self.max_objects, self.max_actions, self.max_duration_sec)
        self.brain = RightHemisphere(memory_path=memory_path, vector_dim=vector_dim)
        self.bridge = HVWETextBridge(self.brain.core, essence_dim=vector_dim)
        self.initialized = False

    # ------------------------------------------------------------ диспетчер
    def handle_request(self, req: Any) -> Optional[Dict[str, Any]]:
        """Обрабатывает один JSON-RPC запрос. Возвращает ответ или None (для уведомлений)."""
        try:
            return self._handle(req)
        except Exception:  # последний рубеж: сервер не должен падать никогда
            log.exception("Необработанная ошибка при обработке запроса")
            rid = req.get("id") if isinstance(req, dict) and self._valid_id(req.get("id")) else None
            if isinstance(req, dict) and "id" not in req:
                return None
            return _error(rid, INTERNAL_ERROR, "Internal error")

    @staticmethod
    def _valid_id(v: Any) -> bool:
        return v is None or isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))

    def _handle(self, req: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict):
            return _error(None, INVALID_REQUEST, "Invalid Request: ожидается JSON-объект (batch не поддерживается)")
        is_notification = "id" not in req
        req_id = req.get("id")
        if not self._valid_id(req_id):
            return _error(None, INVALID_REQUEST, "Invalid Request: id должен быть строкой, числом или null")
        if req.get("jsonrpc") != "2.0":
            return None if is_notification else _error(req_id, INVALID_REQUEST, 'Invalid Request: jsonrpc должен быть "2.0"')
        method = req.get("method")
        if not isinstance(method, str) or not method:
            return None if is_notification else _error(req_id, INVALID_REQUEST, "Invalid Request: method должен быть строкой")
        params = req.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None if is_notification else _error(req_id, INVALID_PARAMS, "Invalid params: params должен быть объектом")

        if is_notification:
            if method == "notifications/initialized":
                self.initialized = True
            else:
                log.debug("Игнорирую уведомление %s", method)
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion")
            proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "protocolVersion": proto,
                "serverInfo": {"name": "hvwe-right-hemisphere", "version": __version__},
                "capabilities": {"tools": {}},
            }}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.tools_schema}}
        if method == "tools/call":
            return self._tools_call(req_id, params)
        return _error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    # ------------------------------------------------------------ инструменты
    def _tools_call(self, req_id: Any, params: dict) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return _error(req_id, INVALID_PARAMS, "Invalid params: name должен быть непустой строкой")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _error(req_id, INVALID_PARAMS, "Invalid params: arguments должен быть объектом")
        if name not in {t["name"] for t in self.tools_schema}:
            return _error(req_id, INVALID_PARAMS, f"Unknown tool: {name}")
        try:
            out = self._run_tool(name, args)
            text = _dumps(out)
        except ToolArgError as exc:
            log.info("Некорректные аргументы %s: %s", name, exc)
            return _error(req_id, INVALID_PARAMS, str(exc))
        except Exception as exc:
            log.exception("Ошибка выполнения инструмента %s", name)
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "isError": True,
                "content": [{"type": "text", "text": f"Tool execution failed: {type(exc).__name__}: {exc}"}],
            }}
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}

    def _run_tool(self, name: str, args: dict) -> Any:
        if name == "hvwe_imagine_3d":
            _require_args(args, {"objects", "actions", "duration_sec"}, {"objects", "actions"}, name)
            objects = validate_objects(args["objects"], self.max_objects)
            actions = validate_actions(args["actions"], self.max_actions)
            duration = _num(args.get("duration_sec", 1.0), "duration_sec", 0.001, self.max_duration_sec)
            return self.brain.imagine(objects, actions, duration)
        if name == "hvwe_get_world_and_drives":
            _require_args(args, set(), set(), name)
            self.bridge.space_id = self.brain.current_space_id
            return {
                "snapshot": self.bridge.get_world_snapshot(space_id=self.brain.current_space_id),
                "drives": self.bridge.get_limbic_report(self.brain.ctrl.limbic, self.brain.self_id, self.brain.last_forecast),
            }
        if name == "hvwe_propose_hypothesis":
            _require_args(args, {"snapshot_id", "source_a", "target_b", "outcome_val"},
                          {"snapshot_id", "source_a", "target_b", "outcome_val"}, name)
            return self.bridge.propose_hypothesis(
                self.brain.ctrl.predictor, _int(args["snapshot_id"], "snapshot_id", lo=0),
                _str(args["source_a"], "source_a"), _str(args["target_b"], "target_b"),
                _num(args["outcome_val"], "outcome_val", -1e6, 1e6),
                current_space_id=self.brain.current_space_id,
            )
        if name == "hvwe_filter_action":
            _require_args(args, {"target_id", "urgency", "critical_override"}, {"target_id"}, name)
            return self.brain.filter_command(
                _int(args["target_id"], "target_id"),
                _num(args.get("urgency", 0.5), "urgency", 0.0, 1.0),
                _bool(args.get("critical_override", False), "critical_override"),
            )
        raise ToolArgError(f"Unknown tool: {name}")  # недостижимо: имя проверено выше

    # ------------------------------------------------------------ транспорт
    def _read_line(self, stream: TextIO) -> Optional[str]:
        """Читает строку не длиннее max_line_bytes. None = EOF; "" не возвращается для пустых строк."""
        line = stream.readline(self.max_line_bytes + 1)
        if line == "":
            return None
        if len(line) > self.max_line_bytes and not line.endswith("\n"):
            # слишком длинная строка: дочитываем остаток до перевода строки, но не копим в памяти
            while True:
                chunk = stream.readline(65536)
                if chunk == "" or chunk.endswith("\n"):
                    break
            return "\x00TOO_LONG"
        return line

    @staticmethod
    def _write(stream: TextIO, resp: Dict[str, Any]) -> None:
        stream.write(_dumps(resp) + "\n")
        stream.flush()

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        stdin = stdin if stdin is not None else sys.stdin
        stdout = stdout if stdout is not None else sys.stdout
        log.info("HVWE MCP сервер %s запущен (objects<=%d, actions<=%d, duration<=%gs)",
                 __version__, self.max_objects, self.max_actions, self.max_duration_sec)
        while True:
            try:
                line = self._read_line(stdin)
            except (OSError, ValueError, UnicodeDecodeError):
                log.exception("Ошибка чтения stdin")
                continue
            if line is None:
                break
            if line == "\x00TOO_LONG":
                self._write(stdout, _error(None, INVALID_REQUEST, f"Request too large (> {self.max_line_bytes} bytes)"))
                continue
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                self._write(stdout, _error(None, PARSE_ERROR, f"Parse error: {exc}"))
                continue
            resp = self.handle_request(req)
            if resp is None:
                continue
            try:
                self._write(stdout, resp)
            except BrokenPipeError:
                log.info("stdout закрыт, завершаюсь")
                break
        log.info("stdin закрыт, сервер остановлен")


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr, level=os.environ.get("HVWE_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = HVWEMCPServer(
        memory_path=os.environ.get("HVWE_MEMORY_PATH", ":memory:"),
        vector_dim=int(os.environ.get("HVWE_VECTOR_DIM", "512")),
    )
    try:
        server.serve_stdio()
    except KeyboardInterrupt:
        pass
    finally:
        server.brain.close()


if __name__ == "__main__":
    main()
