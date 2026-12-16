"""Unified [0, 1000] GUI Action Schema for MiniMe and all Personalized GUI Baselines.

Supports all 10 canonical action primitives:
  - click(x, y)
  - long_press(x, y)
  - swipe(dir)          where dir in {"up", "down", "left", "right"}
  - type(text)
  - open_app(name)
  - back()
  - home()
  - wait()
  - finish()
  - ask_user(question)

Works seamlessly with Pydantic v2 when installed (on GPU server) and provides
identical strict schema validation + JSON Schema export in pure Python stdlib
so unit tests and lightweight tooling run anywhere with zero external deps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, ClassVar

try:
    from pydantic import BaseModel as _PydanticBaseModel  # type: ignore
    from pydantic import ConfigDict as _ConfigDict  # type: ignore
    from pydantic import ValidationError as _PydanticValidationError  # type: ignore
    from pydantic import model_validator as _model_validator  # type: ignore

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - exercised on minimal Python environments
    HAS_PYDANTIC = False
    _PydanticBaseModel = object
    _ConfigDict = None
    _PydanticValidationError = ValueError
    _model_validator = None


COORD_MIN: int = 0
COORD_MAX: int = 1000


class ActionValidationError(ValueError):
    """Raised when an action dictionary, JSON payload, or string violates the MiniMe schema."""


class ActionType(str, Enum):
    """Canonical unified GUI action primitives."""

    CLICK = "click"
    LONG_PRESS = "long_press"
    SWIPE = "swipe"
    TYPE = "type"
    OPEN_APP = "open_app"
    BACK = "back"
    HOME = "home"
    WAIT = "wait"
    FINISH = "finish"
    ASK_USER = "ask_user"


class SwipeDirection(str, Enum):
    """Allowed swipe directions."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class RouterDecision(str, Enum):
    """C5 Evidence Router tri-state decisions."""

    INFER = "infer"  # User preference supported by historical habit episodes -> C1+C3 weights
    SLOT = "slot"    # Explicit user fact present in C4 FactSlotStore -> inject <=256 tok slots
    ASK = "ask"      # Neither episodic habit nor fact slot supports preference -> ask_user


_ALLOWED_FIELDS_BY_ACTION: dict[str, set[str]] = {
    ActionType.CLICK.value: {"action_type", "x", "y"},
    ActionType.LONG_PRESS.value: {"action_type", "x", "y"},
    ActionType.SWIPE.value: {"action_type", "direction"},
    ActionType.TYPE.value: {"action_type", "text"},
    ActionType.OPEN_APP.value: {"action_type", "app_name"},
    ActionType.BACK.value: {"action_type"},
    ActionType.HOME.value: {"action_type"},
    ActionType.WAIT.value: {"action_type"},
    ActionType.FINISH.value: {"action_type"},
    ActionType.ASK_USER.value: {"action_type", "question"},
}

_VALID_ACTION_TYPES: frozenset[str] = frozenset(_ALLOWED_FIELDS_BY_ACTION.keys())
_VALID_DIRECTIONS: frozenset[str] = frozenset(d.value for d in SwipeDirection)


def normalize_coord(value: float | int, screen_extent: float | int | None = None, clamp: bool = True) -> int:
    """Normalize a raw pixel coordinate (or [0, 1] float) into integer [0, 1000]."""
    if screen_extent is not None:
        if screen_extent <= 0:
            raise ActionValidationError(f"screen_extent must be > 0, got {screen_extent}")
        scaled = round((float(value) / float(screen_extent)) * COORD_MAX)
    elif isinstance(value, float) and 0.0 <= value <= 1.0:
        scaled = round(value * COORD_MAX)
    else:
        scaled = round(float(value))

    if clamp:
        return max(COORD_MIN, min(COORD_MAX, int(scaled)))
    if not (COORD_MIN <= scaled <= COORD_MAX):
        raise ActionValidationError(f"Coordinate {scaled} outside [{COORD_MIN}, {COORD_MAX}]")
    return int(scaled)


def _validate_strict_int_coord(name: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ActionValidationError(
            f"Field '{name}' must be an integer in [{COORD_MIN}, {COORD_MAX}], got {val!r} ({type(val).__name__})"
        )
    if not (COORD_MIN <= val <= COORD_MAX):
        raise ActionValidationError(
            f"Field '{name}'={val} out of bounds [{COORD_MIN}, {COORD_MAX}]"
        )
    return val


def _validate_non_empty_str(name: str, val: Any) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ActionValidationError(f"Field '{name}' must be a non-empty string, got {val!r}")
    return val


def validate_action_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a raw action dictionary strictly."""
    if not isinstance(raw, dict):
        raise ActionValidationError(f"Action payload must be a JSON object/dict, got {type(raw).__name__}")

    # Normalize common alias keys only if explicit canonical keys aren't duplicated
    data = dict(raw)
    if "action" in data and "action_type" not in data:
        data["action_type"] = data.pop("action")
    if "dir" in data and "direction" not in data:
        data["direction"] = data.pop("dir")
    if "name" in data and "app_name" not in data and data.get("action_type") == ActionType.OPEN_APP.value:
        data["app_name"] = data.pop("name")

    action_type = data.get("action_type")
    if isinstance(action_type, ActionType):
        action_type = action_type.value
    if not isinstance(action_type, str) or action_type not in _VALID_ACTION_TYPES:
        raise ActionValidationError(
            f"Invalid action_type {action_type!r}; expected one of {sorted(_VALID_ACTION_TYPES)}"
        )

    # Strip None-valued optional fields before checking extraneous keys
    present = {k: v for k, v in data.items() if v is not None}
    present["action_type"] = action_type
    allowed = _ALLOWED_FIELDS_BY_ACTION[action_type]
    extra_keys = set(present.keys()) - allowed
    if extra_keys:
        raise ActionValidationError(
            f"Extraneous fields {sorted(extra_keys)} for action_type='{action_type}'; allowed={sorted(allowed)}"
        )

    canonical: dict[str, Any] = {"action_type": action_type}

    if action_type in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
        if "x" not in present or "y" not in present:
            raise ActionValidationError(f"'{action_type}' requires integer 'x' and 'y' coordinates")
        canonical["x"] = _validate_strict_int_coord("x", present["x"])
        canonical["y"] = _validate_strict_int_coord("y", present["y"])
    elif action_type == ActionType.SWIPE.value:
        direction = present.get("direction")
        if isinstance(direction, SwipeDirection):
            direction = direction.value
        if not isinstance(direction, str) or direction not in _VALID_DIRECTIONS:
            raise ActionValidationError(
                f"'swipe' requires direction in {sorted(_VALID_DIRECTIONS)}, got {direction!r}"
            )
        canonical["direction"] = direction
    elif action_type == ActionType.TYPE.value:
        canonical["text"] = _validate_non_empty_str("text", present.get("text"))
    elif action_type == ActionType.OPEN_APP.value:
        canonical["app_name"] = _validate_non_empty_str("app_name", present.get("app_name"))
    elif action_type == ActionType.ASK_USER.value:
        canonical["question"] = _validate_non_empty_str("question", present.get("question"))

    return canonical


def build_action_json_schema(allow_ask_user: bool = True) -> dict[str, Any]:
    """Return strict JSON Schema (Draft 2020-12 / OpenAPI compatible) for constrained decoding."""
    coord_prop = {"type": "integer", "minimum": COORD_MIN, "maximum": COORD_MAX}
    variants: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["click"]},
                "x": coord_prop,
                "y": coord_prop,
            },
            "required": ["action_type", "x", "y"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["long_press"]},
                "x": coord_prop,
                "y": coord_prop,
            },
            "required": ["action_type", "x", "y"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["swipe"]},
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            },
            "required": ["action_type", "direction"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["type"]},
                "text": {"type": "string", "minLength": 1},
            },
            "required": ["action_type", "text"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["open_app"]},
                "app_name": {"type": "string", "minLength": 1},
            },
            "required": ["action_type", "app_name"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action_type": {"type": "string", "enum": ["back"]}},
            "required": ["action_type"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action_type": {"type": "string", "enum": ["home"]}},
            "required": ["action_type"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action_type": {"type": "string", "enum": ["wait"]}},
            "required": ["action_type"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"action_type": {"type": "string", "enum": ["finish"]}},
            "required": ["action_type"],
            "additionalProperties": False,
        },
    ]
    if allow_ask_user:
        variants.append(
            {
                "type": "object",
                "properties": {
                    "action_type": {"type": "string", "enum": ["ask_user"]},
                    "question": {"type": "string", "minLength": 1},
                },
                "required": ["action_type", "question"],
                "additionalProperties": False,
            }
        )
    return {
        "title": "GUIAction",
        "type": "object",
        "oneOf": variants,
    }


@dataclass(frozen=True)
class GUIAction:
    """Unified GUI action value object with strict [0, 1000] validation and Pydantic-compatible API."""

    action_type: str
    x: int | None = None
    y: int | None = None
    direction: str | None = None
    text: str | None = None
    app_name: str | None = None
    question: str | None = None

    _COMPACT_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"^\s*(?P<name>[a-z_]+)\s*\((?P<args>.*)\)\s*$", re.DOTALL
    )

    def __post_init__(self) -> None:
        raw: dict[str, Any] = {
            "action_type": self.action_type,
            "x": self.x,
            "y": self.y,
            "direction": self.direction,
            "text": self.text,
            "app_name": self.app_name,
            "question": self.question,
        }
        canonical = validate_action_payload(raw)
        object.__setattr__(self, "action_type", canonical["action_type"])
        object.__setattr__(self, "x", canonical.get("x"))
        object.__setattr__(self, "y", canonical.get("y"))
        object.__setattr__(self, "direction", canonical.get("direction"))
        object.__setattr__(self, "text", canonical.get("text"))
        object.__setattr__(self, "app_name", canonical.get("app_name"))
        object.__setattr__(self, "question", canonical.get("question"))

        # Optional secondary validation via Pydantic v2 when installed
        if HAS_PYDANTIC and _PydanticActionValidator is not None:
            try:
                _PydanticActionValidator.model_validate(canonical)
            except Exception as exc:  # pragma: no cover
                raise ActionValidationError(str(exc)) from exc

    # --- Factory convenience constructors ---
    @classmethod
    def click(cls, x: int, y: int) -> GUIAction:
        return cls(action_type=ActionType.CLICK.value, x=x, y=y)

    @classmethod
    def long_press(cls, x: int, y: int) -> GUIAction:
        return cls(action_type=ActionType.LONG_PRESS.value, x=x, y=y)

    @classmethod
    def swipe(cls, direction: str | SwipeDirection) -> GUIAction:
        d = direction.value if isinstance(direction, SwipeDirection) else direction
        return cls(action_type=ActionType.SWIPE.value, direction=d)

    @classmethod
    def type_text(cls, text: str) -> GUIAction:
        return cls(action_type=ActionType.TYPE.value, text=text)

    @classmethod
    def open_app(cls, app_name: str) -> GUIAction:
        return cls(action_type=ActionType.OPEN_APP.value, app_name=app_name)

    @classmethod
    def back(cls) -> GUIAction:
        return cls(action_type=ActionType.BACK.value)

    @classmethod
    def home(cls) -> GUIAction:
        return cls(action_type=ActionType.HOME.value)

    @classmethod
    def wait(cls) -> GUIAction:
        return cls(action_type=ActionType.WAIT.value)

    @classmethod
    def finish(cls) -> GUIAction:
        return cls(action_type=ActionType.FINISH.value)

    @classmethod
    def ask_user(cls, question: str) -> GUIAction:
        return cls(action_type=ActionType.ASK_USER.value, question=question)

    # --- Serialization & Deserialization ---
    def to_dict(self) -> dict[str, Any]:
        """Return minimal canonical dict containing only active fields for this action_type."""
        out: dict[str, Any] = {"action_type": self.action_type}
        if self.x is not None:
            out["x"] = self.x
        if self.y is not None:
            out["y"] = self.y
        if self.direction is not None:
            out["direction"] = self.direction
        if self.text is not None:
            out["text"] = self.text
        if self.app_name is not None:
            out["app_name"] = self.app_name
        if self.question is not None:
            out["question"] = self.question
        return out

    def to_json(self, ensure_ascii: bool = False) -> str:
        """Serialize to a strict single-line JSON string (used as training target & constrained output)."""
        serialized = json.dumps(self.to_dict(), ensure_ascii=ensure_ascii, separators=(",", ":"))
        if "\n" in serialized or "\r" in serialized:
            raise ActionValidationError("Serialized JSON unexpectedly contained a raw newline")
        return serialized

    def to_compact_str(self) -> str:
        """Format as compact human/history representation, e.g. `click(512, 340)` for 2-step action history."""
        at = self.action_type
        if at in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
            return f"{at}({self.x}, {self.y})"
        if at == ActionType.SWIPE.value:
            return f"swipe({json.dumps(self.direction, ensure_ascii=False)})"
        if at == ActionType.TYPE.value:
            return f"type({json.dumps(self.text, ensure_ascii=False)})"
        if at == ActionType.OPEN_APP.value:
            return f"open_app({json.dumps(self.app_name, ensure_ascii=False)})"
        if at == ActionType.ASK_USER.value:
            return f"ask_user({json.dumps(self.question, ensure_ascii=False)})"
        return f"{at}()"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GUIAction:
        canonical = validate_action_payload(data)
        return cls(**canonical)

    @classmethod
    def from_json(cls, raw_json: str, strict_single_line: bool = True) -> GUIAction:
        if not isinstance(raw_json, str) or not raw_json.strip():
            raise ActionValidationError("Empty or non-string JSON action")
        stripped = raw_json.strip()
        if strict_single_line and ("\n" in stripped or "\r" in stripped):
            raise ActionValidationError("GUIAction JSON output must be a single line")
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ActionValidationError(f"Malformed JSON action: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ActionValidationError("Top-level JSON value must be an object")
        # Detect non-integer numeric coordinates like 10.5 before Python coercion
        for coord_key in ("x", "y"):
            if coord_key in parsed and not isinstance(parsed[coord_key], int):
                raise ActionValidationError(f"Coordinate '{coord_key}' must be an integer")
        return cls.from_dict(parsed)

    @classmethod
    def from_compact_str(cls, compact: str) -> GUIAction:
        """Parse compact DSL strings such as `click(500, 320)`, `swipe("up")`, `back()`."""
        if not isinstance(compact, str):
            raise ActionValidationError("Compact action must be a string")
        m = cls._COMPACT_RE.match(compact)
        if not m:
            raise ActionValidationError(f"Cannot parse compact action string: {compact!r}")
        name = m.group("name")
        args_str = m.group("args").strip()

        if name in (ActionType.BACK.value, ActionType.HOME.value, ActionType.WAIT.value, ActionType.FINISH.value):
            if args_str:
                raise ActionValidationError(f"Action '{name}()' takes no arguments, got {args_str!r}")
            return cls(action_type=name)

        if name in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
            parts = [p.strip() for p in args_str.split(",")]
            if len(parts) != 2:
                raise ActionValidationError(f"Action '{name}' expects 2 integer args, got {args_str!r}")
            try:
                x_val = int(parts[0])
                y_val = int(parts[1])
                if str(x_val) != parts[0] or str(y_val) != parts[1]:
                    raise ValueError
            except ValueError as exc:
                raise ActionValidationError(f"Coordinates in {compact!r} must be integers") from exc
            return cls(action_type=name, x=x_val, y=y_val)

        # Single string argument actions: swipe, type, open_app, ask_user
        unquoted = _parse_single_string_arg(args_str)
        if name == ActionType.SWIPE.value:
            return cls(action_type=name, direction=unquoted)
        if name == ActionType.TYPE.value:
            return cls(action_type=name, text=unquoted)
        if name == ActionType.OPEN_APP.value:
            return cls(action_type=name, app_name=unquoted)
        if name == ActionType.ASK_USER.value:
            return cls(action_type=name, question=unquoted)

        raise ActionValidationError(f"Unknown compact action name: {name!r}")

    # --- Pydantic v2 compatibility surface ---
    @classmethod
    def model_validate(cls, obj: Any) -> GUIAction:
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls.from_dict(obj)
        raise ActionValidationError(f"Unsupported object for model_validate: {type(obj).__name__}")

    @classmethod
    def model_validate_json(cls, json_data: str) -> GUIAction:
        return cls.from_json(json_data)

    def model_dump(self) -> dict[str, Any]:
        return self.to_dict()

    def model_dump_json(self) -> str:
        return self.to_json()

    @classmethod
    def model_json_schema(cls, allow_ask_user: bool = True) -> dict[str, Any]:
        return build_action_json_schema(allow_ask_user=allow_ask_user)


def _parse_single_string_arg(raw_arg: str) -> str:
    if not raw_arg:
        raise ActionValidationError("Missing required string argument")
    if (raw_arg.startswith('"') and raw_arg.endswith('"')) or (
        raw_arg.startswith("'") and raw_arg.endswith("'")
    ):
        if raw_arg.startswith('"'):
            try:
                val = json.loads(raw_arg)
                if isinstance(val, str):
                    return val
            except json.JSONDecodeError:
                pass
        return raw_arg[1:-1]
    return raw_arg


def parse_action(raw: str | dict[str, Any] | GUIAction) -> GUIAction:
    """Parse a `GUIAction` from a dict, single-line JSON string, or compact call string."""
    if isinstance(raw, GUIAction):
        return raw
    if isinstance(raw, dict):
        return GUIAction.from_dict(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{"):
            return GUIAction.from_json(s)
        return GUIAction.from_compact_str(s)
    raise ActionValidationError(f"Cannot parse action from {type(raw).__name__}")


if HAS_PYDANTIC:

    class _PydanticActionValidator(_PydanticBaseModel):  # type: ignore[misc]
        model_config = _ConfigDict(extra="forbid", strict=True)
        action_type: str
        x: int | None = None
        y: int | None = None
        direction: str | None = None
        text: str | None = None
        app_name: str | None = None
        question: str | None = None

        @_model_validator(mode="after")
        def _check(self) -> _PydanticActionValidator:
            validate_action_payload(self.model_dump(exclude_none=True))
            return self

else:
    _PydanticActionValidator = None
