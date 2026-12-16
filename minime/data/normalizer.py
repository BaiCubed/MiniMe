"""Action & Coordinate Normalizer across GUI Benchmarks (`minime.data.normalizer`).

Normalizes raw actions from:
  1. `ACL26-PersonalAlign` (`AndroidIntent`) & `FingerTip-20K` DSL strings / `action.jsonl` dicts
     (including malformed markdown JSON annotations such as user 43 in `personal_execution.json`)
  2. `AndroidControl` (`smolagents/android-control` / Google Research action dicts)
  3. Qwen3-VL / UI-TARS / OpenAI tool-call outputs (`[0, 999]` or `[0, 1000]` or pixel coordinates)
into `minime.agent.schema.GUIAction` (`[0, 1000]` integer coordinate space), and provides
reverse conversion back to `AndroidIntent` / `FingerTip` canonical DSL strings.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct
from typing import Any

from minime.agent.schema import (
    COORD_MAX,
    COORD_MIN,
    ActionType,
    ActionValidationError,
    GUIAction,
    SwipeDirection,
    normalize_coord,
    parse_action,
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_COORD_PAIR_RE = re.compile(r"coordinates\s*=\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
_BOX_PAIR_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
_SINGLE_QUOTED_KW_RE = {
    "app_name": re.compile(r"app_name\s*=\s*(['\"])(.*?)\1", re.DOTALL),
    "text": re.compile(r"text\s*=\s*(['\"])(.*?)\1", re.DOTALL),
    "content": re.compile(r"content\s*=\s*(['\"])(.*?)\1", re.DOTALL),
    "direction": re.compile(r"direction\s*=\s*(['\"])(.*?)\1", re.DOTALL),
    "question": re.compile(r"question\s*=\s*(['\"])(.*?)\1", re.DOTALL),
}


def fast_read_image_size(
    image_path: str | Path | None,
    default_size: tuple[int, int] = (1080, 2400),
) -> tuple[int, int]:
    """Read `(width, height)` from PNG/JPEG file headers in pure Python stdlib without decoding pixels.

    Falls back to PIL if installed and needed, or `default_size` when the image is absent locally.
    """
    if not image_path:
        return default_size
    p = Path(image_path)
    if not p.is_file():
        return default_size

    try:
        with p.open("rb") as f:
            head = f.read(32)
            if len(head) < 24:
                return default_size

            # PNG signature: 89 50 4E 47 0D 0A 1A 0A + IHDR width/height at bytes 16..24
            if head.startswith(b"\x89PNG\r\n\x1a\n"):
                w, h = struct.unpack(">II", head[16:24])
                if w > 0 and h > 0:
                    return int(w), int(h)

            # JPEG signature: FF D8 ... scan SOF0..SOF15 markers
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    marker_prefix = f.read(1)
                    if not marker_prefix:
                        break
                    if marker_prefix != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker:
                        break
                    m = marker[0]
                    # Standalone markers without length
                    if m in (0xD8, 0xD9) or (0xD0 <= m <= 0xD7):
                        continue
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    if seg_len < 2:
                        break
                    # SOF markers carrying frame dimensions (excluding DHT=0xC4, JPG=0xC8, DAC=0xCC)
                    if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                        sof_data = f.read(5)
                        if len(sof_data) == 5:
                            _, h, w = struct.unpack(">BHH", sof_data)
                            if w > 0 and h > 0:
                                return int(w), int(h)
                        break
                    f.seek(seg_len - 2, 1)
    except OSError:
        return default_size

    try:
        from PIL import Image  # type: ignore

        with Image.open(p) as img:
            w, h = img.size
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        pass

    return default_size


def denormalize_coord(norm_val: int, screen_extent: int) -> int:
    """Convert `[0, 1000]` normalized coordinate back to pixel space `[0, screen_extent]`."""
    if screen_extent <= 0:
        raise ActionValidationError(f"screen_extent must be > 0, got {screen_extent}")
    clamped = max(COORD_MIN, min(COORD_MAX, int(norm_val)))
    return int(round((clamped / float(COORD_MAX)) * float(screen_extent)))


def _infer_direction_from_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> str:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if abs(dx) > abs(dy):
        return SwipeDirection.RIGHT.value if dx > 0 else SwipeDirection.LEFT.value
    return SwipeDirection.DOWN.value if dy > 0 else SwipeDirection.UP.value


def _extract_kw(pattern_key: str, text: str) -> str | None:
    m = _SINGLE_QUOTED_KW_RE[pattern_key].search(text)
    if m:
        return m.group(2)
    return None


def normalize_fingertip_or_android_intent_action(
    raw_action: str | dict[str, Any] | GUIAction,
    screen_width: int = 1080,
    screen_height: int = 2400,
    coords_already_normalized: bool = False,
    coord_scale_max: int = 1000,
) -> tuple[GUIAction, dict[str, Any]]:
    """Normalize an `AndroidIntent` (`ACL26-PersonalAlign`) or `FingerTip-20K` action into `GUIAction`.

    Returns `(gui_action, extra_meta)` where `extra_meta` preserves any auxiliary fields
    (such as `target_content` on `click`, scroll origin pixel coordinates, or `raw_primitive`
    when `press_recent()` is mapped onto `home()`).
    """
    if isinstance(raw_action, GUIAction):
        return raw_action, {}

    # FingerTip `action.jsonl` stores one-key dicts `{ "<screenshot.jpg>": "click(...)" }`
    if isinstance(raw_action, dict):
        if len(raw_action) == 1:
            only_key, only_val = next(iter(raw_action.items()))
            if isinstance(only_val, str) and (
                only_key.endswith(".jpg") or only_key.endswith(".png") or "(" in only_val
            ):
                act, meta = normalize_fingertip_or_android_intent_action(
                    only_val,
                    screen_width=screen_width,
                    screen_height=screen_height,
                    coords_already_normalized=coords_already_normalized,
                    coord_scale_max=coord_scale_max,
                )
                meta["screenshot_filename"] = only_key
                return act, meta
        return normalize_structured_action_dict(
            raw_action,
            screen_width=screen_width,
            screen_height=screen_height,
            coords_already_normalized=coords_already_normalized,
            coord_scale_max=coord_scale_max,
        )

    if not isinstance(raw_action, str) or not raw_action.strip():
        raise ActionValidationError(f"Empty or non-string action: {raw_action!r}")

    s = raw_action.strip()

    # Handle fenced JSON annotations (e.g. `ACL26-PersonalAlign` user 43 step `43_20250415_131541_...`)
    fence_match = _CODE_FENCE_RE.search(s)
    if fence_match:
        s = fence_match.group(1).strip()

    if s.startswith("{"):
        try:
            parsed_dict = json.loads(s)
            if isinstance(parsed_dict, dict):
                return normalize_structured_action_dict(
                    parsed_dict,
                    screen_width=screen_width,
                    screen_height=screen_height,
                    coords_already_normalized=coords_already_normalized,
                    coord_scale_max=coord_scale_max,
                )
        except json.JSONDecodeError:
            pass

    lower = s.lower()
    extra_meta: dict[str, Any] = {}

    def _scale_xy(raw_x: float, raw_y: float) -> tuple[int, int]:
        if coords_already_normalized:
            if coord_scale_max != COORD_MAX and coord_scale_max > 0:
                nx = normalize_coord(raw_x, screen_extent=coord_scale_max)
                ny = normalize_coord(raw_y, screen_extent=coord_scale_max)
                return nx, ny
            return normalize_coord(raw_x), normalize_coord(raw_y)
        return (
            normalize_coord(raw_x, screen_extent=screen_width),
            normalize_coord(raw_y, screen_extent=screen_height),
        )

    if lower.startswith("open_app"):
        app_name = _extract_kw("app_name", s) or _extract_kw("content", s)
        if not app_name:
            # Try compact `open_app("...")` or `open_app(哔哩哔哩)`
            m_arg = re.match(r"open_app\s*\((.*)\)\s*$", s, re.DOTALL | re.IGNORECASE)
            if m_arg:
                app_name = m_arg.group(1).strip().strip("'\"")
        if not app_name:
            raise ActionValidationError(f"Missing app_name in open_app action: {raw_action!r}")
        return GUIAction.open_app(app_name), extra_meta

    if lower.startswith("long_click") or lower.startswith("long_press"):
        cm = _COORD_PAIR_RE.search(s) or _BOX_PAIR_RE.search(s)
        if not cm:
            raise ActionValidationError(f"Missing coordinates in long_press action: {raw_action!r}")
        nx, ny = _scale_xy(float(cm.group(1)), float(cm.group(2)))
        content = _extract_kw("content", s)
        if content is not None:
            extra_meta["target_content"] = content
        return GUIAction.long_press(nx, ny), extra_meta

    if lower.startswith("click"):
        cm = _COORD_PAIR_RE.search(s) or _BOX_PAIR_RE.search(s)
        if not cm:
            raise ActionValidationError(f"Missing coordinates in click action: {raw_action!r}")
        nx, ny = _scale_xy(float(cm.group(1)), float(cm.group(2)))
        content = _extract_kw("content", s)
        if content is not None:
            extra_meta["target_content"] = content
        return GUIAction.click(nx, ny), extra_meta

    if lower.startswith("scroll") or lower.startswith("swipe"):
        direction = _extract_kw("direction", s)
        cm = _COORD_PAIR_RE.search(s)
        if cm:
            extra_meta["origin_px"] = [float(cm.group(1)), float(cm.group(2))]
        if not direction:
            m_dir = re.search(r"\b(up|down|left|right)\b", lower)
            direction = m_dir.group(1) if m_dir else None
        if not direction:
            raise ActionValidationError(f"Missing direction in swipe/scroll action: {raw_action!r}")
        return GUIAction.swipe(direction.lower()), extra_meta

    if lower.startswith("type"):
        txt = _extract_kw("text", s) or _extract_kw("content", s)
        if txt is None:
            m_arg = re.match(r"type\s*\((.*)\)\s*$", s, re.DOTALL | re.IGNORECASE)
            if m_arg:
                txt = m_arg.group(1).strip().strip("'\"")
        if not txt:
            txt = " "
        return GUIAction.type_text(txt), extra_meta

    if lower.startswith("ask_user"):
        q = _extract_kw("question", s) or _extract_kw("text", s)
        if not q:
            m_arg = re.match(r"ask_user\s*\((.*)\)\s*$", s, re.DOTALL | re.IGNORECASE)
            if m_arg:
                q = m_arg.group(1).strip().strip("'\"")
        if not q:
            raise ActionValidationError(f"Missing question in ask_user action: {raw_action!r}")
        return GUIAction.ask_user(q), extra_meta

    if lower.startswith("press_back") or lower in ("back", "back()", "navigate_back", "navigate_back()"):
        return GUIAction.back(), extra_meta

    if lower.startswith("press_home") or lower in ("home", "home()", "navigate_home", "navigate_home()"):
        return GUIAction.home(), extra_meta

    if lower.startswith("press_recent"):
        extra_meta["raw_primitive"] = "press_recent"
        return GUIAction.home(), extra_meta

    if lower.startswith("wait"):
        return GUIAction.wait(), extra_meta

    if lower.startswith("finished") or lower.startswith("finish") or lower.startswith("terminate") or lower.startswith("complete"):
        return GUIAction.finish(), extra_meta

    # Final fallback to `minime.agent.schema.parse_action`
    return parse_action(s), extra_meta


def normalize_structured_action_dict(
    raw: dict[str, Any],
    screen_width: int = 1080,
    screen_height: int = 2400,
    coords_already_normalized: bool = False,
    coord_scale_max: int = 1000,
) -> tuple[GUIAction, dict[str, Any]]:
    """Normalize structured dicts from `AndroidControl`, Qwen3-VL tool calls, or canonical `GUIAction`."""
    if "arguments" in raw and isinstance(raw["arguments"], dict):
        raw = raw["arguments"]

    act_raw = str(raw.get("action_type") or raw.get("action") or "").strip().lower()
    extra_meta: dict[str, Any] = {}

    def _norm_xy(x_val: Any, y_val: Any) -> tuple[int, int]:
        fx, fy = float(x_val), float(y_val)
        if coords_already_normalized:
            if coord_scale_max != COORD_MAX and coord_scale_max > 0:
                return (
                    normalize_coord(fx, screen_extent=coord_scale_max),
                    normalize_coord(fy, screen_extent=coord_scale_max),
                )
            return normalize_coord(fx), normalize_coord(fy)
        return (
            normalize_coord(fx, screen_extent=screen_width),
            normalize_coord(fy, screen_extent=screen_height),
        )

    def _extract_xy_from_dict(d: dict[str, Any]) -> tuple[int, int]:
        if d.get("x") is not None and d.get("y") is not None:
            return _norm_xy(d["x"], d["y"])
        for key in ("coordinate", "coordinates", "point"):
            val = d.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                return _norm_xy(val[0], val[1])
        raise ActionValidationError(f"Missing coordinates in action dict: {d!r}")

    if act_raw in ("click", "tap"):
        nx, ny = _extract_xy_from_dict(raw)
        return GUIAction.click(nx, ny), extra_meta

    if act_raw in ("long_press", "long_click"):
        nx, ny = _extract_xy_from_dict(raw)
        return GUIAction.long_press(nx, ny), extra_meta

    if act_raw in ("swipe", "scroll", "drag"):
        direction = raw.get("direction") or raw.get("dir")
        if not direction and isinstance(raw.get("coordinate"), (list, tuple)) and isinstance(
            raw.get("coordinate2"), (list, tuple)
        ):
            c1, c2 = raw["coordinate"], raw["coordinate2"]
            direction = _infer_direction_from_points((float(c1[0]), float(c1[1])), (float(c2[0]), float(c2[1])))
        if not direction or str(direction).lower() not in {"up", "down", "left", "right"}:
            raise ActionValidationError(f"Invalid or missing swipe direction in {raw!r}")
        return GUIAction.swipe(str(direction).lower()), extra_meta

    if act_raw in ("type", "input_text", "write"):
        txt = raw.get("text") or raw.get("content") or ""
        if not str(txt).strip():
            txt = " "
        return GUIAction.type_text(str(txt)), extra_meta

    if act_raw in ("open_app", "open", "launch_app"):
        app = raw.get("app_name") or raw.get("name") or raw.get("app") or raw.get("text") or ""
        if not str(app).strip():
            raise ActionValidationError(f"Missing app_name in open_app dict: {raw!r}")
        return GUIAction.open_app(str(app).strip()), extra_meta

    if act_raw in ("back", "navigate_back", "press_back"):
        return GUIAction.back(), extra_meta

    if act_raw in ("home", "navigate_home", "press_home", "press_recent"):
        if act_raw == "press_recent":
            extra_meta["raw_primitive"] = "press_recent"
        return GUIAction.home(), extra_meta

    if act_raw in ("wait",):
        return GUIAction.wait(), extra_meta

    if act_raw in ("finish", "finished", "terminate", "complete", "status", "task_complete"):
        return GUIAction.finish(), extra_meta

    if act_raw in ("ask_user", "ask"):
        q = raw.get("question") or raw.get("text") or ""
        if not str(q).strip():
            raise ActionValidationError(f"Missing question in ask_user dict: {raw!r}")
        return GUIAction.ask_user(str(q).strip()), extra_meta

    raise ActionValidationError(f"Unsupported structured action dict: {raw!r}")


def denormalize_to_android_intent_str(
    action: GUIAction,
    screen_width: int = 1080,
    screen_height: int = 2400,
) -> str:
    """Convert a `[0, 1000]` `GUIAction` back into `ACL26-PersonalAlign` canonical action string."""
    at = action.action_type
    if at == ActionType.CLICK.value:
        px = denormalize_coord(action.x or 0, screen_width)
        py = denormalize_coord(action.y or 0, screen_height)
        return f"click(coordinates=({px},{py}))"
    if at == ActionType.LONG_PRESS.value:
        px = denormalize_coord(action.x or 0, screen_width)
        py = denormalize_coord(action.y or 0, screen_height)
        return f"long_click(coordinates=({px},{py}))"
    if at == ActionType.SWIPE.value:
        return f"scroll(direction='{action.direction}')"
    if at == ActionType.TYPE.value:
        return f"type(text='{action.text}')"
    if at == ActionType.OPEN_APP.value:
        return f"open_app(app_name='{action.app_name}')"
    if at == ActionType.BACK.value:
        return "press_back()"
    if at == ActionType.HOME.value:
        return "press_home()"
    if at == ActionType.WAIT.value:
        return "wait()"
    if at == ActionType.FINISH.value:
        return "finished()"
    if at == ActionType.ASK_USER.value:
        return f"ask_user(question='{action.question}')"
    raise ActionValidationError(f"Unhandled action_type: {at!r}")
