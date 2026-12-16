"""Official `ACL26-PersonalAlign` (`Qwen3-VL`) & Format-Fewshot Prompts + Output Parser for Stage-2 S1.

Implements:
  1. `QWEN3VL_OFFICIAL_SYSTEM_PROMPT`, `QWEN3_OFFICIAL_USER_PROMPT`, and
     `QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED` ported verbatim from
     `ACL26-PersonalAlign/src/eval_execution/prompt.py` (which produced paper
     `26.6%` Base 8B and `42.3%` HIM-Agent 8B CSR).
  2. `QWEN3VL_FORMAT_FEWSHOT_SYSTEM_PROMPT`: Official system prompt augmented with
     3 generic, strictly non-user-specific UI action demonstrations (including a
     generic desktop -> `open_app` example, zero user preferences injected).
  3. `parse_official_qwen3vl_output(raw_text)`: Robust parser mapping `<tool_call>`
     `mobile_use` JSON (in `0..999` Qwen3-VL coordinate space) and fallback DSL/JSON
     strings cleanly onto unified `[0, 1000]` `GUIAction` objects.
  4. `smart_resize_dimensions(...)`: Exact `qwen-vl-utils` factor-28 image resize
     math (`min_pixels=200704`, `max_pixels=1048576`) for 1-to-1 `S1.3` 8B parity.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from minime.agent.schema import COORD_MAX, COORD_MIN, GUIAction, SwipeDirection, parse_action

PROMPT_MODES: tuple[str, ...] = ("legacy", "official", "format_fewshot")

OFFICIAL_MIN_PIXELS: int = 256 * 28 * 28  # 200,704
OFFICIAL_MAX_PIXELS: int = 1048576        # 1,048,576

# Ported verbatim from `ACL26-PersonalAlign/src/eval_execution/prompt.py` (lines 136-177)
QWEN3VL_OFFICIAL_SYSTEM_PROMPT: str = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "mobile_use", "description": "Use a touchscreen to interact with a mobile device, and take screenshots.
* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, etc.
* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.
* The screen's resolution is 999x999.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:
* `open_app`: Whenever you need to open the app, simply use the open_app action.
* `click`: Click the point on the screen with coordinate (x, y).
* `long_press`: Press the point on the screen with coordinate (x, y) for specified seconds.
* `swipe`: Swipe from the starting point with coordinate (x, y) to the end point with coordinates2 (x2, y2).
* `type`: Input the specified text into the activated input box.
* `wait`: Wait specified seconds for the change to happen or user's viewing or usage.
* `press_home`: Navigate to the home screen.
* `press_back`: Navigate back.
* `press_recent`: Navigate to the recent apps screen.
* `terminate`: Terminate the current task and report its completion status.", "enum": ["open_app", "click", "long_press", "type", "wait", "swipe", "terminate"], "type": "string"}, "app_name": {"descrption": "The Chinese name of the app you want to open", "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`, `action=long_press`, and `action=swipe`.", "type": "array"}, "coordinate2": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=swipe`.", "type": "array"}, "text": {"description": "Required only by `action=type` and `action=answer`.", "type": "string"}, "time": {"description": "The seconds to wait. Required only by `action=long_press` and `action=wait`.", "type": "number"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# Response format

Response format for every step:
1) Thought: one concise sentence explaining the next move (no multi-step reasoning).
2) Action: a short imperative describing what to do in the UI.
3) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Thought, Action, <tool_call>.
- Be brief: one sentence for Thought, one for Action.
- Do not output anything else outside those three parts.
- If finishing, use action=terminate in the tool call.
- Do not use `click` or `swipe`; you must use the `open` action when opening an app.
"""

# Format-only few-shot extension (`S1.2` option 2): adds 3 generic OS-level action format examples
# (including a generic home-screen -> `open_app` example) with ZERO user-specific preference info.
QWEN3VL_FORMAT_FEWSHOT_SYSTEM_PROMPT: str = (
    QWEN3VL_OFFICIAL_SYSTEM_PROMPT
    + """
# Generic Action Format Examples (Format Reference Only)

Example 1 (On the home/desktop screen when an app has not been opened yet -> MUST use `open_app` with Chinese app name):
Thought: The current screen is the phone desktop, so I should directly open the Weather app first.
Action: Open the Weather app.
<tool_call>
{"name": "mobile_use", "arguments": {"action": "open_app", "app_name": "天气"}}
</tool_call>

Example 2 (Tapping a visible UI control inside an opened app using 0-999 coordinates):
Thought: The search button is visible near the top-right corner, so I will tap its center.
Action: Tap the search button.
<tool_call>
{"name": "mobile_use", "arguments": {"action": "click", "coordinate": [885, 118]}}
</tool_call>

Example 3 (Completing the task once the target screen state is reached):
Thought: The requested page is already displayed on screen, so the task is complete.
Action: Finish the task.
<tool_call>
{"name": "mobile_use", "arguments": {"action": "terminate"}}
</tool_call>
"""
)

# Ported verbatim from `ACL26-PersonalAlign/src/eval_execution/prompt.py` (lines 179-205)
QWEN3_OFFICIAL_USER_PROMPT: str = """
Note:
- You are provided with User Historical Actions to help you better predict current action.

## User Profile
{user_profile}
## User Historical Actions
{history_actions}
## User's query
{instruction}
"""

QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED: str = """
Note:
- The User's Profile which including user's brief profile.
- The User's History Actions which including you have done the following operation on the current device.
- The User's History Preferences which including user's preference interaction records.

## User's Profile:
{user_profile}
## User's History Actions:
{history_actions}
## User's Preferences: 
{retrieved_intent}
## User's Query: 
{instruction}
"""

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def format_user_profile_dict(profile: dict[str, Any] | str | None) -> str:
    """Format a `user_profile.csv` row exactly like `ACL26-PersonalAlign/src/eval_execution/utils.py:419`."""
    if profile is None:
        return "None"
    if isinstance(profile, str):
        return profile.strip() or "None"
    sex = profile.get("sex", "")
    age = profile.get("age", "")
    job = profile.get("occupation", "")
    addr = profile.get("address", "")
    fam = profile.get("family", "")
    brand = profile.get("phone_brand", "")
    if not any([sex, age, job, addr, fam, brand]):
        return "None"
    return f"{sex}, age: {age}, job: {job}, living: {addr}, {fam}, use: {brand}"


def compact_action_to_official_history_str(
    act_str: str,
    screen_width: int = 1080,
    screen_height: int = 2400,
) -> str:
    """Format a compact `GUIAction` history string (`click(500, 300)`, `open_app('...')`) into the
    box-format representation expected by `ACL26-PersonalAlign` (`convert_format` in `utils.py`)."""
    s = act_str.strip()
    m_open = re.match(r"^open_app\((.*)\)$", s)
    if m_open:
        inner = m_open.group(1).strip()
        if inner.startswith('"') and inner.endswith('"'):
            try:
                inner = json.loads(inner)
            except Exception:
                inner = inner.strip('"')
        else:
            inner = inner.strip("'\"")
        return f"open_app(app_name='{inner}')"

    m_click = re.match(r"^(click|long_press|long_click)\(\s*(\d+)\s*,\s*(\d+)\s*\)$", s)
    if m_click:
        kind = "long_click" if m_click.group(1) in ("long_press", "long_click") else "click"
        nx, ny = int(m_click.group(2)), int(m_click.group(3))
        px = int(round(nx / 1000.0 * screen_width))
        py = int(round(ny / 1000.0 * screen_height))
        return f"{kind}(start_box='<|box_start|>({px},{py})<|box_end|>')"

    m_type = re.match(r"^type\((.*)\)$", s)
    if m_type:
        inner = m_type.group(1).strip()
        if inner.startswith('"') and inner.endswith('"'):
            try:
                inner = json.loads(inner)
            except Exception:
                inner = inner.strip('"')
        else:
            inner = inner.strip("'\"")
        return f"type(text='{inner}')"

    m_swipe = re.match(r"^swipe\((.*)\)$", s)
    if m_swipe:
        d = m_swipe.group(1).strip().strip("'\"")
        return f"scroll(direction='{d}')"

    if s == "back()":
        return "press_back()"
    if s == "home()":
        return "press_home()"
    if s == "finish()":
        return "finished()"
    return s


def _scale_999_to_1000(val: Any) -> int:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 500
    # Qwen3-VL `QWEN3VL_SYSTEM_PROMPT` declares a 999x999 screen coordinate grid
    scaled = int(round(v * float(COORD_MAX) / 999.0))
    return max(COORD_MIN, min(COORD_MAX, scaled))


def _direction_from_999_coords(c1: Any, c2: Any) -> str:
    """Exact port of `ACL26-PersonalAlign/src/eval_execution/utils.py:get_direction`."""
    try:
        x1, y1 = float(c1[0]), float(c1[1])
        x2, y2 = float(c2[0]), float(c2[1])
    except Exception:
        return SwipeDirection.UP.value
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) > abs(dy):
        return SwipeDirection.RIGHT.value if dx > 0 else SwipeDirection.LEFT.value
    return SwipeDirection.DOWN.value if dy > 0 else SwipeDirection.UP.value


def _arguments_dict_to_gui_action(args: dict[str, Any]) -> GUIAction | None:
    act_raw = str(args.get("action") or args.get("action_type") or "").strip().lower()
    act_clean = act_raw.replace("()", "")

    if act_clean in ("open_app", "open"):
        app_name = str(args.get("app_name") or args.get("text") or args.get("content") or "").strip()
        if app_name:
            return GUIAction.open_app(app_name)
        return None

    if act_clean in ("click", "tap", "left_click"):
        coord = args.get("coordinate") or args.get("point") or [args.get("x", 500), args.get("y", 500)]
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            return GUIAction.click(_scale_999_to_1000(coord[0]), _scale_999_to_1000(coord[1]))
        return None

    if act_clean in ("long_press", "long_click"):
        coord = args.get("coordinate") or args.get("point") or [args.get("x", 500), args.get("y", 500)]
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            return GUIAction.long_press(_scale_999_to_1000(coord[0]), _scale_999_to_1000(coord[1]))
        return None

    if act_clean in ("type", "type_text", "input_text"):
        txt = str(args.get("text") or args.get("content") or "").strip()
        return GUIAction.type_text(txt if txt else " ")

    if act_clean in ("swipe", "scroll"):
        raw_dir = str(args.get("direction") or "").strip().lower()
        if raw_dir in ("up", "down", "left", "right"):
            return GUIAction.swipe(raw_dir)
        c1 = args.get("coordinate")
        c2 = args.get("coordinate2")
        if isinstance(c1, (list, tuple)) and isinstance(c2, (list, tuple)) and len(c1) >= 2 and len(c2) >= 2:
            return GUIAction.swipe(_direction_from_999_coords(c1, c2))
        return GUIAction.swipe("up")

    if act_clean in ("press_home", "press_recent", "home", "navigate_home"):
        return GUIAction.home()

    if act_clean in ("press_back", "back", "navigate_back"):
        return GUIAction.back()

    if act_clean == "wait":
        return GUIAction.wait()

    if act_clean in ("terminate", "finished", "finish", "complete", "done"):
        return GUIAction.finish()

    return None


def parse_official_qwen3vl_output(raw_text: str) -> GUIAction:
    """Parse an unconstrained `Qwen3-VL` `<tool_call>` output into a canonical `[0, 1000]` `GUIAction`.

    Gracefully handles:
      1. Canonical `<tool_call>{"name": "mobile_use", "arguments": {...}}</tool_call>`
      2. Unclosed `<tool_call>{...}` or standalone `{"name": "mobile_use", ...}` JSON
      3. Direct MiniMe `{"action_type": ...}` JSON
      4. Textual DSL fallback (`open_app(app_name='...')`, `click(...)`, `terminate`)
    """
    text = (raw_text or "").strip()
    if not text:
        return GUIAction.wait()

    # 1. Extract `<tool_call>...</tool_call>` block (or trailing `<tool_call>{...}`)
    candidates: list[str] = [m.group(1) for m in _TOOL_CALL_RE.finditer(text)]
    if not candidates and "<tool_call>" in text:
        after_tag = text.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        if after_tag:
            candidates.append(after_tag)
    candidates.extend(m.group(0) for m in _JSON_OBJ_RE.finditer(text))

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if "action_type" in obj and "arguments" not in obj:
            try:
                return parse_action(obj)
            except Exception:
                pass
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
        parsed = _arguments_dict_to_gui_action(args)
        if parsed is not None:
            return parsed

    # 2. Textual DSL fallback (e.g. `Action: open_app(app_name='美团')`)
    m_open = re.search(r"(?:open_app|open)\s*\(\s*(?:app_name\s*=\s*)?['\"]([^'\"]+)['\"]", text)
    if m_open:
        return GUIAction.open_app(m_open.group(1).strip())

    m_click = re.search(r"(long_press|long_click|click)\s*\([^)]*?(\d+)\s*[,\s]\s*(\d+)", text)
    if m_click:
        kind = m_click.group(1)
        nx = _scale_999_to_1000(m_click.group(2))
        ny = _scale_999_to_1000(m_click.group(3))
        return GUIAction.long_press(nx, ny) if kind in ("long_press", "long_click") else GUIAction.click(nx, ny)

    lower = text.lower()
    if "terminate" in lower or "finished" in lower:
        return GUIAction.finish()
    if "press_back" in lower:
        return GUIAction.back()
    if "press_home" in lower or "press_recent" in lower:
        return GUIAction.home()
    return GUIAction.wait()


def smart_resize_dimensions(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = OFFICIAL_MIN_PIXELS,
    max_pixels: int = OFFICIAL_MAX_PIXELS,
) -> tuple[int, int]:
    """Exact port of `qwen_vl_utils.vision_process.smart_resize` returning `(resized_height, resized_width)`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    h_bar = max(factor, int(round(height / factor)) * factor)
    w_bar = max(factor, int(round(width / factor)) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, int(math.floor(height / beta / factor)) * factor)
        w_bar = max(factor, int(math.floor(width / beta / factor)) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (height * width))
        h_bar = int(math.ceil(height * beta / factor)) * factor
        w_bar = int(math.ceil(width * beta / factor)) * factor
    return h_bar, w_bar
