"""Rule-based test-style ("app-stripped") instructions for the validation split (no test data used).

Official AndroidIntent test queries are terse Chinese requests with the app name removed. The val split
only has the original explicit instruction (e.g. "打开哔哩哔哩，查看动态中的消息"); we remove the leading
"open <app>" clause and in-sentence app mentions to obtain a test-style dev query ("查看动态中的消息").
"""

from __future__ import annotations

import re

_APP_SUFFIX = re.compile(r"(app|App|APP)$")
_LEAD = r"^(请|帮我|麻烦|让|叫)*\s*(打开|启动|进入|使用|用|在|到|去|上)?\s*"
_TAIL = r"\s*(app|App|APP|应用)?\s*(里面|里|中|上|内)?\s*(的)?\s*[，,、。；; ]*"


def _aliases(app: str, instruction: str) -> list[str]:
    core = _APP_SUFFIX.sub("", app).strip()
    cands = {app, core}
    # longest substring of the app name (>= 2 chars) that occurs in the instruction, e.g. 网易云 / 应用商店
    for n in range(len(core), 1, -1):
        hit = next((core[i : i + n] for i in range(len(core) - n + 1) if core[i : i + n] in instruction), None)
        if hit:
            cands.add(hit)
            break
    return sorted((c for c in cands if len(c) >= 2), key=len, reverse=True)


def strip_app_mention(instruction: str, app: str) -> str:
    s = (instruction or "").strip()
    if not s or not app:
        return s
    for a in _aliases(app, s):
        e = re.escape(a)
        s2 = re.sub(_LEAD + e + _TAIL, "", s, count=1)
        if s2 != s:
            s = s2
            break
    for a in _aliases(app, s):
        if len(a) >= 3:  # in-sentence mentions; skip short generic names like 天气 / 相机
            s = re.sub(r"(在|用|通过|去|到)\s*" + re.escape(a) + _TAIL, "", s)
    s = re.sub(r"^[，,、。；; ]+", "", s).strip()
    return s or instruction
