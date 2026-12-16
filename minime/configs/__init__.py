"""Configuration Loader & Canonical Hyperparameter Presets for MiniMe (`minime.configs`).

Supports `PyYAML` when installed and includes a clean stdlib flat/nested YAML subset
parser so all `minime/configs/*.yaml` files load reliably in pure-Python test environments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONFIGS_DIR: Path = Path(__file__).resolve().parent


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    if val in ("null", "None", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON config file by filename in `minime/configs/` or explicit path."""
    p = Path(name_or_path)
    if not p.exists():
        candidate = CONFIGS_DIR / str(name_or_path)
        if not candidate.suffix:
            candidate = candidate.with_suffix(".yaml")
        p = candidate
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {name_or_path}")

    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return dict(loaded) if isinstance(loaded, dict) else {}
    except ImportError:
        pass

    # Pure-Python 2-level YAML parser for clean config files
    root: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, rest = line.strip().partition(":")
        key = key.strip()
        rest = rest.strip()
        if indent == 0:
            if not rest:
                current_section = {}
                root[key] = current_section
            else:
                current_section = None
                root[key] = _parse_scalar(rest)
        elif current_section is not None:
            current_section[key] = _parse_scalar(rest)
    return root


__all__ = ["CONFIGS_DIR", "load_config"]
