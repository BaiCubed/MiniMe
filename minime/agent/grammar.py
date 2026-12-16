"""Constrained Decoding Grammar Builders (`outlines` / `xgrammar` / `vLLM`) for MiniMe.

Prevents format collapse ("alignment tax") on small (~4B) VLMs after per-user LoRA
updates by constraining generation to single-line canonical JSON actions over the
[0, 1000] normalized coordinate space.
"""

from __future__ import annotations

import json
import re
from typing import Any

from minime.agent.schema import (
    ActionValidationError,
    GUIAction,
    build_action_json_schema,
    parse_action,
)

# Exact integer regex matching 0..1000 without leading zeros (e.g. rejects 01, 1001, -5, 3.14)
COORD_0_1000_REGEX = r"(?:1000|[1-9][0-9]{0,2}|0)"

# Single-line JSON escaped non-empty string interior (forbids raw unescaped newlines/control chars)
NON_EMPTY_JSON_STR_REGEX = r'(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})+'


class ActionGrammarBuilder:
    """Builds JSON Schema, Regex, and EBNF/GBNF grammars for `outlines`, `xgrammar`, and `vLLM`."""

    @staticmethod
    def build_json_schema(allow_ask_user: bool = True) -> dict[str, Any]:
        """Return strict JSON Schema for `xgrammar.GrammarCompiler.compile_json_schema` or `outlines`."""
        return build_action_json_schema(allow_ask_user=allow_ask_user)

    @staticmethod
    def build_json_schema_str(allow_ask_user: bool = True) -> str:
        return json.dumps(build_action_json_schema(allow_ask_user=allow_ask_user), separators=(",", ":"))

    @staticmethod
    def build_regex(allow_ask_user: bool = True) -> str:
        """Build exact regular expression for single-line canonical `GUIAction` JSON output.

        Guarantees:
          - Single-line JSON object without leading/trailing garbage or newlines
          - Exact field order & zero extraneous keys
          - Integer coordinates strictly within [0, 1000]
          - Valid swipe direction in {up, down, left, right}
          - Non-empty string payloads for type/open_app/ask_user
        """
        c = COORD_0_1000_REGEX
        s = NON_EMPTY_JSON_STR_REGEX
        branches = [
            rf'\{{"action_type":"click","x":{c},"y":{c}\}}',
            rf'\{{"action_type":"long_press","x":{c},"y":{c}\}}',
            r'\{"action_type":"swipe","direction":"(?:up|down|left|right)"\}',
            rf'\{{"action_type":"type","text":"{s}"\}}',
            rf'\{{"action_type":"open_app","app_name":"{s}"\}}',
            r'\{"action_type":"back"\}',
            r'\{"action_type":"home"\}',
            r'\{"action_type":"wait"\}',
            r'\{"action_type":"finish"\}',
        ]
        if allow_ask_user:
            branches.append(rf'\{{"action_type":"ask_user","question":"{s}"\}}')
        return r"^(?:" + "|".join(branches) + r")$"

    @classmethod
    def compile_regex(cls, allow_ask_user: bool = True) -> re.Pattern[str]:
        return re.compile(cls.build_regex(allow_ask_user=allow_ask_user))

    @staticmethod
    def build_ebnf_grammar(allow_ask_user: bool = True) -> str:
        """Build EBNF / GBNF grammar compatible with `xgrammar.GrammarCompiler.compile_ebnf`."""
        ask_alt = " | ask_action" if allow_ask_user else ""
        ask_rule = (
            '\nask_action ::= "{\\"action_type\\":\\"ask_user\\",\\"question\\":" json_nonempty_str "}"'
            if allow_ask_user
            else ""
        )
        return (
            f"root ::= click_action | long_press_action | swipe_action | type_action"
            f" | open_app_action | unit_action{ask_alt}\n"
            'click_action ::= "{\\"action_type\\":\\"click\\",\\"x\\":" coord ",\\"y\\":" coord "}"\n'
            'long_press_action ::= "{\\"action_type\\":\\"long_press\\",\\"x\\":" coord ",\\"y\\":" coord "}"\n'
            'swipe_action ::= "{\\"action_type\\":\\"swipe\\",\\"direction\\":" direction "}"\n'
            'type_action ::= "{\\"action_type\\":\\"type\\",\\"text\\":" json_nonempty_str "}"\n'
            'open_app_action ::= "{\\"action_type\\":\\"open_app\\",\\"app_name\\":" json_nonempty_str "}"\n'
            'unit_action ::= "{\\"action_type\\":\\"" ("back" | "home" | "wait" | "finish") "\\"}"'
            f"{ask_rule}\n"
            'direction ::= "\\"up\\"" | "\\"down\\"" | "\\"left\\"" | "\\"right\\""\n'
            'coord ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]\n'
            'json_nonempty_str ::= "\\"" char+ "\\""\n'
            'char ::= [^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | "u" hex hex hex hex)\n'
            "hex ::= [0-9a-fA-F]\n"
        )

    @classmethod
    def validate_against_grammar(cls, raw_output: str, allow_ask_user: bool = True) -> bool:
        """Verify that `raw_output` matches both the strict grammar regex and `GUIAction` validator."""
        if not isinstance(raw_output, str) or "\n" in raw_output or "\r" in raw_output:
            return False
        pattern = cls.compile_regex(allow_ask_user=allow_ask_user)
        if not pattern.match(raw_output):
            return False
        try:
            action = GUIAction.from_json(raw_output, strict_single_line=True)
        except ActionValidationError:
            return False
        if not allow_ask_user and action.action_type == "ask_user":
            return False
        return True

    @classmethod
    def build_outlines_generator(
        cls,
        model: Any,
        mode: str = "regex",
        allow_ask_user: bool = True,
    ) -> Any:
        """Create an `outlines` constrained generator (`regex` or `json` mode)."""
        try:
            import outlines  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "outlines is not installed in the current Python environment; "
                "install `minime[serve]` on the GPU worker."
            ) from exc

        if mode == "regex":
            regex_str = cls.build_regex(allow_ask_user=allow_ask_user)
            if hasattr(outlines, "generate") and hasattr(outlines.generate, "regex"):
                return outlines.generate.regex(model, regex_str)
            return outlines.Generator(model, outlines.regex(regex_str))
        if mode == "json":
            schema_str = cls.build_json_schema_str(allow_ask_user=allow_ask_user)
            if hasattr(outlines, "generate") and hasattr(outlines.generate, "json"):
                return outlines.generate.json(model, schema_str)
            return outlines.Generator(model, outlines.json_schema(schema_str))
        raise ValueError(f"Unsupported outlines mode {mode!r}; expected 'regex' or 'json'")

    @classmethod
    def build_xgrammar_compiled_grammar(
        cls,
        tokenizer_info: Any,
        mode: str = "ebnf",
        allow_ask_user: bool = True,
    ) -> Any:
        """Compile a token-level FSM grammar via `xgrammar.GrammarCompiler`."""
        try:
            import xgrammar as xgr  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "xgrammar is not installed in the current Python environment; "
                "install `minime[serve]` on the GPU worker."
            ) from exc

        compiler = xgr.GrammarCompiler(tokenizer_info)
        if mode == "ebnf":
            return compiler.compile_ebnf(cls.build_ebnf_grammar(allow_ask_user=allow_ask_user))
        if mode == "json_schema":
            return compiler.compile_json_schema(cls.build_json_schema_str(allow_ask_user=allow_ask_user))
        if mode == "regex":
            return compiler.compile_regex(cls.build_regex(allow_ask_user=allow_ask_user))
        raise ValueError(f"Unsupported xgrammar mode {mode!r}")

    @classmethod
    def build_vllm_guided_decoding_params(
        cls,
        backend: str = "xgrammar",
        mode: str = "json",
        allow_ask_user: bool = True,
    ) -> Any:
        """Return vLLM `GuidedDecodingParams` (or dict config fallback) for multi-LoRA serving."""
        cfg: dict[str, Any] = {"backend": backend}
        if mode == "json":
            cfg["json"] = cls.build_json_schema(allow_ask_user=allow_ask_user)
        elif mode == "regex":
            cfg["regex"] = cls.build_regex(allow_ask_user=allow_ask_user)
        elif mode == "grammar":
            cfg["grammar"] = cls.build_ebnf_grammar(allow_ask_user=allow_ask_user)
        else:
            raise ValueError(f"Unsupported vLLM guided decoding mode: {mode!r}")

        try:
            from vllm.sampling_params import GuidedDecodingParams  # type: ignore

            return GuidedDecodingParams(**cfg)
        except ImportError:
            return cfg


def extract_or_repair_action(raw_text: str, allow_ask_user: bool = True) -> GUIAction:
    """Parse canonical JSON output, or extract/repair when evaluating unconstrained baselines."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return GUIAction.wait()
    cleaned = raw_text.strip()

    # Fast path: valid canonical JSON or compact call
    try:
        act = parse_action(cleaned)
        if not allow_ask_user and act.action_type == "ask_user":
            return GUIAction.wait()
        return act
    except ActionValidationError:
        pass

    # Extract embedded JSON object from markdown fences / CoT output (for unconstrained baselines)
    brace_match = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        candidate = re.sub(r"\s+", " ", brace_match.group(0)).strip()
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                for coord_key in ("x", "y"):
                    if coord_key in data and isinstance(data[coord_key], (int, float)):
                        data[coord_key] = max(0, min(1000, round(float(data[coord_key]))))
                act = GUIAction.from_dict(data)
                if not allow_ask_user and act.action_type == "ask_user":
                    return GUIAction.wait()
                return act
        except (json.JSONDecodeError, ActionValidationError):
            pass

    return GUIAction.wait()
