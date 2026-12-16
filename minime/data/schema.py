"""Unified Step & Episode Data Schema for MiniMe (`minime.data.schema`).

Implements the unified trajectory schema specified in Section "数据处理流程" (Page 9) of the
MiniMe research proposal:
  `{user_id, episode_id, ts, app, screenshot, a11y_tree?, action, instruction_orig}`
plus optional C2 hindsight-relabeled fields (`instruction_ambiguous`, `instruction_explicit`,
`principle`), contextual tags (`scenario`, `intent_class`), and screen dimensions.

Integrates directly with `minime.agent.schema.GUIAction` (`[0, 1000]` normalized space) and
`minime.agent.base.AgentObservation` with zero external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable

from minime.agent.base import AgentObservation
from minime.agent.schema import GUIAction, parse_action


@dataclass
class UnifiedStep:
    """Canonical single GUI interaction step across all MiniMe benchmarks."""

    user_id: str
    episode_id: str
    step_idx: int
    ts: str
    app: str
    screenshot: str
    action: GUIAction
    instruction_orig: str
    a11y_tree: str | None = None
    instruction_ambiguous: str | None = None
    instruction_explicit: str | None = None
    principle: str | None = None
    scenario: str | None = None
    intent_class: str | None = None
    screen_width: int = 1080
    screen_height: int = 2400
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.user_id = str(self.user_id).strip()
        self.episode_id = str(self.episode_id).strip()
        self.step_idx = int(self.step_idx)
        self.ts = str(self.ts).strip()
        self.app = str(self.app or "").strip()
        self.screenshot = str(self.screenshot or "").strip()
        self.instruction_orig = str(self.instruction_orig or "").strip()
        if not isinstance(self.action, GUIAction):
            self.action = parse_action(self.action)
        if self.step_idx < 0:
            raise ValueError(f"step_idx must be >= 0, got {self.step_idx}")
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError(
                f"Screen dimensions must be > 0, got ({self.screen_width}, {self.screen_height})"
            )

    @property
    def step_uid(self) -> str:
        """Unique step identifier (`<episode_id>_<step_idx>`)."""
        return f"{self.episode_id}_{self.step_idx}"

    def effective_instruction(self, use_ambiguous: bool = True) -> str:
        """Return ambiguous instruction when requested and present, else original instruction."""
        if use_ambiguous and self.instruction_ambiguous and self.instruction_ambiguous.strip():
            return self.instruction_ambiguous.strip()
        return self.instruction_orig

    def to_agent_observation(
        self,
        use_ambiguous: bool = True,
        history_actions: list[str] | None = None,
        include_app_name: bool = False,
    ) -> AgentObservation:
        """Convert this step into an `AgentObservation` for `BasePersonalizedGUIAgent`.

        `include_app_name` defaults to `False` so ground-truth target `app` on Step 0 (`desktop.jpg`)
        never leaks into policy prompts during evaluation.
        """
        return AgentObservation(
            user_id=self.user_id,
            instruction=self.effective_instruction(use_ambiguous=use_ambiguous),
            screenshot_path=self.screenshot if self.screenshot else None,
            step_idx=self.step_idx,
            history_actions=list(history_actions or []),
            app_name=(self.app or None) if include_app_name else None,
            a11y_tree=self.a11y_tree,
            episode_id=self.episode_id,
            timestamp=self.ts,
            metadata={
                "instruction_orig": self.instruction_orig,
                "instruction_ambiguous": self.instruction_ambiguous,
                "instruction_explicit": self.instruction_explicit,
                "scenario": self.scenario,
                "intent_class": self.intent_class,
                "screen_width": self.screen_width,
                "screen_height": self.screen_height,
                **self.metadata,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "user_id": self.user_id,
            "episode_id": self.episode_id,
            "step_idx": self.step_idx,
            "ts": self.ts,
            "app": self.app,
            "screenshot": self.screenshot,
            "a11y_tree": self.a11y_tree,
            "action": self.action.to_dict(),
            "instruction_orig": self.instruction_orig,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
        }
        if self.instruction_ambiguous is not None:
            out["instruction_ambiguous"] = self.instruction_ambiguous
        if self.instruction_explicit is not None:
            out["instruction_explicit"] = self.instruction_explicit
        if self.principle is not None:
            out["principle"] = self.principle
        if self.scenario is not None:
            out["scenario"] = self.scenario
        if self.intent_class is not None:
            out["intent_class"] = self.intent_class
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    def to_json(self, ensure_ascii: bool = False) -> str:
        """Serialize as single-line JSON for JSONL storage."""
        return json.dumps(self.to_dict(), ensure_ascii=ensure_ascii, separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UnifiedStep:
        """Deserialize a `UnifiedStep` from dictionary representation."""
        act_raw = raw["action"]
        action = act_raw if isinstance(act_raw, GUIAction) else parse_action(act_raw)
        return cls(
            user_id=str(raw["user_id"]),
            episode_id=str(raw["episode_id"]),
            step_idx=int(raw.get("step_idx", 0)),
            ts=str(raw.get("ts", "")),
            app=str(raw.get("app", "")),
            screenshot=str(raw.get("screenshot", "")),
            a11y_tree=raw.get("a11y_tree"),
            action=action,
            instruction_orig=str(raw.get("instruction_orig", "")),
            instruction_ambiguous=raw.get("instruction_ambiguous"),
            instruction_explicit=raw.get("instruction_explicit"),
            principle=raw.get("principle"),
            scenario=raw.get("scenario"),
            intent_class=raw.get("intent_class"),
            screen_width=int(raw.get("screen_width", 1080)),
            screen_height=int(raw.get("screen_height", 2400)),
            metadata=dict(raw.get("metadata") or {}),
        )

    @classmethod
    def from_json(cls, line: str) -> UnifiedStep:
        return cls.from_dict(json.loads(line))


@dataclass
class UnifiedEpisode:
    """Chronologically ordered multi-step user GUI episode (`D_u` element)."""

    user_id: str
    episode_id: str
    ts: str
    app: str
    instruction_orig: str
    steps: list[UnifiedStep] = field(default_factory=list)
    instruction_ambiguous: str | None = None
    instruction_explicit: str | None = None
    principle: str | None = None
    scenario: str | None = None
    intent_class: str | None = None
    user_profile: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.user_id = str(self.user_id).strip()
        self.episode_id = str(self.episode_id).strip()
        self.ts = str(self.ts).strip()
        self.app = str(self.app or "").strip()
        self.instruction_orig = str(self.instruction_orig or "").strip()
        self.steps = sorted(self.steps, key=lambda s: s.step_idx)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def sort_key(self) -> tuple[str, str]:
        """Deterministic chronological sort key `(ts, episode_id)`."""
        return (self.ts, self.episode_id)

    def action_compact_history(self, up_to_step: int, window: int = 2) -> list[str]:
        """Return compact string representation of previous ground-truth actions in `[up_to_step - window, up_to_step)`."""
        if up_to_step <= 0 or window <= 0:
            return []
        prior = [s.action.to_compact_str() for s in self.steps if s.step_idx < up_to_step]
        return prior[-window:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "episode_id": self.episode_id,
            "ts": self.ts,
            "app": self.app,
            "instruction_orig": self.instruction_orig,
            "instruction_ambiguous": self.instruction_ambiguous,
            "instruction_explicit": self.instruction_explicit,
            "principle": self.principle,
            "scenario": self.scenario,
            "intent_class": self.intent_class,
            "user_profile": self.user_profile,
            "metadata": self.metadata,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self, ensure_ascii: bool = False) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=ensure_ascii, separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UnifiedEpisode:
        steps = [UnifiedStep.from_dict(s) for s in raw.get("steps", [])]
        return cls(
            user_id=str(raw["user_id"]),
            episode_id=str(raw["episode_id"]),
            ts=str(raw.get("ts", "")),
            app=str(raw.get("app", "")),
            instruction_orig=str(raw.get("instruction_orig", "")),
            steps=steps,
            instruction_ambiguous=raw.get("instruction_ambiguous"),
            instruction_explicit=raw.get("instruction_explicit"),
            principle=raw.get("principle"),
            scenario=raw.get("scenario"),
            intent_class=raw.get("intent_class"),
            user_profile=raw.get("user_profile"),
            metadata=dict(raw.get("metadata") or {}),
        )


def group_steps_into_episodes(steps: Iterable[UnifiedStep]) -> list[UnifiedEpisode]:
    """Group a flat sequence of `UnifiedStep` records into chronologically sorted `UnifiedEpisode` objects."""
    by_ep: dict[str, list[UnifiedStep]] = {}
    for step in steps:
        by_ep.setdefault(step.episode_id, []).append(step)

    episodes: list[UnifiedEpisode] = []
    for ep_id, ep_steps in by_ep.items():
        ep_steps_sorted = sorted(ep_steps, key=lambda s: s.step_idx)
        first = ep_steps_sorted[0]
        episodes.append(
            UnifiedEpisode(
                user_id=first.user_id,
                episode_id=ep_id,
                ts=first.ts,
                app=first.app,
                instruction_orig=first.instruction_orig,
                steps=ep_steps_sorted,
                instruction_ambiguous=first.instruction_ambiguous,
                instruction_explicit=first.instruction_explicit,
                principle=first.principle,
                scenario=first.scenario,
                intent_class=first.intent_class,
                metadata=dict(first.metadata),
            )
        )
    episodes.sort(key=lambda e: (e.user_id, e.ts, e.episode_id))
    return episodes


def write_steps_jsonl(steps: Iterable[UnifiedStep], path: str | Path) -> int:
    """Write `UnifiedStep` records to a UTF-8 JSONL file and return count written."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for step in steps:
            f.write(step.to_json(ensure_ascii=False) + "\n")
            count += 1
    return count


def read_steps_jsonl(path: str | Path) -> list[UnifiedStep]:
    """Load `UnifiedStep` records from a UTF-8 JSONL file."""
    in_path = Path(path)
    steps: list[UnifiedStep] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                steps.append(UnifiedStep.from_json(stripped))
    return steps
