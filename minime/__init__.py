"""MiniMe: Internalizing User Habits into a Tiny On-Device GUI Agent.

Top-level package uses lazy attribute exports so subpackages (`minime.data`,
`minime.eval`, `minime.agent`, `minime.relabel`, `minime.ask`, `minime.train`,
`minime.baselines`) can be imported independently without circular imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ActionType",
    "ActionValidationError",
    "AgentObservation",
    "BaseAgent",
    "BasePersonalizedGUIAgent",
    "GUIAction",
    "MiniMeAgent",
    "RouterDecision",
    "StepPrediction",
    "SwipeDirection",
    "parse_action",
]

if TYPE_CHECKING:
    from minime.agent.base import AgentObservation, BaseAgent, BasePersonalizedGUIAgent, StepPrediction
    from minime.agent.minime_agent import MiniMeAgent
    from minime.agent.schema import (
        ActionType,
        ActionValidationError,
        GUIAction,
        RouterDecision,
        SwipeDirection,
        parse_action,
    )


def __getattr__(name: str) -> Any:
    if name in {
        "ActionType",
        "ActionValidationError",
        "GUIAction",
        "RouterDecision",
        "SwipeDirection",
        "parse_action",
    }:
        from minime.agent import schema

        return getattr(schema, name)
    if name in {"AgentObservation", "BaseAgent", "BasePersonalizedGUIAgent", "StepPrediction"}:
        from minime.agent import base

        return getattr(base, name)
    if name == "MiniMeAgent":
        from minime.agent.minime_agent import MiniMeAgent

        return MiniMeAgent
    raise AttributeError(f"module 'minime' has no attribute {name!r}")
