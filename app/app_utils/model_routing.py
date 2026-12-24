# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strategic multi-model routing (fast vs. reasoning tiers) and ADK routing plugin."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Literal

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin

from app.app_utils.logging_config import get_structured_logger, log_structured
from app.flight_catalog import AIRLINES, CABIN_CLASS_ALIASES

ModelTier = Literal["fast", "reasoning"]

DEFAULT_FAST_MODEL = "gemini-2.5-flash"
DEFAULT_REASONING_MODEL = "gemini-4-hydrogen"

FAST_MODEL = os.getenv("FAST_MODEL", DEFAULT_FAST_MODEL)
REASONING_MODEL = os.getenv("REASONING_MODEL", DEFAULT_REASONING_MODEL)

_LOGGER = get_structured_logger("model_routing")

_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_MULTI_LEG_CUES_RE = re.compile(
    r"\b(multi[- ]?leg(?:ged)?|multi[- ]?city|open[- ]?jaw|stopover|layover|"
    r"then\s+fly|after\s+that|connecting\s+through|segment\s+\d|leg\s+[2-9])\b",
    re.IGNORECASE,
)
_RELATIVE_DATE_RE = re.compile(
    r"\b(tomorrow|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday)|following\s+(?:day|week|monday|tuesday|wednesday|thursday|"
    r"friday)|usual\s+airline|my\s+preferred\s+airline|same\s+airline\s+as\s+last)\b",
    re.IGNORECASE,
)
_ARROW_RE = re.compile(r"->|→")


@dataclass(frozen=True)
class ComplexityAssessment:
    """Deterministic complexity classification used for strategic model tier routing."""

    tier: ModelTier
    selected_model: str
    score: int
    reasons: list[str] = field(default_factory=list)


def get_fast_model_name() -> str:
    """Resolve the active fast-tier model name from environment or default."""
    return os.getenv("FAST_MODEL", FAST_MODEL)


def get_reasoning_model_name() -> str:
    """Resolve the active reasoning-tier model name from environment or default."""
    return os.getenv("REASONING_MODEL", REASONING_MODEL)


def analyze_prompt_complexity(
    prompt_text: str,
    *,
    has_compacted_history: bool = False,
) -> ComplexityAssessment:
    """Classify request complexity to route between fast and reasoning model tiers.

    Simple single/round-trip requests and obvious non-flight prompts route to
    the low-latency FAST_MODEL tier; multi-leg itineraries, mixed per-segment
    airline/cabin preferences, relative dates, or history-dependent prompts
    route to REASONING_MODEL.
    """
    text = (prompt_text or "").strip()
    lowered = text.lower()
    score = 0
    reasons: list[str] = []

    if _MULTI_LEG_CUES_RE.search(text):
        score += 3
        reasons.append("multi_leg_phrasing")

    arrow_count = len(_ARROW_RE.findall(text))
    if arrow_count >= 2:
        score += 3
        reasons.append(f"multi_segment_arrows({arrow_count})")

    iso_dates = _ISO_DATE_RE.findall(text)
    if len(iso_dates) >= 3:
        score += 2
        reasons.append(f"multiple_dates({len(iso_dates)})")

    if _RELATIVE_DATE_RE.search(text):
        score += 2
        reasons.append("relative_date_or_memory_reference")

    # Count distinct airlines mentioned (indicates per-segment airline rules).
    airlines_found: set[str] = set()
    for code, info in AIRLINES.items():
        if info.name.lower() in lowered or any(
            re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in info.aliases
        ):
            airlines_found.add(code)
    if len(airlines_found) >= 2:
        score += 2
        reasons.append(f"multiple_airlines({len(airlines_found)})")

    # Count distinct cabins mentioned (indicates per-segment cabin preferences).
    cabins_found: set[str] = set()
    for alias, canonical in CABIN_CLASS_ALIASES.items():
        if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", lowered):
            cabins_found.add(canonical)
    if len(cabins_found) >= 2:
        score += 2
        reasons.append(f"multiple_cabins({len(cabins_found)})")

    if len(text) > 180:
        score += 1
        reasons.append("long_prompt")

    if has_compacted_history:
        score += 1
        reasons.append("compacted_history_context")

    tier: ModelTier = "reasoning" if score >= 2 else "fast"
    selected_model = (
        get_reasoning_model_name() if tier == "reasoning" else get_fast_model_name()
    )
    if not reasons:
        reasons.append("simple_request")

    return ComplexityAssessment(
        tier=tier,
        selected_model=selected_model,
        score=score,
        reasons=reasons,
    )


class ModelRoutingPlugin(BasePlugin):
    """ADK plugin that enforces strategic model tiers and logs model routing telemetry."""

    def __init__(
        self,
        *,
        name: str = "model_routing_plugin",
        fast_model: str | None = None,
        reasoning_model: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(name=name)
        self._fast_model = fast_model
        self._reasoning_model = reasoning_model
        self._logger = logger or _LOGGER

    def _resolve_tier_for_agent(
        self, agent_name: str, state: dict
    ) -> tuple[ModelTier, str, str]:
        fast = self._fast_model or get_fast_model_name()
        reasoning = self._reasoning_model or get_reasoning_model_name()

        if agent_name == "fast_intake_agent":
            return "fast", fast, "graph_fast_tier_node"
        if agent_name == "complex_intake_agent":
            return "reasoning", reasoning, "graph_reasoning_tier_node"

        routing_state = state.get("model_routing")
        if isinstance(routing_state, dict) and routing_state.get("tier") in (
            "fast",
            "reasoning",
        ):
            tier: ModelTier = routing_state["tier"]
            return (
                tier,
                reasoning if tier == "reasoning" else fast,
                "state_complexity_assessment",
            )
        return "reasoning", reasoning, "default_reasoning_tier"

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Apply strategic model selection and emit structured model_routed telemetry."""
        agent_name = getattr(callback_context, "agent_name", "") or ""
        state = dict(callback_context.state) if callback_context.state is not None else {}
        tier, target_model, source = self._resolve_tier_for_agent(agent_name, state)

        previous_model = llm_request.model
        llm_request.model = target_model

        log_structured(
            self._logger,
            logging.INFO,
            f"Routed LLM call for '{agent_name}' to {tier} tier ({target_model})",
            event_type="model_routed",
            agent_name=agent_name,
            model_tier=tier,
            selected_model=target_model,
            previous_model=previous_model,
            routing_source=source,
        )
        return None
