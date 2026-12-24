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

"""ADK 2.0 observability plugin for PII redaction and intent-vs-outcome logging."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from app.app_utils.logging_config import get_structured_logger, log_structured
from app.app_utils.pii_redaction import redact_pii

_TERMINAL_NODES = frozenset(
    {
        "format_itinerary_report",
        "format_schedule_conflict",
        "reject_non_flight_request",
        "request_missing_details",
    }
)


@dataclass
class _InvocationAudit:
    """Mutable per-invocation audit record tracked across a single workflow run."""

    invocation_id: str
    session_id: str
    user_id: str
    started_at: float = field(default_factory=time.monotonic)
    prompt_preview: str = ""
    input_pii_redactions: dict[str, int] = field(default_factory=dict)
    nodes_visited: list[str] = field(default_factory=list)
    intent: dict[str, Any] = field(default_factory=lambda: {"category": "unknown"})
    guardrail_decision: str | None = None
    guardrail_reason: str = ""
    guardrail_issues: list[str] = field(default_factory=list)
    schedule_summary: dict[str, Any] | None = None
    terminal_node: str | None = None
    model_routing: dict[str, Any] | None = None
    paused_for_hitl: bool = False
    hitl_interrupt_ids: list[str] = field(default_factory=list)
    hitl_cancelled: bool = False
    error_type: str | None = None
    error_message: str | None = None


def _classify_fulfillment(
    intent_category: str,
    outcome_status: str,
) -> str:
    """Compare declared user intent against final workflow outcome."""
    if outcome_status == "error":
        return "error"
    if outcome_status == "paused_for_human_input":
        return "awaiting_human_input"
    if outcome_status == "cancelled_by_user":
        return "cancelled_by_user"
    if intent_category in ("non_flight", "mixed_request"):
        return (
            "correctly_rejected"
            if outcome_status == "rejected_out_of_scope"
            else "unexpected_outcome"
        )
    if intent_category == "flight_booking":
        if outcome_status in ("scheduled_feasible", "scheduled_with_warnings"):
            return "fulfilled"
        if outcome_status == "clarification_requested":
            return "needs_user_input"
        if outcome_status == "schedule_conflict":
            return "unfulfilled_conflict"
        return "unexpected_outcome"
    return "unknown"


def _derive_outcome_status(audit: _InvocationAudit) -> str:
    """Derive a canonical outcome label from workflow execution telemetry."""
    if audit.error_type is not None:
        return "error"
    if audit.paused_for_hitl and audit.terminal_node is None:
        return "paused_for_human_input"
    if audit.hitl_cancelled:
        return "cancelled_by_user"
    if audit.guardrail_decision == "reject" or audit.terminal_node == "reject_non_flight_request":
        return "rejected_out_of_scope"
    if audit.guardrail_decision == "clarify" or audit.terminal_node == "request_missing_details":
        return "clarification_requested"
    if audit.schedule_summary is not None:
        if audit.schedule_summary.get("feasible"):
            if audit.schedule_summary.get("warning_count", 0) > 0:
                return "scheduled_with_warnings"
            return "scheduled_feasible"
        return "schedule_conflict"
    if audit.terminal_node == "format_schedule_conflict":
        return "schedule_conflict"
    if audit.terminal_node == "format_itinerary_report":
        return "scheduled_feasible"
    return "completed_unknown"


class FlightObservabilityPlugin(BasePlugin):
    """ADK plugin enforcing pre-LLM PII redaction and structured intent/outcome logging."""

    def __init__(
        self,
        *,
        name: str = "flight_observability_plugin",
        redact_user_messages: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(name=name)
        self._redact_user_messages = redact_user_messages
        self._logger = logger or get_structured_logger("observability")
        self._audits: dict[str, _InvocationAudit] = {}

    def _get_or_create_audit(
        self, invocation_context: InvocationContext
    ) -> _InvocationAudit:
        inv_id = invocation_context.invocation_id or "unknown"
        audit = self._audits.get(inv_id)
        if audit is None:
            session = getattr(invocation_context, "session", None)
            audit = _InvocationAudit(
                invocation_id=inv_id,
                session_id=getattr(session, "id", "") or "",
                user_id=getattr(session, "user_id", "") or "",
            )
            self._audits[inv_id] = audit
        return audit

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Scrub PII from incoming user prompts before LLM inference and log receipt."""
        audit = self._get_or_create_audit(invocation_context)
        parts = user_message.parts or []
        redacted_parts: list[types.Part] = []
        preview_chunks: list[str] = []
        combined_counts: dict[str, int] = {}
        modified = False

        for part in parts:
            if part.text is not None:
                result = redact_pii(part.text)
                for cat, count in result.counts.items():
                    combined_counts[cat] = combined_counts.get(cat, 0) + count
                if result.redacted_total > 0 and self._redact_user_messages:
                    modified = True
                    redacted_parts.append(
                        part.model_copy(update={"text": result.text})
                    )
                else:
                    redacted_parts.append(part)
                preview_chunks.append(result.text)
            else:
                redacted_parts.append(part)

        audit.input_pii_redactions = combined_counts
        joined_preview = " ".join(preview_chunks).strip()
        audit.prompt_preview = (
            f"{joined_preview[:237]}..."
            if len(joined_preview) > 240
            else joined_preview
        )

        log_structured(
            self._logger,
            logging.INFO,
            "Received user request for flight workflow",
            event_type="request_received",
            invocation_id=audit.invocation_id,
            session_id=audit.session_id,
            prompt_preview=audit.prompt_preview,
            pii_redacted=bool(combined_counts and self._redact_user_messages),
            pii_redaction_counts=combined_counts,
        )

        if modified:
            return types.Content(role=user_message.role, parts=redacted_parts)
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        """Ensure an audit record exists at the start of every invocation."""
        self._get_or_create_audit(invocation_context)
        return None

    async def on_event_callback(
        self,
        *,
        invocation_context: InvocationContext,
        event: Event,
    ) -> Event | None:
        """Capture structured intent classification, route transitions, and schedule metrics."""
        audit = self._get_or_create_audit(invocation_context)
        node_name = event.node_info.name if event.node_info else ""
        root_name = getattr(invocation_context.agent, "name", "")

        if node_name and node_name != root_name:
            if not audit.nodes_visited or audit.nodes_visited[-1] != node_name:
                audit.nodes_visited.append(node_name)

        # Track HITL execution pauses (RequestInput / require_confirmation interrupts).
        if event.long_running_tool_ids:
            interrupt_ids = sorted(event.long_running_tool_ids)
            audit.paused_for_hitl = True
            for iid in interrupt_ids:
                if iid not in audit.hitl_interrupt_ids:
                    audit.hitl_interrupt_ids.append(iid)
            log_structured(
                self._logger,
                logging.INFO,
                f"Workflow paused for Human-in-the-Loop input at '{node_name}'",
                event_type="hitl_pause_requested",
                invocation_id=audit.invocation_id,
                session_id=audit.session_id,
                node=node_name,
                interrupt_ids=interrupt_ids,
            )

        # Capture strategic model routing decisions from state deltas.
        if event.actions and event.actions.state_delta:
            routing = event.actions.state_delta.get("model_routing")
            if isinstance(routing, dict):
                audit.model_routing = routing

        output = event.output
        if isinstance(output, dict):
            if (
                node_name == "confirm_itinerary_booking"
                and output.get("error") == "This tool call is rejected."
            ):
                audit.hitl_cancelled = True
            # 1. Capture parsed user intent from the intake node (LLM or test stub).
            if "is_flight_booking_request" in output and "trip_type" in output:
                is_booking = bool(output.get("is_flight_booking_request"))
                has_non_flight = bool(output.get("contains_non_flight_request")) or bool(
                    output.get("non_flight_topics")
                )
                if is_booking and has_non_flight:
                    category = "mixed_request"
                elif is_booking:
                    category = "flight_booking"
                else:
                    category = "non_flight"

                segments = output.get("segments") or []
                routes = [
                    f"{s.get('origin', '?')}->{s.get('destination', '?')}"
                    for s in segments
                    if isinstance(s, dict)
                ]
                airline_prefs = [
                    s.get("preferred_airline")
                    for s in segments
                    if isinstance(s, dict)
                ]
                cabin_prefs = [
                    s.get("preferred_cabin_class")
                    for s in segments
                    if isinstance(s, dict)
                ]
                audit.intent = {
                    "category": category,
                    "is_flight_booking_request": is_booking,
                    "contains_non_flight_request": has_non_flight,
                    "trip_type": output.get("trip_type", "unsupported"),
                    "segment_count": len(segments),
                    "requested_routes": routes,
                    "airline_preferences": airline_prefs,
                    "cabin_preferences": cabin_prefs,
                    "non_flight_topics": list(output.get("non_flight_topics") or []),
                    "missing_details": list(output.get("missing_details") or []),
                }

            # 2. Capture deterministic guardrail decision and log intent classification.
            if node_name == "guardrail_and_route" and "status" in output:
                audit.guardrail_decision = str(output["status"])
                audit.guardrail_reason = str(output.get("reason") or "")
                audit.guardrail_issues = list(output.get("issues") or [])
                validated = output.get("validated_request")
                if isinstance(validated, dict):
                    audit.intent["canonical_trip_type"] = validated.get("trip_type")
                    norm_segs = validated.get("segments") or []
                    audit.intent["normalized_routes"] = [
                        f"{s.get('origin')}->{s.get('destination')} ({s.get('departure_date')})"
                        for s in norm_segs
                        if isinstance(s, dict)
                    ]

                log_structured(
                    self._logger,
                    logging.INFO,
                    f"Classified request intent and routed to '{audit.guardrail_decision}'",
                    event_type="intent_classified",
                    invocation_id=audit.invocation_id,
                    session_id=audit.session_id,
                    intent=audit.intent,
                    guardrail_decision=audit.guardrail_decision,
                    guardrail_reason=audit.guardrail_reason,
                    guardrail_issues=audit.guardrail_issues,
                )

            # 3. Capture schedule check & optimization results.
            if node_name == "optimize_and_check_schedule" and "feasible" in output:
                rt_summary = output.get("round_trip_summary") or {}
                audit.schedule_summary = {
                    "feasible": bool(output.get("feasible")),
                    "trip_type": output.get("trip_type"),
                    "leg_count": len(output.get("legs") or []),
                    "same_day_layover_count": len(output.get("same_day_layovers") or []),
                    "total_flight_minutes": output.get("total_flight_minutes", 0),
                    "total_same_day_layover_minutes": output.get(
                        "total_same_day_layover_minutes", 0
                    ),
                    "total_cost_usd": output.get("total_cost_usd", 0.0),
                    "round_trip_applied": bool(rt_summary.get("applied")),
                    "round_trip_savings_usd": rt_summary.get("total_savings_usd", 0.0),
                    "warning_count": len(output.get("warnings") or []),
                    "conflict_reasons": list(output.get("conflict_reasons") or []),
                }

                log_structured(
                    self._logger,
                    logging.INFO if audit.schedule_summary["feasible"] else logging.WARNING,
                    "Evaluated multi-leg flight schedule",
                    event_type="schedule_evaluated",
                    invocation_id=audit.invocation_id,
                    session_id=audit.session_id,
                    schedule=audit.schedule_summary,
                )

        if node_name in _TERMINAL_NODES:
            audit.terminal_node = node_name

        return None

    async def on_run_error_callback(
        self,
        *,
        invocation_context: InvocationContext,
        error: Exception,
    ) -> None:
        """Emit an error outcome audit record when the workflow raises an unhandled error."""
        inv_id = invocation_context.invocation_id or "unknown"
        audit = self._audits.pop(inv_id, None) or _InvocationAudit(
            invocation_id=inv_id,
            session_id=getattr(getattr(invocation_context, "session", None), "id", "") or "",
            user_id=getattr(getattr(invocation_context, "session", None), "user_id", "") or "",
        )
        audit.error_type = type(error).__name__
        audit.error_message = str(error)
        self._emit_outcome_log(audit, level=logging.ERROR)

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        """Emit the final correlated intent-vs-outcome audit record."""
        inv_id = invocation_context.invocation_id or "unknown"
        audit = self._audits.pop(inv_id, None)
        if audit is None:
            return
        self._emit_outcome_log(audit, level=logging.INFO)

    def _emit_outcome_log(self, audit: _InvocationAudit, *, level: int) -> None:
        duration_ms = round((time.monotonic() - audit.started_at) * 1000.0, 2)
        outcome_status = _derive_outcome_status(audit)
        intent_category = str(audit.intent.get("category", "unknown"))
        fulfillment_status = _classify_fulfillment(intent_category, outcome_status)

        outcome: dict[str, Any] = {
            "status": outcome_status,
            "terminal_node": audit.terminal_node,
            "guardrail_decision": audit.guardrail_decision,
        }
        if audit.guardrail_reason:
            outcome["reason"] = audit.guardrail_reason
        if audit.guardrail_issues:
            outcome["issues"] = audit.guardrail_issues
        if audit.schedule_summary is not None:
            outcome["schedule"] = audit.schedule_summary
        if audit.error_type is not None:
            outcome["error_type"] = audit.error_type
            outcome["error_message"] = audit.error_message
        if audit.hitl_interrupt_ids:
            outcome["hitl_interrupt_ids"] = audit.hitl_interrupt_ids

        log_structured(
            self._logger,
            level,
            f"Workflow completed: intent={intent_category} outcome={outcome_status} "
            f"fulfillment={fulfillment_status}",
            event_type="invocation_outcome",
            invocation_id=audit.invocation_id,
            session_id=audit.session_id,
            user_id=audit.user_id,
            duration_ms=duration_ms,
            intent=audit.intent,
            outcome=outcome,
            fulfillment_status=fulfillment_status,
            model_routing=audit.model_routing,
            nodes_visited=audit.nodes_visited,
            pii_redaction={
                "applied": bool(audit.input_pii_redactions and self._redact_user_messages),
                "counts": audit.input_pii_redactions,
                "total_redacted": sum(audit.input_pii_redactions.values()),
            },
        )
