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

"""ADK 2.0 plugin for async background memory persistence and airline preference learning."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.memory.base_memory_service import BaseMemoryService
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from app.app_utils.logging_config import get_structured_logger, log_structured
from app.app_utils.pii_redaction import redact_pii
from app.flight_catalog import AIRLINES

USER_PREFERENCE_STATE_KEY = "user:preferred_airlines"
_MEMORY_PROFILE_MARKER = "AIRLINE_PREFERENCE_PROFILE_JSON:"
_EXPLICIT_AIRLINE_WEIGHT = 3
_SELECTED_AIRLINE_WEIGHT = 1
_MEMORY_QUERY = "preferred airlines travel profile"


@dataclass
class _TurnPreferenceSignals:
    """Preference signals collected during a single workflow invocation."""

    explicit_airline_codes: list[str] = field(default_factory=list)
    selected_airline_codes: list[str] = field(default_factory=list)
    explicit_cabins: list[str] = field(default_factory=list)
    airports: list[str] = field(default_factory=list)
    had_valid_flight_request: bool = False
    paused_for_hitl: bool = False
    cancelled_by_user: bool = False


def empty_preference_profile() -> dict[str, Any]:
    """Return an empty canonical user airline preference profile."""
    return {
        "airline_scores": {},
        "top_airlines": [],
        "airline_names": {},
        "cabin_counts": {},
        "frequent_airports": [],
        "trips_analyzed": 0,
    }


def merge_preference_profile(
    existing: dict[str, Any] | None,
    signals: _TurnPreferenceSignals,
) -> dict[str, Any]:
    """Merge new turn signals into the user's airline preference profile."""
    profile = empty_preference_profile()
    if isinstance(existing, dict):
        profile["airline_scores"] = {
            str(k): int(v)
            for k, v in (existing.get("airline_scores") or {}).items()
            if isinstance(v, (int, float))
        }
        profile["cabin_counts"] = {
            str(k): int(v)
            for k, v in (existing.get("cabin_counts") or {}).items()
            if isinstance(v, (int, float))
        }
        profile["frequent_airports"] = list(existing.get("frequent_airports") or [])
        profile["trips_analyzed"] = int(existing.get("trips_analyzed") or 0)

    scores: dict[str, int] = profile["airline_scores"]
    explicit_set = set(signals.explicit_airline_codes)

    for code in signals.explicit_airline_codes:
        if code in AIRLINES:
            scores[code] = scores.get(code, 0) + _EXPLICIT_AIRLINE_WEIGHT

    # Credit selected carriers on segments without an explicit override.
    for code in signals.selected_airline_codes:
        if code in AIRLINES and code not in explicit_set:
            scores[code] = scores.get(code, 0) + _SELECTED_AIRLINE_WEIGHT

    cabin_counts: dict[str, int] = profile["cabin_counts"]
    for cabin in signals.explicit_cabins:
        cabin_counts[cabin] = cabin_counts.get(cabin, 0) + 1

    airports_seen = list(profile["frequent_airports"])
    for airport in signals.airports:
        if airport not in airports_seen:
            airports_seen.append(airport)
    profile["frequent_airports"] = airports_seen[-10:]

    if signals.had_valid_flight_request:
        profile["trips_analyzed"] += 1

    ranked_codes = sorted(
        scores.keys(),
        key=lambda c: (-scores[c], c),
    )
    profile["top_airlines"] = ranked_codes[:5]
    profile["airline_names"] = {
        code: AIRLINES[code].name for code in ranked_codes if code in AIRLINES
    }
    return profile


def _combine_profiles(
    base: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    """Combine two serialized preference profiles, keeping the highest score per airline."""
    merged = empty_preference_profile()
    scores: dict[str, int] = dict(base.get("airline_scores") or {})
    for code, score in (incoming.get("airline_scores") or {}).items():
        if code in AIRLINES and isinstance(score, (int, float)):
            scores[code] = max(scores.get(code, 0), int(score))

    cabins: dict[str, int] = dict(base.get("cabin_counts") or {})
    for cabin, count in (incoming.get("cabin_counts") or {}).items():
        if isinstance(count, (int, float)):
            cabins[cabin] = max(cabins.get(cabin, 0), int(count))

    airports = list(
        dict.fromkeys(
            list(base.get("frequent_airports") or [])
            + list(incoming.get("frequent_airports") or [])
        )
    )[-10:]

    ranked = sorted(scores.keys(), key=lambda c: (-scores[c], c))
    merged["airline_scores"] = scores
    merged["top_airlines"] = ranked[:5]
    merged["airline_names"] = {
        c: AIRLINES[c].name for c in ranked if c in AIRLINES
    }
    merged["cabin_counts"] = cabins
    merged["frequent_airports"] = airports
    merged["trips_analyzed"] = max(
        int(base.get("trips_analyzed") or 0),
        int(incoming.get("trips_analyzed") or 0),
    )
    return merged


def _parse_profile_from_memory_text(text: str) -> dict[str, Any] | None:
    """Extract structured JSON preference profile from a memory entry string."""
    idx = text.find(_MEMORY_PROFILE_MARKER)
    if idx != -1:
        raw_json = text[idx + len(_MEMORY_PROFILE_MARKER) :].strip()
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and "airline_scores" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: scan free-text memory entries for known airline names/codes.
    scores: dict[str, int] = {}
    lowered = text.lower()
    for code, info in AIRLINES.items():
        if info.name.lower() in lowered or re.search(
            rf"\b{re.escape(code.lower())}\b", lowered
        ):
            scores[code] = scores.get(code, 0) + 1
    if not scores:
        return None
    ranked = sorted(scores.keys(), key=lambda c: (-scores[c], c))
    return {
        "airline_scores": scores,
        "top_airlines": ranked[:5],
        "airline_names": {c: AIRLINES[c].name for c in ranked},
        "cabin_counts": {},
        "frequent_airports": [],
        "trips_analyzed": 1,
    }


def _format_memory_event(profile: dict[str, Any]) -> Event:
    """Create a PII-free distilled memory Event for long-term storage."""
    top_desc = ", ".join(
        f"{AIRLINES[c].name} ({c})"
        for c in profile.get("top_airlines", [])
        if c in AIRLINES
    )
    summary_text = redact_pii(
        f"User preferred airlines travel profile: {top_desc or 'none yet'}. "
        f"{_MEMORY_PROFILE_MARKER}{json.dumps(profile, sort_keys=True)}"
    ).text
    return Event(
        id=Event.new_id(),
        invocation_id=Event.new_id(),
        author="airline_preference_memory",
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=summary_text)],
        ),
    )


class AirlinePreferenceMemoryPlugin(BasePlugin):
    """Learns preferred airlines across turns and persists memory in background tasks."""

    def __init__(
        self,
        *,
        name: str = "airline_preference_memory_plugin",
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(name=name)
        self._logger = logger or get_structured_logger("memory")
        self._turn_signals: dict[str, _TurnPreferenceSignals] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    @property
    def pending_task_count(self) -> int:
        """Number of background memory tasks currently in flight."""
        return len(self._background_tasks)

    async def drain(self, *, timeout: float = 5.0) -> None:
        """Wait for all in-flight background memory tasks to finish (used on shutdown/tests)."""
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks)
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        """Hydrate user:preferred_airlines from long-term MemoryService on new sessions."""
        inv_id = invocation_context.invocation_id or "unknown"
        self._turn_signals[inv_id] = _TurnPreferenceSignals()

        session = invocation_context.session
        memory_service = invocation_context.memory_service
        if session is None or memory_service is None:
            return None

        existing = session.state.get(USER_PREFERENCE_STATE_KEY)
        if isinstance(existing, dict) and existing.get("top_airlines"):
            return None

        try:
            response = await memory_service.search_memory(
                app_name=session.app_name,
                user_id=session.user_id,
                query=_MEMORY_QUERY,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log_structured(
                self._logger,
                logging.WARNING,
                "Failed to hydrate airline preferences from memory service",
                event_type="memory_hydrate_failed",
                invocation_id=inv_id,
                session_id=session.id,
                error_type=type(exc).__name__,
            )
            return None

        hydrated = empty_preference_profile()
        hits = 0
        for entry in response.memories:
            if not entry.content or not entry.content.parts:
                continue
            text = " ".join(p.text for p in entry.content.parts if p.text).strip()
            parsed = _parse_profile_from_memory_text(text)
            if parsed is not None:
                hydrated = _combine_profiles(hydrated, parsed)
                hits += 1

        if hydrated["top_airlines"]:
            session.state[USER_PREFERENCE_STATE_KEY] = hydrated
            log_structured(
                self._logger,
                logging.INFO,
                "Hydrated user preferred airlines from long-term memory",
                event_type="memory_hydrated",
                invocation_id=inv_id,
                session_id=session.id,
                user_id=session.user_id,
                memory_hits=hits,
                top_airlines=hydrated["top_airlines"],
            )

        return None

    async def on_event_callback(
        self,
        *,
        invocation_context: InvocationContext,
        event: Event,
    ) -> Event | None:
        """Collect airline preference signals from validated requests and feasible schedules."""
        inv_id = invocation_context.invocation_id or "unknown"
        signals = self._turn_signals.setdefault(inv_id, _TurnPreferenceSignals())
        node_name = event.node_info.name if event.node_info else ""
        if event.long_running_tool_ids:
            signals.paused_for_hitl = True
        output = event.output
        if not isinstance(output, dict):
            return None

        if (
            node_name == "confirm_itinerary_booking"
            and output.get("error") == "This tool call is rejected."
        ):
            signals.cancelled_by_user = True
            return None

        if node_name in ("choose_preferred_airline_option", "confirm_itinerary_booking") and output.get("feasible") is True:
            # Update selected airlines if the human picked their preferred airline during HITL resume.
            signals.paused_for_hitl = False
            signals.selected_airline_codes = [
                str(leg["airline_code"])
                for leg in (output.get("legs") or [])
                if isinstance(leg, dict) and leg.get("airline_code")
            ]
            if not signals.had_valid_flight_request:
                signals.had_valid_flight_request = True
                for leg in output.get("legs") or []:
                    if isinstance(leg, dict):
                        for field_name in ("origin", "destination"):
                            if leg.get(field_name):
                                signals.airports.append(str(leg[field_name]))

        if node_name == "guardrail_and_route" and output.get("status") == "schedule":
            validated = output.get("validated_request")
            if isinstance(validated, dict):
                signals.had_valid_flight_request = True
                for seg in validated.get("segments") or []:
                    if not isinstance(seg, dict):
                        continue
                    pref_code = seg.get("preferred_airline_code")
                    if pref_code:
                        signals.explicit_airline_codes.append(str(pref_code))
                    if seg.get("cabin_class_explicit") and seg.get("preferred_cabin_class"):
                        signals.explicit_cabins.append(str(seg["preferred_cabin_class"]))
                    for field_name in ("origin", "destination"):
                        airport = seg.get(field_name)
                        if airport:
                            signals.airports.append(str(airport))

        if node_name == "optimize_and_check_schedule" and output.get("feasible") is True:
            for leg in output.get("legs") or []:
                if isinstance(leg, dict) and leg.get("airline_code"):
                    signals.selected_airline_codes.append(str(leg["airline_code"]))

        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        """Update user preference state and launch a non-blocking background memory write."""
        inv_id = invocation_context.invocation_id or "unknown"
        signals = self._turn_signals.pop(inv_id, None)
        session = invocation_context.session
        if (
            signals is None
            or session is None
            or not signals.had_valid_flight_request
            or signals.paused_for_hitl
            or signals.cancelled_by_user
        ):
            return

        updated_profile = merge_preference_profile(
            session.state.get(USER_PREFERENCE_STATE_KEY),
            signals,
        )
        session.state[USER_PREFERENCE_STATE_KEY] = updated_profile

        # Persist user-scoped state delta through session_service so subsequent
        # turns (including deep-copied sessions and VertexAiSessionService) see it.
        if invocation_context.session_service is not None:
            state_event = Event(
                id=Event.new_id(),
                invocation_id=inv_id,
                author="airline_preference_memory",
                actions=EventActions(
                    state_delta={USER_PREFERENCE_STATE_KEY: updated_profile}
                ),
            )
            await invocation_context.session_service.append_event(
                session=session,
                event=state_event,
            )

        memory_service = invocation_context.memory_service
        if memory_service is None:
            return

        # Schedule long-term memory persistence asynchronously so response latency is unaffected.
        task = asyncio.create_task(
            self._persist_memory_async(
                memory_service=memory_service,
                app_name=session.app_name,
                user_id=session.user_id,
                session_id=session.id,
                invocation_id=inv_id,
                profile=updated_profile,
                session_snapshot=session.model_copy(deep=True),
            ),
            name=f"memory_sync_{inv_id}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        log_structured(
            self._logger,
            logging.INFO,
            "Scheduled async background memory sync for learned airline preferences",
            event_type="memory_sync_scheduled",
            invocation_id=inv_id,
            session_id=session.id,
            top_airlines=updated_profile["top_airlines"],
            pending_tasks=len(self._background_tasks),
        )

    async def on_run_error_callback(
        self,
        *,
        invocation_context: InvocationContext,
        error: Exception,
    ) -> None:
        _ = error
        inv_id = invocation_context.invocation_id or "unknown"
        self._turn_signals.pop(inv_id, None)

    async def _persist_memory_async(
        self,
        *,
        memory_service: BaseMemoryService,
        app_name: str,
        user_id: str,
        session_id: str,
        invocation_id: str,
        profile: dict[str, Any],
        session_snapshot: Any,
    ) -> None:
        """Background coroutine persisting distilled airline preferences to MemoryService."""
        try:
            pref_event = _format_memory_event(profile)
            try:
                await memory_service.add_events_to_memory(
                    app_name=app_name,
                    user_id=user_id,
                    session_id=session_id,
                    events=[pref_event],
                )
            except NotImplementedError:
                await memory_service.add_session_to_memory(session_snapshot)

            log_structured(
                self._logger,
                logging.INFO,
                "Completed async background memory sync",
                event_type="memory_sync_completed",
                invocation_id=invocation_id,
                session_id=session_id,
                user_id=user_id,
                top_airlines=profile["top_airlines"],
                trips_analyzed=profile["trips_analyzed"],
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log_structured(
                self._logger,
                logging.ERROR,
                "Async background memory sync failed",
                event_type="memory_sync_failed",
                invocation_id=invocation_id,
                session_id=session_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
