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

"""History compaction configuration and travel-preference-preserving summarizer."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions, EventCompaction
from google.genai import types

from app.app_utils.logging_config import get_structured_logger, log_structured
from app.app_utils.pii_redaction import redact_pii
from app.flight_catalog import AIRLINES

_LOGGER = get_structured_logger("compaction")

FLIGHT_COMPACTION_PROMPT_TEMPLATE = (
    "You are compacting multi-turn conversation history for a flight scheduling workflow.\n"
    "Produce a concise summary preserving ONLY durable travel context:\n"
    "1. Preferred airlines mentioned or chosen by the user (with frequency).\n"
    "2. Recurring cabin class preferences and frequent origin/destination airports.\n"
    "3. Brief one-line recap of prior flight itineraries checked.\n"
    "Omit verbose itinerary tables, off-topic/rejected turns, and NEVER include any PII.\n\n"
    "{conversation_history}"
)


class FlightHistorySummarizer(BaseEventsSummarizer):
    """Domain-aware ADK event summarizer that preserves learned airline preferences.

    Deterministically extracts airline/cabin/route signals from older session
    events so verbose itinerary responses compact into a tiny, structured recap
    without losing the user's preferred carriers. Optionally delegates prose
    recap generation to an `LlmEventSummarizer` while keeping the deterministic
    preference header and falling back cleanly if the LLM is unavailable.
    """

    def __init__(
        self,
        *,
        llm_summarizer: LlmEventSummarizer | None = None,
    ) -> None:
        self._llm_summarizer = llm_summarizer

    def _extract_deterministic_summary(self, events: list[Event]) -> str:
        """Distill airline preferences, cabins, and trip summaries from events."""
        explicit_airlines: Counter[str] = Counter()
        selected_airlines: Counter[str] = Counter()
        cabin_counts: Counter[str] = Counter()
        trips: list[str] = []
        prior_compactions: list[str] = []

        for event in events:
            # Preserve key lines from any earlier compaction event in the window.
            if (
                event.actions
                and event.actions.compaction
                and event.actions.compaction.compacted_content
                and event.actions.compaction.compacted_content.parts
            ):
                prior_text = " ".join(
                    p.text
                    for p in event.actions.compaction.compacted_content.parts
                    if p.text
                ).strip()
                if prior_text:
                    prior_compactions.append(prior_text)

            output: Any = event.output
            if not isinstance(output, dict):
                continue

            # Guardrail validated segments (explicit preferences).
            validated = output.get("validated_request")
            if isinstance(validated, dict):
                segs = validated.get("segments") or []
                route_parts: list[str] = []
                for seg in segs:
                    if not isinstance(seg, dict):
                        continue
                    code = seg.get("preferred_airline_code")
                    if code:
                        explicit_airlines[str(code)] += 1
                    cabin = seg.get("preferred_cabin_class")
                    if cabin and seg.get("cabin_class_explicit"):
                        cabin_counts[str(cabin)] += 1
                    origin = seg.get("origin")
                    dest = seg.get("destination")
                    date = seg.get("departure_date")
                    if origin and dest:
                        route_parts.append(f"{origin}->{dest}({date})")
                if route_parts:
                    trips.append(f"{validated.get('trip_type', 'flight')}: {', '.join(route_parts)}")

            # Feasible evaluated schedules (selected carriers & totals).
            if output.get("feasible") is True and isinstance(output.get("legs"), list):
                for leg in output["legs"]:
                    if isinstance(leg, dict) and leg.get("airline_code"):
                        selected_airlines[str(leg["airline_code"])] += 1

        # Weighted score: explicit airline preferences (+3) + selected legs (+1).
        combined_scores: Counter[str] = Counter()
        for code, count in explicit_airlines.items():
            combined_scores[code] += count * 3
        for code, count in selected_airlines.items():
            combined_scores[code] += count

        lines: list[str] = ["[Compacted Travel History]"]
        if combined_scores:
            ranked = [
                f"{AIRLINES[code].name} ({code}, score={score})"
                if code in AIRLINES
                else f"{code} (score={score})"
                for code, score in combined_scores.most_common(5)
            ]
            lines.append(f"Preferred Airlines Observed: {', '.join(ranked)}")
        if cabin_counts:
            cabins = ", ".join(
                f"{cabin} ({count})" for cabin, count in cabin_counts.most_common(3)
            )
            lines.append(f"Preferred Cabins Observed: {cabins}")
        if trips:
            unique_trips = list(dict.fromkeys(trips))[-5:]
            lines.append(f"Prior Flight Checks: {'; '.join(unique_trips)}")
        elif prior_compactions:
            lines.append(prior_compactions[-1][:400])
        else:
            lines.append(f"Compacted {len(events)} prior conversation events.")

        return redact_pii("\n".join(lines)).text

    async def maybe_summarize_events(self, *, events: list[Event]) -> Event | None:
        """Compact a sliding window of events into a single EventCompaction."""
        if not events:
            return None

        deterministic_digest = self._extract_deterministic_summary(events)
        summary_text = deterministic_digest

        if self._llm_summarizer is not None:
            try:
                llm_event = await self._llm_summarizer.maybe_summarize_events(
                    events=events
                )
                if (
                    llm_event is not None
                    and llm_event.actions
                    and llm_event.actions.compaction
                    and llm_event.actions.compaction.compacted_content
                    and llm_event.actions.compaction.compacted_content.parts
                ):
                    llm_prose = " ".join(
                        p.text
                        for p in llm_event.actions.compaction.compacted_content.parts
                        if p.text
                    ).strip()
                    if llm_prose:
                        safe_prose = redact_pii(llm_prose).text
                        summary_text = f"{deterministic_digest}\nNotes: {safe_prose[:400]}"
            except Exception as exc:  # pylint: disable=broad-exception-caught
                log_structured(
                    _LOGGER,
                    logging.WARNING,
                    "LLM compaction summarizer failed; using deterministic preference digest",
                    event_type="history_compaction_fallback",
                    error_type=type(exc).__name__,
                )

        start_timestamp = events[0].timestamp
        end_timestamp = events[-1].timestamp

        compaction = EventCompaction(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            compacted_content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=summary_text)],
            ),
        )

        log_structured(
            _LOGGER,
            logging.INFO,
            f"Compacted {len(events)} session events into preference-preserving summary",
            event_type="history_compacted",
            compacted_event_count=len(events),
            summary_chars=len(summary_text),
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        return Event(
            author="user",
            invocation_id=Event.new_id(),
            actions=EventActions(compaction=compaction),
        )


def create_compaction_config(
    *,
    compaction_interval: int = 4,
    overlap_size: int = 1,
    llm_summarizer: LlmEventSummarizer | None = None,
    use_fast_llm_summarizer: bool = False,
) -> EventsCompactionConfig:
    """Create the default ADK 2.0 EventsCompactionConfig for travel-flight-agent.

    When `use_fast_llm_summarizer=True` (and no explicit `llm_summarizer` is
    passed), uses the low-cost FAST_MODEL tier via `LlmEventSummarizer` with
    deterministic preference-digest fallback.
    """
    effective_llm_summarizer = llm_summarizer
    if effective_llm_summarizer is None and use_fast_llm_summarizer:
        from google.adk.models import Gemini

        from app.app_utils.model_routing import get_fast_model_name

        effective_llm_summarizer = LlmEventSummarizer(
            llm=Gemini(model=get_fast_model_name()),
            prompt_template=FLIGHT_COMPACTION_PROMPT_TEMPLATE,
        )
    return EventsCompactionConfig(
        summarizer=FlightHistorySummarizer(llm_summarizer=effective_llm_summarizer),
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )
