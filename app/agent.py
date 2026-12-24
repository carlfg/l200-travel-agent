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

"""ADK 2.0 graph workflow definition for travel-flight-agent."""

from __future__ import annotations

import datetime
from typing import Any

from google.adk import Agent, Workflow
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.models import Gemini
from google.adk.workflow import DEFAULT_ROUTE, JoinNode, START
from google.genai import types

from app.app_utils.compaction import create_compaction_config
from app.app_utils.logging_config import configure_structured_logging
from app.app_utils.memory_plugin import (
    USER_PREFERENCE_STATE_KEY,
    AirlinePreferenceMemoryPlugin,
)
from app.app_utils.model_routing import (
    FAST_MODEL,
    REASONING_MODEL,
    ModelRoutingPlugin,
    get_fast_model_name,
    get_reasoning_model_name,
)
from app.app_utils.observability_plugin import FlightObservabilityPlugin
from app.flight_catalog import AIRLINES
from app.models import FlightRequestAnalysis
from app.nodes import (
    analyze_round_trip_pairs,
    check_intake_confidence,
    choose_preferred_airline_option,
    confirm_itinerary_booking,
    format_itinerary_report,
    format_schedule_conflict,
    guardrail_and_route,
    optimize_and_check_schedule,
    reject_non_flight_request,
    request_missing_details,
    route_model_tier,
    search_segment_options,
)

MODEL = REASONING_MODEL
FAST_TIER_MODEL = FAST_MODEL


def _build_intake_instruction(ctx: ReadonlyContext) -> str:
    """Build intake prompt with current date, learned airline preferences, and compacted history."""
    today = datetime.date.today().isoformat()

    learned_section = ""
    pref_profile = ctx.state.get(USER_PREFERENCE_STATE_KEY)
    if isinstance(pref_profile, dict) and pref_profile.get("top_airlines"):
        top_codes = [
            str(code) for code in pref_profile["top_airlines"] if str(code) in AIRLINES
        ]
        if top_codes:
            ranked_labels = ", ".join(
                f"{AIRLINES[c].name} ({c})" for c in top_codes[:3]
            )
            learned_section = (
                f"\nLEARNED USER AIRLINE PREFERENCES (most preferred first): {ranked_labels}.\n"
                "- If the user asks for 'my usual airline', 'my preferred airline', or "
                "'same airline as before', set `preferred_airline` to the #1 airline above.\n"
                "- Otherwise, leave `preferred_airline` as `null` when unspecified so the "
                "optimizer can compare the lowest-cost schedule alongside the preferred airline.\n"
            )

    compacted_section = ""
    session = getattr(ctx, "session", None)
    if session is not None and getattr(session, "events", None):
        for event in reversed(session.events):
            compaction = event.actions.compaction if event.actions else None
            if (
                compaction is not None
                and compaction.compacted_content is not None
                and compaction.compacted_content.parts
            ):
                summary_text = " ".join(
                    p.text for p in compaction.compacted_content.parts if p.text
                ).strip()
                if summary_text:
                    compacted_section = (
                        f"\nCOMPACTED PRIOR CONVERSATION CONTEXT:\n{summary_text}\n"
                    )
                break

    return f"""You are the strict intake classifier and structured parser for a flight scheduling workflow.
Today's date is {today}.{learned_section}{compacted_section}

CRITICAL SCOPE POLICY:
- ONLY accept requests asking to book, check, or schedule a SINGLE (one-way), ROUND-TRIP, or MULTI-LEGGED flight, and NOTHING ELSE.
- Set `is_flight_booking_request=false` and `trip_type="unsupported"` for:
  - General questions, greetings without a flight request, trivia, math, coding, weather, news, etc.
  - Non-flight travel (hotels, rental cars, trains, buses, cruises, sightseeing itineraries).
  - Non-booking flight questions (flight status, cancellations, refunds, baggage fees, loyalty points, airport info).
- If the user asks to book a flight AND ALSO asks for anything non-flight (e.g., a hotel, rental car, weather forecast, restaurant recommendations, or vacation activities):
  - Set `contains_non_flight_request=true`, list the extra items in `non_flight_topics`, and set `refusal_reason` clearly.

FLIGHT EXTRACTION RULES (only when the request is solely for flight booking/scheduling):
1. Classify `trip_type`:
   - `"one_way"` for a single flight segment.
   - `"round_trip"` for an outbound flight (A -> B) and a return flight (B -> A).
   - `"multi_leg"` for 2+ connected or sequential segments that are not a simple A->B / B->A round-trip.
2. Output ordered `segments`:
   - For a round-trip from A to B departing date1 and returning date2, ALWAYS output TWO segments:
     Segment 1: origin=A, destination=B, departure_date=date1
     Segment 2: origin=B, destination=A, departure_date=date2
   - Convert well-known city names to standard 3-letter IATA airport codes when unambiguous (e.g., San Francisco -> SFO, New York -> JFK, Chicago -> ORD, Los Angeles -> LAX, Denver -> DEN, Seattle -> SEA, Boston -> BOS, Atlanta -> ATL, Dallas -> DFW, Miami -> MIA, Washington DC -> IAD, London -> LHR, Paris -> CDG, Tokyo -> NRT).
   - Convert dates to ISO `YYYY-MM-DD`. If a month/day is given without a year, choose the next upcoming date on or after {today}. If no date is provided for a segment, leave `departure_date` as `""` and describe what is missing in `missing_details`.
   - Extract per-segment `preferred_airline` (exact airline name or 2-letter IATA code if stated for that segment or overall trip; otherwise `null`).
   - Extract per-segment `preferred_cabin_class` as one of `"economy"`, `"premium_economy"`, `"business"`, or `"first"` if stated for that segment or overall trip; otherwise `null`.
   - Extract `earliest_departure_time` in 24-hour `HH:MM` format ONLY if the user specified a departure time constraint (e.g., "after 2pm" -> `"14:00"`).
3. Escalation signal (`needs_complex_reasoning`):
   - Set `needs_complex_reasoning=true` ONLY if the prompt contains ambiguous relative dates, complex multi-leg rules, or conflicting constraints that should be re-parsed by the reasoning model tier; otherwise `false`.
"""


def create_fast_intake_agent() -> Agent:
    """Create the low-latency fast-tier intake agent for straightforward requests."""
    return Agent(
        name="fast_intake_agent",
        description=(
            "Fast-tier intake classifier and parser for simple single/round-trip "
            "flight requests and rapid out-of-scope screening."
        ),
        model=Gemini(
            model=get_fast_model_name(),
            retry_options=types.HttpRetryOptions(attempts=3),
        ),
        instruction=_build_intake_instruction,
        output_schema=FlightRequestAnalysis,
    )


def create_complex_intake_agent() -> Agent:
    """Create the high-reasoning intake agent for multi-leg and nuanced requests."""
    return Agent(
        name="complex_intake_agent",
        description=(
            "Reasoning-tier intake parser for multi-legged itineraries, mixed "
            "per-segment preferences, relative dates, and fast-tier escalations."
        ),
        model=Gemini(
            model=get_reasoning_model_name(),
            retry_options=types.HttpRetryOptions(attempts=3),
        ),
        instruction=_build_intake_instruction,
        output_schema=FlightRequestAnalysis,
    )


def create_intake_agent() -> Agent:
    """Backwards-compatible alias returning the reasoning-tier intake agent."""
    return create_complex_intake_agent()


def build_flight_workflow(
    *,
    intake_node: Any | None = None,
    fast_intake_node: Any | None = None,
    complex_intake_node: Any | None = None,
    workflow_name: str = "travel_flight_agent",
) -> Workflow:
    """Build and statically validate the ADK 2.0 multi-leg flight graph workflow.

    Graph topology:
        START
          -> route_model_tier (strategic fast vs. reasoning complexity router)
             |-- "fast"      -> fast_intake_agent (FAST_MODEL)
                                  -> check_intake_confidence
                                     |-- "escalate" -> complex_intake_agent
                                     |-- "continue" -> guardrail_and_route
             |-- "reasoning" -> complex_intake_agent (REASONING_MODEL)
                                  -> guardrail_and_route
          -> guardrail_and_route (deterministic scope & segment validator/router)
             |-- "reject"   -> reject_non_flight_request
             |-- "clarify"  -> request_missing_details
             |-- "schedule" -> (search_segment_options, analyze_round_trip_pairs) [parallel]
                                 -> join_flight_analysis [JoinNode]
                                 -> optimize_and_check_schedule
                                    |-- "feasible" -> choose_preferred_airline_option [HITL RequestInput]
                                                        -> confirm_itinerary_booking [HITL require_confirmation]
                                                        -> format_itinerary_report
                                    |-- "conflict" -> format_schedule_conflict
    """
    join_flight_analysis = JoinNode(
        name="join_flight_analysis",
        description="Synchronizes parallel segment flight search and round-trip pair analysis.",
    )

    if intake_node is not None:
        # Single-stub mode for deterministic unit tests supplying one intake node.
        intake_edges: list[Any] = [
            (START, route_model_tier, intake_node, guardrail_and_route),
        ]
    else:
        fast_intake = (
            fast_intake_node
            if fast_intake_node is not None
            else create_fast_intake_agent()
        )
        complex_intake = (
            complex_intake_node
            if complex_intake_node is not None
            else create_complex_intake_agent()
        )
        intake_edges = [
            (START, route_model_tier),
            (
                route_model_tier,
                {
                    "fast": fast_intake,
                    "reasoning": complex_intake,
                    DEFAULT_ROUTE: fast_intake,
                },
            ),
            (fast_intake, check_intake_confidence),
            (
                check_intake_confidence,
                {
                    "escalate": complex_intake,
                    "continue": guardrail_and_route,
                    DEFAULT_ROUTE: guardrail_and_route,
                },
            ),
            (complex_intake, guardrail_and_route),
        ]

    return Workflow(
        # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
        # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
        # manifest's value. Renaming the agent only here makes the two disagree, and
        # anything selecting traces by name stops finding this agent's.
        name=workflow_name,
        description=(
            "ADK 2.0 resumable graph workflow with strategic multi-model routing and "
            "Human-in-the-Loop pauses for checking and optimizing single, round-trip, "
            "and multi-legged flight schedules."
        ),
        edges=[
            *intake_edges,
            (
                guardrail_and_route,
                {
                    "reject": reject_non_flight_request,
                    "clarify": request_missing_details,
                    "schedule": (search_segment_options, analyze_round_trip_pairs),
                    DEFAULT_ROUTE: reject_non_flight_request,
                },
            ),
            (
                (search_segment_options, analyze_round_trip_pairs),
                join_flight_analysis,
                optimize_and_check_schedule,
            ),
            (
                optimize_and_check_schedule,
                {
                    "feasible": choose_preferred_airline_option,
                    "conflict": format_schedule_conflict,
                    DEFAULT_ROUTE: format_schedule_conflict,
                },
            ),
            (
                choose_preferred_airline_option,
                confirm_itinerary_booking,
                format_itinerary_report,
            ),
        ],
    )


configure_structured_logging()

root_agent = build_flight_workflow()


def create_flight_app(
    *,
    workflow: Workflow | None = None,
    observability_plugin: FlightObservabilityPlugin | None = None,
    model_routing_plugin: ModelRoutingPlugin | None = None,
    memory_plugin: AirlinePreferenceMemoryPlugin | None = None,
    compaction_config: EventsCompactionConfig | None = None,
    is_resumable: bool = True,
    app_name: str = "app",
) -> App:
    """Create the resumable ADK App with model routing, PII redaction, compaction, and HITL."""
    obs_plugin = (
        observability_plugin
        if observability_plugin is not None
        else FlightObservabilityPlugin(redact_user_messages=True)
    )
    routing_plugin = (
        model_routing_plugin
        if model_routing_plugin is not None
        else ModelRoutingPlugin()
    )
    mem_plugin = (
        memory_plugin
        if memory_plugin is not None
        else AirlinePreferenceMemoryPlugin()
    )
    effective_compaction = (
        compaction_config
        if compaction_config is not None
        else create_compaction_config()
    )
    return App(
        root_agent=workflow if workflow is not None else root_agent,
        name=app_name,
        plugins=[obs_plugin, routing_plugin, mem_plugin],
        events_compaction_config=effective_compaction,
        resumability_config=ResumabilityConfig(is_resumable=is_resumable),
    )


app = create_flight_app(workflow=root_agent)
