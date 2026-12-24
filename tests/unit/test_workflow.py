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

"""End-to-end tests for the ADK 2.0 travel-flight-agent graph workflow."""

from __future__ import annotations

import pytest
from google.adk import Runner
from google.adk.a2a.utils.agent_card_builder import AgentCardBuilder
from google.adk.apps import App
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import Workflow, node
from google.genai import types

from app.agent import app as production_app
from app.agent import build_flight_workflow, root_agent
from app.models import FlightRequestAnalysis, RequestedSegment


async def _run_workflow_with_stub_intake(
    analysis: FlightRequestAnalysis,
    prompt: str = "test prompt",
) -> tuple[str, dict]:
    """Execute the full ADK 2.0 Workflow graph via Runner with a stub intake node."""

    @node(name="stub_intake")
    def stub_intake(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return analysis

    workflow = build_flight_workflow(intake_node=stub_intake)
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="app", user_id="test_user")
    runner = Runner(
        app=App(root_agent=workflow, name="app"),
        session_service=session_service,
    )

    text_chunks: list[str] = []
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=prompt)]
        ),
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    text_chunks.append(part.text)

    updated_session = await session_service.get_session(
        app_name="app", user_id="test_user", session_id=session.id
    )
    state = dict(updated_session.state) if updated_session else {}
    return "\n".join(text_chunks), state


def test_production_workflow_graph_structure_and_exports() -> None:
    assert isinstance(root_agent, Workflow)
    assert root_agent.name == "travel_flight_agent"
    assert production_app.name == "app"
    assert production_app.root_agent is root_agent
    assert root_agent.graph is not None

    node_names = {n.name for n in root_agent.graph.nodes}
    expected_nodes = {
        "__START__",
        "route_model_tier",
        "fast_intake_agent",
        "check_intake_confidence",
        "complex_intake_agent",
        "guardrail_and_route",
        "reject_non_flight_request",
        "request_missing_details",
        "search_segment_options",
        "analyze_round_trip_pairs",
        "join_flight_analysis",
        "optimize_and_check_schedule",
        "choose_preferred_airline_option",
        "confirm_itinerary_booking",
        "format_itinerary_report",
        "format_schedule_conflict",
    }
    assert expected_nodes == node_names
    assert root_agent.graph._terminal_node_names == {
        "reject_non_flight_request",
        "request_missing_details",
        "format_itinerary_report",
        "format_schedule_conflict",
    }


@pytest.mark.asyncio
async def test_a2a_agent_card_builds_for_workflow() -> None:
    card = await AgentCardBuilder(agent=root_agent).build()
    assert card.name == "travel_flight_agent"
    assert len(card.skills) > 0


@pytest.mark.asyncio
async def test_workflow_rejects_non_flight_request() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=False,
        contains_non_flight_request=True,
        non_flight_topics=["hotel"],
        refusal_reason="Hotels are outside scope.",
        trip_type="unsupported",
    )
    text, state = await _run_workflow_with_stub_intake(
        analysis, prompt="Book a hotel in Paris for 3 nights."
    )
    assert state["guardrail_status"] == "reject"
    assert "single (one-way)" in text
    assert "round-trip" in text
    assert "multi-legged flights" in text
    assert "Hotels are outside scope." in text


@pytest.mark.asyncio
async def test_workflow_clarifies_incomplete_flight_request() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="one_way",
        segments=[RequestedSegment(origin="SFO", destination="JFK", departure_date="")],
    )
    text, state = await _run_workflow_with_stub_intake(
        analysis, prompt="Book a flight from SFO to JFK."
    )
    assert state["guardrail_status"] == "clarify"
    assert "missing departure date" in text


@pytest.mark.asyncio
async def test_workflow_executes_parallel_schedule_and_reports_layover_and_savings() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="DEN",
                departure_date="2027-05-15",
                preferred_cabin_class="economy",
            ),
            RequestedSegment(
                origin="DEN",
                destination="JFK",
                departure_date="2027-05-15",
                preferred_cabin_class="business",
            ),
            RequestedSegment(
                origin="JFK",
                destination="DEN",
                departure_date="2027-05-20",
                preferred_cabin_class="business",
            ),
            RequestedSegment(
                origin="DEN",
                destination="SFO",
                departure_date="2027-05-20",
                preferred_cabin_class="economy",
            ),
        ],
    )
    text, state = await _run_workflow_with_stub_intake(
        analysis,
        prompt="SFO->DEN->JFK on 2027-05-15, returning JFK->DEN->SFO on 2027-05-20.",
    )
    assert state["guardrail_status"] == "schedule"
    assert state["schedule_evaluation"]["feasible"] is True
    assert "Flight Schedule Check — Multi-Legged Flight" in text
    assert "Leg 1: SFO -> DEN" in text
    assert "Leg 2: DEN -> JFK" in text
    assert "Leg 3: JFK -> DEN" in text
    assert "Leg 4: DEN -> SFO" in text
    assert "Flight Length:" in text
    assert "Cost:" in text
    assert "Same-Day Airport Layover at DEN" in text
    assert "Same-Airline Round-Trip Savings:" in text


@pytest.mark.asyncio
async def test_workflow_routes_infeasible_schedule_to_conflict_node() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="one_way",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="LHR",
                departure_date="2027-05-15",
                preferred_airline="Southwest",
                preferred_cabin_class="first",
            )
        ],
    )
    text, state = await _run_workflow_with_stub_intake(
        analysis,
        prompt="Fly Southwest First Class from SFO to London on 2027-05-15.",
    )
    assert state["guardrail_status"] == "schedule"
    assert state["schedule_evaluation"]["feasible"] is False
    assert "Scheduling Conflict" in text
    assert "Southwest Airlines" in text
