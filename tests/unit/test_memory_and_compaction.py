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

"""Tests for history compaction, async background memory tasks, and Option A airline highlighting."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import pytest
from google.adk import Runner
from google.adk.cli.service_registry import get_service_registry
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions, EventCompaction
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import node
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types

from app.agent import (
    _build_intake_instruction,
    build_flight_workflow,
    create_flight_app,
)
from app.agent import app as production_app
from app.app_utils import services
from app.app_utils.compaction import FlightHistorySummarizer, create_compaction_config
from app.app_utils.memory_plugin import (
    USER_PREFERENCE_STATE_KEY,
    AirlinePreferenceMemoryPlugin,
)
from app.app_utils.observability_plugin import FlightObservabilityPlugin
from app.models import FlightRequestAnalysis, RequestedSegment


class _GatedInMemoryMemoryService(InMemoryMemoryService):
    """InMemoryMemoryService whose writes wait on an asyncio.Event to prove non-blocking tasks."""

    def __init__(self) -> None:
        super().__init__()
        self.write_started = asyncio.Event()
        self.allow_write_finish = asyncio.Event()

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.write_started.set()
        await self.allow_write_finish.wait()
        await super().add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=events,
            session_id=session_id,
            custom_metadata=custom_metadata,
        )


def test_production_app_wires_compaction_memory_plugin_and_shared_service() -> None:
    assert production_app.events_compaction_config is not None
    assert isinstance(
        production_app.events_compaction_config.summarizer, FlightHistorySummarizer
    )
    assert production_app.events_compaction_config.compaction_interval == 4
    assert production_app.events_compaction_config.overlap_size == 1

    plugin_types = {type(p) for p in production_app.plugins}
    assert FlightObservabilityPlugin in plugin_types
    assert AirlinePreferenceMemoryPlugin in plugin_types

    mem_service = services.get_memory_service()
    assert mem_service is not None
    resolved = get_service_registry().create_memory_service(services.MEMORY_SERVICE_URI)
    assert resolved is mem_service


@pytest.mark.asyncio
async def test_sliding_window_compaction_preserves_preferred_airlines() -> None:
    turn_analyses = iter(
        [
            FlightRequestAnalysis(
                is_flight_booking_request=True,
                trip_type="one_way",
                segments=[
                    RequestedSegment(
                        origin="SFO",
                        destination="JFK",
                        departure_date="2027-05-10",
                        preferred_airline="Delta",
                        preferred_cabin_class="business",
                    )
                ],
            ),
            FlightRequestAnalysis(
                is_flight_booking_request=True,
                trip_type="round_trip",
                segments=[
                    RequestedSegment(
                        origin="SFO",
                        destination="ORD",
                        departure_date="2027-06-01",
                        preferred_airline="Delta",
                        preferred_cabin_class="economy",
                    ),
                    RequestedSegment(
                        origin="ORD",
                        destination="SFO",
                        departure_date="2027-06-05",
                        preferred_airline="Delta",
                        preferred_cabin_class="economy",
                    ),
                ],
            ),
        ]
    )

    @node(name="stub_intake")
    def stub_intake(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return next(turn_analyses)

    memory_plugin = AirlinePreferenceMemoryPlugin()
    workflow = build_flight_workflow(intake_node=stub_intake)
    adk_app = create_flight_app(
        workflow=workflow,
        memory_plugin=memory_plugin,
        compaction_config=create_compaction_config(
            compaction_interval=2,
            overlap_size=1,
        ),
    )

    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    session = await session_service.create_session(app_name="app", user_id="traveler_1")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    for prompt in (
        "Book SFO to JFK on Delta business 2027-05-10. Contact jane@example.com",
        "Book SFO to ORD round trip on Delta 2027-06-01 to 2027-06-05",
    ):
        async for _ in runner.run_async(
            user_id="traveler_1",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text=prompt)]
            ),
        ):
            pass

    await memory_plugin.drain()

    updated = await session_service.get_session(
        app_name="app", user_id="traveler_1", session_id=session.id
    )
    assert updated is not None
    compaction_events = [
        ev for ev in updated.events if ev.actions and ev.actions.compaction is not None
    ]
    assert len(compaction_events) >= 1

    compacted_content = compaction_events[-1].actions.compaction.compacted_content
    assert compacted_content is not None and compacted_content.parts
    summary_text = " ".join(p.text for p in compacted_content.parts if p.text)
    assert "Delta Air Lines (DL" in summary_text
    assert "Prior Flight Checks:" in summary_text
    assert "jane@example.com" not in summary_text


@pytest.mark.asyncio
async def test_memory_persistence_runs_as_non_blocking_background_task() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="one_way",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="DEN",
                departure_date="2027-07-01",
                preferred_airline="United",
                preferred_cabin_class="economy",
            )
        ],
    )

    @node(name="stub_intake")
    def stub_intake(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return analysis

    memory_plugin = AirlinePreferenceMemoryPlugin()
    workflow = build_flight_workflow(intake_node=stub_intake)
    adk_app = create_flight_app(workflow=workflow, memory_plugin=memory_plugin)

    session_service = InMemorySessionService()
    gated_memory = _GatedInMemoryMemoryService()
    session = await session_service.create_session(app_name="app", user_id="async_user")
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=gated_memory,
    )

    outputs: list[str] = []
    async for ev in runner.run_async(
        user_id="async_user",
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book SFO to DEN on United 2027-07-01")],
        ),
    ):
        if ev.content and ev.content.parts:
            outputs.extend(p.text for p in ev.content.parts if p.text)

    # User already received the full response while background memory write is still gated.
    assert any("United Airlines" in text for text in outputs)
    assert memory_plugin.pending_task_count == 1
    await asyncio.wait_for(gated_memory.write_started.wait(), timeout=2.0)

    # Release the gate and drain cleanly.
    gated_memory.allow_write_finish.set()
    await memory_plugin.drain()
    assert memory_plugin.pending_task_count == 0

    found = await gated_memory.search_memory(
        app_name="app", user_id="async_user", query="preferred airlines"
    )
    assert len(found.memories) >= 1
    joined = " ".join(
        p.text
        for m in found.memories
        if m.content and m.content.parts
        for p in m.content.parts
        if p.text
    )
    assert "United Airlines (UA)" in joined


@pytest.mark.asyncio
async def test_cross_session_hydration_and_option_a_preferred_airline_comparison() -> None:
    shared_memory = InMemoryMemoryService()

    # --- Session 1: User repeatedly prefers Delta (DL) ---
    @node(name="stub_intake_s1")
    def stub_intake_s1(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="round_trip",
            segments=[
                RequestedSegment(
                    origin="SFO",
                    destination="JFK",
                    departure_date="2027-08-01",
                    preferred_airline="Delta",
                    preferred_cabin_class="economy",
                ),
                RequestedSegment(
                    origin="JFK",
                    destination="SFO",
                    departure_date="2027-08-05",
                    preferred_airline="Delta",
                    preferred_cabin_class="economy",
                ),
            ],
        )

    plugin_1 = AirlinePreferenceMemoryPlugin()
    app_1 = create_flight_app(
        workflow=build_flight_workflow(intake_node=stub_intake_s1),
        memory_plugin=plugin_1,
    )
    ss_1 = InMemorySessionService()
    s1 = await ss_1.create_session(app_name="app", user_id="loyal_delta_user")
    runner_1 = Runner(app=app_1, session_service=ss_1, memory_service=shared_memory)

    async for _ in runner_1.run_async(
        user_id="loyal_delta_user",
        session_id=s1.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book SFO to JFK round trip on Delta")],
        ),
    ):
        pass
    await plugin_1.drain()

    # --- Session 2: Brand-new session & session service, unspecified airline ---
    @node(name="stub_intake_s2")
    def stub_intake_s2(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="round_trip",
            segments=[
                RequestedSegment(
                    origin="LAX",
                    destination="ORD",
                    departure_date="2027-09-10",
                    preferred_airline=None,
                    preferred_cabin_class="economy",
                ),
                RequestedSegment(
                    origin="ORD",
                    destination="LAX",
                    departure_date="2027-09-14",
                    preferred_airline=None,
                    preferred_cabin_class="economy",
                ),
            ],
        )

    plugin_2 = AirlinePreferenceMemoryPlugin()
    app_2 = create_flight_app(
        workflow=build_flight_workflow(intake_node=stub_intake_s2),
        memory_plugin=plugin_2,
    )
    ss_2 = InMemorySessionService()
    s2 = await ss_2.create_session(app_name="app", user_id="loyal_delta_user")
    runner_2 = Runner(app=app_2, session_service=ss_2, memory_service=shared_memory)

    s2_texts: list[str] = []
    paused_inv_id: str | None = None
    paused_interrupt_id: str | None = None
    async for ev in runner_2.run_async(
        user_id="loyal_delta_user",
        session_id=s2.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book LAX to ORD round trip")],
        ),
    ):
        paused_inv_id = ev.invocation_id
        if ev.long_running_tool_ids:
            paused_interrupt_id = next(iter(ev.long_running_tool_ids))
        if ev.content and ev.content.parts:
            s2_texts.extend(p.text for p in ev.content.parts if p.text)

    # Option A HITL pause asks traveler whether to keep lowest_cost or switch to Delta.
    assert paused_interrupt_id == "preferred_airline_choice"
    assert paused_inv_id is not None

    async for ev in runner_2.run_async(
        user_id="loyal_delta_user",
        session_id=s2.id,
        invocation_id=paused_inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                create_request_input_response(
                    paused_interrupt_id, {"choice": "lowest_cost"}
                )
            ],
        ),
    ):
        if ev.content and ev.content.parts:
            s2_texts.extend(p.text for p in ev.content.parts if p.text)
    await plugin_2.drain()

    report = "\n".join(s2_texts)
    final_s2 = await ss_2.get_session(
        app_name="app", user_id="loyal_delta_user", session_id=s2.id
    )
    assert final_s2 is not None
    eval_data = final_s2.state["schedule_evaluation"]

    # Learned preference hydrated from MemoryService across sessions!
    assert "DL" in eval_data["learned_preferred_airlines"]
    comparison = eval_data["preferred_airline_comparison"]
    assert comparison is not None
    assert comparison["airline_code"] == "DL"
    assert comparison["feasible"] is True
    # Option A keeps lowest-cost carrier as primary and shows Delta comparison.
    assert eval_data["legs"][0]["airline_code"] != "DL"
    assert comparison["already_selected"] is False
    assert comparison["total_cost_usd"] > eval_data["total_cost_usd"]
    assert comparison["cost_difference_usd"] > 0
    assert comparison["round_trip_applied"] is True
    assert "### Your Preferred Airline Highlight" in report
    assert "Your Preferred Airline Option (Delta Air Lines `DL`)" in report
    assert "vs. lowest-cost option" in report


@pytest.mark.asyncio
async def test_option_a_badges_leg_when_preferred_airline_is_already_selected() -> None:
    @node(name="stub_intake_wn")
    def stub_intake_wn(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="round_trip",
            segments=[
                RequestedSegment(origin="SFO", destination="LAX", departure_date="2027-09-01"),
                RequestedSegment(origin="LAX", destination="SFO", departure_date="2027-09-03"),
            ],
        )

    plugin = AirlinePreferenceMemoryPlugin()
    adk_app = create_flight_app(
        workflow=build_flight_workflow(intake_node=stub_intake_wn),
        memory_plugin=plugin,
    )
    ss = InMemorySessionService()
    session = await ss.create_session(
        app_name="app",
        user_id="as_fan",
        state={
            USER_PREFERENCE_STATE_KEY: {
                "airline_scores": {"AS": 9},
                "top_airlines": ["AS"],
                "airline_names": {"AS": "Alaska Airlines"},
                "cabin_counts": {},
                "frequent_airports": ["SFO", "LAX"],
                "trips_analyzed": 3,
            }
        },
    )
    runner = Runner(
        app=adk_app,
        session_service=ss,
        memory_service=InMemoryMemoryService(),
    )

    chunks: list[str] = []
    async for ev in runner.run_async(
        user_id="as_fan",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text="SFO to LAX round trip")]
        ),
    ):
        if ev.content and ev.content.parts:
            chunks.extend(p.text for p in ev.content.parts if p.text)
    await plugin.drain()

    report = "\n".join(chunks)
    assert "★ *Your Preferred Airline*" in report
    assert "### Your Preferred Airline Highlight" in report
    assert "already flies your preferred airline, Alaska Airlines (AS)" in report


def test_intake_instruction_injects_learned_airlines_and_compacted_summary() -> None:
    compaction_event = Event(
        author="user",
        invocation_id="comp-1",
        actions=EventActions(
            compaction=EventCompaction(
                start_timestamp=1.0,
                end_timestamp=2.0,
                compacted_content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="[Compacted Travel History]\nPreferred Airlines Observed: United Airlines (UA, score=6)"
                        )
                    ],
                ),
            )
        ),
    )
    fake_ctx = SimpleNamespace(
        state={
            USER_PREFERENCE_STATE_KEY: {
                "top_airlines": ["UA", "DL"],
            }
        },
        session=SimpleNamespace(events=[compaction_event]),
    )
    instruction = _build_intake_instruction(fake_ctx)  # type: ignore[arg-type]
    assert "LEARNED USER AIRLINE PREFERENCES" in instruction
    assert "United Airlines (UA), Delta Air Lines (DL)" in instruction
    assert "COMPACTED PRIOR CONVERSATION CONTEXT:" in instruction
    assert "Preferred Airlines Observed: United Airlines (UA, score=6)" in instruction
