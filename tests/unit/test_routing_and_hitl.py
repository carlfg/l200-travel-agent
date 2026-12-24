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

"""Tests for strategic multi-model routing and ADK 2.0 HITL execution pauses."""

from __future__ import annotations

import io
import json
import logging
from types import SimpleNamespace

import pytest
from google.adk import Runner
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import node
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types

from app.agent import (
    build_flight_workflow,
    create_complex_intake_agent,
    create_fast_intake_agent,
    create_flight_app,
)
from app.agent import app as production_app
from app.app_utils.hitl import CARRIER_CHOICE_INTERRUPT_ID
from app.app_utils.logging_config import StructuredJsonFormatter
from app.app_utils.memory_plugin import (
    USER_PREFERENCE_STATE_KEY,
    AirlinePreferenceMemoryPlugin,
)
from app.app_utils.model_routing import (
    DEFAULT_FAST_MODEL,
    DEFAULT_REASONING_MODEL,
    ModelRoutingPlugin,
    analyze_prompt_complexity,
)
from app.app_utils.observability_plugin import FlightObservabilityPlugin
from app.models import FlightRequestAnalysis, RequestedSegment


def test_production_app_enables_resumability_and_distinct_model_tiers() -> None:
    assert production_app.resumability_config is not None
    assert production_app.resumability_config.is_resumable is True
    assert any(isinstance(p, ModelRoutingPlugin) for p in production_app.plugins)

    fast_agent = create_fast_intake_agent()
    complex_agent = create_complex_intake_agent()
    assert fast_agent.model.model == DEFAULT_FAST_MODEL  # type: ignore[union-attr]
    assert complex_agent.model.model == DEFAULT_REASONING_MODEL  # type: ignore[union-attr]
    assert fast_agent.model.model != complex_agent.model.model  # type: ignore[union-attr]


def test_complexity_analyzer_routes_simple_vs_complex_prompts() -> None:
    simple = analyze_prompt_complexity("Book a one-way flight from SFO to JFK on 2027-05-10")
    assert simple.tier == "fast"
    assert simple.selected_model == DEFAULT_FAST_MODEL

    off_topic = analyze_prompt_complexity("Why is the sky blue?")
    assert off_topic.tier == "fast"

    multi_leg = analyze_prompt_complexity(
        "Schedule a multi-leg flight: SFO -> DEN -> JFK on 2027-05-15 "
        "on United in economy and Delta in business"
    )
    assert multi_leg.tier == "reasoning"
    assert multi_leg.selected_model == DEFAULT_REASONING_MODEL
    assert multi_leg.score >= 2

    relative = analyze_prompt_complexity(
        "Fly my usual airline from SFO to ORD next Friday"
    )
    assert relative.tier == "reasoning"


@pytest.mark.asyncio
async def test_model_routing_plugin_sets_tier_model_and_emits_structured_log() -> None:
    stream = io.StringIO()
    test_logger = logging.getLogger("travel_flight_agent.test_model_routing")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    test_logger.addHandler(handler)

    plugin = ModelRoutingPlugin(
        fast_model="gemini-2.5-flash",
        reasoning_model="gemini-4-hydrogen",
        logger=test_logger,
    )

    fast_req = LlmRequest(model="placeholder")
    await plugin.before_model_callback(
        callback_context=SimpleNamespace(agent_name="fast_intake_agent", state={}),  # type: ignore[arg-type]
        llm_request=fast_req,
    )
    assert fast_req.model == "gemini-2.5-flash"

    complex_req = LlmRequest(model="placeholder")
    await plugin.before_model_callback(
        callback_context=SimpleNamespace(agent_name="complex_intake_agent", state={}),  # type: ignore[arg-type]
        llm_request=complex_req,
    )
    assert complex_req.model == "gemini-4-hydrogen"

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert len(records) == 2
    assert records[0]["event_type"] == "model_routed"
    assert records[0]["model_tier"] == "fast"
    assert records[1]["model_tier"] == "reasoning"


@pytest.mark.asyncio
async def test_graph_routes_simple_to_fast_and_escalates_on_low_confidence() -> None:
    calls: list[str] = []

    @node(name="fast_intake_stub")
    def fast_intake_stub(node_input: str) -> FlightRequestAnalysis:
        calls.append("fast")
        if "ambiguous" in node_input.lower():
            return FlightRequestAnalysis(
                is_flight_booking_request=True,
                trip_type="one_way",
                needs_complex_reasoning=True,
            )
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="one_way",
            segments=[
                RequestedSegment(
                    origin="SFO", destination="LAX", departure_date="2027-05-10"
                )
            ],
        )

    @node(name="complex_intake_stub")
    def complex_intake_stub(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        calls.append("reasoning")
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="multi_leg",
            segments=[
                RequestedSegment(origin="SFO", destination="DEN", departure_date="2027-05-15"),
                RequestedSegment(origin="DEN", destination="JFK", departure_date="2027-05-15"),
            ],
        )

    mem_plugin = AirlinePreferenceMemoryPlugin()
    wf = build_flight_workflow(
        fast_intake_node=fast_intake_stub,
        complex_intake_node=complex_intake_stub,
    )
    adk_app = create_flight_app(workflow=wf, memory_plugin=mem_plugin)
    ss = InMemorySessionService()
    runner = Runner(
        app=adk_app,
        session_service=ss,
        memory_service=InMemoryMemoryService(),
    )

    # 1. Simple prompt -> fast tier only.
    s1 = await ss.create_session(app_name="app", user_id="u_route")
    async for _ in runner.run_async(
        user_id="u_route",
        session_id=s1.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book SFO to LAX on 2027-05-10")],
        ),
    ):
        pass
    assert calls == ["fast"]

    # 2. Complex multi-leg prompt -> reasoning tier directly (skips fast).
    calls.clear()
    s2 = await ss.create_session(app_name="app", user_id="u_route")
    async for _ in runner.run_async(
        user_id="u_route",
        session_id=s2.id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text="Book a multi-leg flight SFO -> DEN -> JFK on 2027-05-15"
                )
            ],
        ),
    ):
        pass
    assert calls == ["reasoning"]

    # 3. Simple-looking prompt where fast tier escalates -> fast then reasoning.
    calls.clear()
    s3 = await ss.create_session(app_name="app", user_id="u_route")
    async for _ in runner.run_async(
        user_id="u_route",
        session_id=s3.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="ambiguous trip request")],
        ),
    ):
        pass
    await mem_plugin.drain()
    assert calls == ["fast", "reasoning"]
    s3_final = await ss.get_session(app_name="app", user_id="u_route", session_id=s3.id)
    assert s3_final is not None
    assert s3_final.state["model_routing"]["escalated"] is True


@pytest.mark.asyncio
async def test_hitl_confirmation_pause_approve_and_reject() -> None:
    intake_calls = 0

    @node(name="stub_first_class")
    def stub_first_class(node_input: str) -> FlightRequestAnalysis:
        nonlocal intake_calls
        intake_calls += 1
        _ = node_input
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="round_trip",
            segments=[
                RequestedSegment(
                    origin="SFO",
                    destination="LHR",
                    departure_date="2027-06-10",
                    preferred_airline="British Airways",
                    preferred_cabin_class="first",
                ),
                RequestedSegment(
                    origin="LHR",
                    destination="SFO",
                    departure_date="2027-06-15",
                    preferred_airline="British Airways",
                    preferred_cabin_class="first",
                ),
            ],
        )

    stream = io.StringIO()
    obs_logger = logging.getLogger("travel_flight_agent.test_hitl_confirm")
    obs_logger.handlers.clear()
    obs_logger.setLevel(logging.INFO)
    obs_logger.propagate = False
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    obs_logger.addHandler(handler)

    obs_plugin = FlightObservabilityPlugin(logger=obs_logger)
    mem_plugin = AirlinePreferenceMemoryPlugin()
    wf = build_flight_workflow(intake_node=stub_first_class)
    adk_app = create_flight_app(
        workflow=wf,
        observability_plugin=obs_plugin,
        memory_plugin=mem_plugin,
    )
    ss = InMemorySessionService()
    ms = InMemoryMemoryService()
    runner = Runner(app=adk_app, session_service=ss, memory_service=ms)

    # --- Case A: Pause then APPROVE ---
    s_approve = await ss.create_session(app_name="app", user_id="u_confirm")
    inv_id = None
    confirm_iid = None
    async for ev in runner.run_async(
        user_id="u_confirm",
        session_id=s_approve.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book BA first class SFO to LHR round trip")],
        ),
    ):
        inv_id = ev.invocation_id
        if ev.long_running_tool_ids:
            confirm_iid = next(iter(ev.long_running_tool_ids))

    assert inv_id is not None
    assert confirm_iid is not None
    assert "wf_tool_confirmation:" in confirm_iid
    assert intake_calls == 1

    approved_texts: list[str] = []
    async for ev in runner.run_async(
        user_id="u_confirm",
        session_id=s_approve.id,
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[create_request_input_response(confirm_iid, {"confirmed": True})],
        ),
    ):
        if ev.content and ev.content.parts:
            approved_texts.extend(p.text for p in ev.content.parts if p.text)
    await mem_plugin.drain()

    # Resumable workflow must NOT re-execute intake on resume.
    assert intake_calls == 1
    approved_report = "\n".join(approved_texts)
    assert "Human Approval:** Confirmed" in approved_report
    assert "British Airways" in approved_report

    # --- Case B: Pause then REJECT ---
    s_reject = await ss.create_session(app_name="app", user_id="u_reject")
    inv_id_r = None
    confirm_iid_r = None
    async for ev in runner.run_async(
        user_id="u_reject",
        session_id=s_reject.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book BA first class SFO to LHR round trip")],
        ),
    ):
        inv_id_r = ev.invocation_id
        if ev.long_running_tool_ids:
            confirm_iid_r = next(iter(ev.long_running_tool_ids))

    assert inv_id_r is not None and confirm_iid_r is not None
    rejected_texts: list[str] = []
    async for ev in runner.run_async(
        user_id="u_reject",
        session_id=s_reject.id,
        invocation_id=inv_id_r,
        new_message=types.Content(
            role="user",
            parts=[create_request_input_response(confirm_iid_r, {"confirmed": False})],
        ),
    ):
        if ev.content and ev.content.parts:
            rejected_texts.extend(p.text for p in ev.content.parts if p.text)
    await mem_plugin.drain()

    rejected_report = "\n".join(rejected_texts)
    assert "Cancelled by User" in rejected_report

    logs = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    event_types = [rec["event_type"] for rec in logs]
    assert "hitl_pause_requested" in event_types
    outcomes = [rec for rec in logs if rec["event_type"] == "invocation_outcome"]
    assert any(o["outcome"]["status"] == "paused_for_human_input" for o in outcomes)
    assert any(o["outcome"]["status"] == "cancelled_by_user" for o in outcomes)


@pytest.mark.asyncio
async def test_hitl_request_input_switches_to_preferred_airline_and_chains_confirmation() -> None:
    @node(name="stub_biz_choice")
    def stub_biz_choice(node_input: str) -> FlightRequestAnalysis:
        _ = node_input
        return FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="round_trip",
            segments=[
                RequestedSegment(
                    origin="SFO",
                    destination="LHR",
                    departure_date="2027-07-10",
                    preferred_airline=None,
                    preferred_cabin_class="business",
                ),
                RequestedSegment(
                    origin="LHR",
                    destination="SFO",
                    departure_date="2027-07-16",
                    preferred_airline=None,
                    preferred_cabin_class="business",
                ),
            ],
        )

    mem_plugin = AirlinePreferenceMemoryPlugin()
    wf = build_flight_workflow(intake_node=stub_biz_choice)
    adk_app = create_flight_app(workflow=wf, memory_plugin=mem_plugin)
    ss = InMemorySessionService()
    session = await ss.create_session(
        app_name="app",
        user_id="dl_vip",
        state={
            USER_PREFERENCE_STATE_KEY: {
                "airline_scores": {"BA": 12},
                "top_airlines": ["BA"],
                "airline_names": {"BA": "British Airways"},
                "cabin_counts": {"business": 4},
                "frequent_airports": ["SFO", "LHR"],
                "trips_analyzed": 4,
            }
        },
    )
    runner = Runner(
        app=adk_app,
        session_service=ss,
        memory_service=InMemoryMemoryService(),
    )

    # Pause 1: Option A RequestInput asking lowest_cost vs preferred_airline (British Airways).
    inv_id = None
    iid_1 = None
    async for ev in runner.run_async(
        user_id="dl_vip",
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Book SFO to LHR business round trip")],
        ),
    ):
        inv_id = ev.invocation_id
        if ev.long_running_tool_ids:
            iid_1 = next(iter(ev.long_running_tool_ids))

    assert inv_id is not None
    assert iid_1 == CARRIER_CHOICE_INTERRUPT_ID

    # Resume Pause 1 picking 'preferred_airline' -> triggers Pause 2 (high-value confirmation >= $2,500)!
    iid_2 = None
    async for ev in runner.run_async(
        user_id="dl_vip",
        session_id=session.id,
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[
                create_request_input_response(iid_1, {"choice": "preferred_airline"})
            ],
        ),
    ):
        if ev.long_running_tool_ids:
            iid_2 = next(iter(ev.long_running_tool_ids))

    assert iid_2 is not None
    assert "wf_tool_confirmation:" in iid_2

    # Resume Pause 2 approving booking -> final itinerary is on British Airways with Human Approval!
    final_texts: list[str] = []
    async for ev in runner.run_async(
        user_id="dl_vip",
        session_id=session.id,
        invocation_id=inv_id,
        new_message=types.Content(
            role="user",
            parts=[create_request_input_response(iid_2, {"confirmed": True})],
        ),
    ):
        if ev.content and ev.content.parts:
            final_texts.extend(p.text for p in ev.content.parts if p.text)
    await mem_plugin.drain()

    report = "\n".join(final_texts)
    assert "Human Approval:** Confirmed" in report
    assert "Traveler Selection:** Preferred Airline Option" in report
    assert "British Airways" in report
    assert "★ *Your Preferred Airline*" in report
