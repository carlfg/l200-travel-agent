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

"""Unit tests for structured JSON logging, OTel correlation, and intent/outcome plugin."""

from __future__ import annotations

import io
import json
import logging

import pytest
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import node
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider

from app.agent import app as production_app
from app.agent import build_flight_workflow, create_flight_app
from app.app_utils.logging_config import (
    StructuredJsonFormatter,
    configure_structured_logging,
    log_structured,
)
from app.app_utils.observability_plugin import FlightObservabilityPlugin
from app.models import FlightRequestAnalysis, RequestedSegment


def _parse_json_lines(stream: io.StringIO) -> list[dict]:
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_production_app_wires_observability_plugin() -> None:
    assert any(
        isinstance(plugin, FlightObservabilityPlugin)
        for plugin in production_app.plugins
    )


def test_structured_json_formatter_emits_cloud_logging_otel_fields_and_redacts_pii(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-flight-project")
    stream = io.StringIO()
    logger = configure_structured_logging(
        level="INFO",
        logger_name="travel_flight_agent.test_otel",
        stream=stream,
    )

    provider = TracerProvider()
    tracer = provider.get_tracer("test_tracer")
    with tracer.start_as_current_span("test_flight_span") as span:
        span_ctx = span.get_span_context()
        log_structured(
            logger,
            logging.INFO,
            "Contact alice@example.com regarding UA 7693",
            event_type="unit_test_event",
            user_phone="415-555-0199",
            route="SFO->JFK",
        )

    records = _parse_json_lines(stream)
    assert len(records) == 1
    rec = records[0]

    assert rec["severity"] == "INFO"
    assert rec["event_type"] == "unit_test_event"
    assert rec["route"] == "SFO->JFK"
    assert "alice@example.com" not in rec["message"]
    assert "[REDACTED_EMAIL]" in rec["message"]
    assert rec["user_phone"] == "[REDACTED_PHONE]"
    assert rec["log_pii_redactions"] == {"email": 1, "phone": 1}

    expected_trace = f"{span_ctx.trace_id:032x}"
    expected_span = f"{span_ctx.span_id:016x}"
    assert rec["trace_id"] == expected_trace
    assert rec["span_id"] == expected_span
    assert rec["logging.googleapis.com/trace"] == (
        f"projects/demo-flight-project/traces/{expected_trace}"
    )
    assert rec["logging.googleapis.com/spanId"] == expected_span
    assert isinstance(rec["logging.googleapis.com/trace_sampled"], bool)


async def _run_observed_workflow(
    analysis: FlightRequestAnalysis,
    prompt: str,
    *,
    session_service: InMemorySessionService | None = None,
    session_id: str | None = None,
    plugin: FlightObservabilityPlugin | None = None,
    log_stream: io.StringIO | None = None,
) -> tuple[str, list[dict], list[str]]:
    captured_intake_inputs: list[str] = []

    @node(name="stub_intake")
    def stub_intake(node_input: str) -> FlightRequestAnalysis:
        captured_intake_inputs.append(node_input)
        return analysis

    stream = log_stream if log_stream is not None else io.StringIO()
    if plugin is None:
        test_logger = logging.getLogger(f"travel_flight_agent.test_obs_{id(stream)}")
        test_logger.handlers.clear()
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(StructuredJsonFormatter())
        test_logger.addHandler(handler)
        plugin = FlightObservabilityPlugin(
            redact_user_messages=True,
            logger=test_logger,
        )

    workflow = build_flight_workflow(intake_node=stub_intake)
    adk_app = create_flight_app(workflow=workflow, observability_plugin=plugin)

    ss = session_service or InMemorySessionService()
    if session_id is None:
        session = await ss.create_session(app_name="app", user_id="test_user")
        session_id = session.id

    runner = Runner(app=adk_app, session_service=ss)
    chunks: list[str] = []
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session_id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=prompt)]
        ),
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    chunks.append(part.text)

    return "\n".join(chunks), _parse_json_lines(stream), captured_intake_inputs


@pytest.mark.asyncio
async def test_plugin_redacts_pii_before_llm_and_logs_fulfilled_intent_vs_outcome() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="DEN",
                departure_date="2027-05-15",
                preferred_airline="United",
                preferred_cabin_class="economy",
            ),
            RequestedSegment(
                origin="DEN",
                destination="JFK",
                departure_date="2027-05-15",
                preferred_cabin_class="business",
            ),
        ],
    )
    raw_prompt = (
        "Book SFO to DEN on United economy then DEN to JFK business on 2027-05-15. "
        "Email me at user@example.com, phone 415-555-0100, passport #P9876543, "
        "card 4111-1111-1111-1111."
    )

    response_text, records, intake_inputs = await _run_observed_workflow(
        analysis, raw_prompt
    )
    assert "Flight Schedule Check — Multi-Legged Flight" in response_text

    # 1. Verify raw PII was scrubbed BEFORE reaching the intake node (LLM).
    assert len(intake_inputs) == 1
    seen_by_intake = intake_inputs[0]
    assert "user@example.com" not in seen_by_intake
    assert "415-555-0100" not in seen_by_intake
    assert "P9876543" not in seen_by_intake
    assert "4111-1111-1111-1111" not in seen_by_intake
    assert "[REDACTED_EMAIL]" in seen_by_intake
    assert "[REDACTED_PHONE]" in seen_by_intake
    assert "[REDACTED_PASSPORT]" in seen_by_intake
    assert "[REDACTED_CREDIT_CARD]" in seen_by_intake
    assert "2027-05-15" in seen_by_intake

    # 2. Verify NO raw PII leaked into any structured log record.
    serialized_logs = json.dumps(records)
    for raw_pii in ("user@example.com", "415-555-0100", "P9876543", "4111-1111-1111-1111"):
        assert raw_pii not in serialized_logs

    # 3. Verify explicit intent vs. outcome audit trail.
    by_type = {rec["event_type"]: rec for rec in records}
    assert {"request_received", "intent_classified", "schedule_evaluated", "invocation_outcome"} <= set(
        by_type
    )

    outcome_rec = by_type["invocation_outcome"]
    assert outcome_rec["intent"]["category"] == "flight_booking"
    assert outcome_rec["intent"]["trip_type"] == "multi_leg"
    assert outcome_rec["outcome"]["status"] == "scheduled_feasible"
    assert outcome_rec["outcome"]["terminal_node"] == "format_itinerary_report"
    assert outcome_rec["fulfillment_status"] == "fulfilled"
    assert outcome_rec["pii_redaction"]["applied"] is True
    assert outcome_rec["pii_redaction"]["total_redacted"] == 4
    assert "join_flight_analysis" in outcome_rec["nodes_visited"]


@pytest.mark.asyncio
async def test_plugin_logs_intent_vs_outcome_for_reject_clarify_and_conflict() -> None:
    # 1. Mixed request rejected
    _, reject_logs, _ = await _run_observed_workflow(
        FlightRequestAnalysis(
            is_flight_booking_request=True,
            contains_non_flight_request=True,
            non_flight_topics=["hotel"],
            trip_type="one_way",
        ),
        "Book SFO to JFK and a hotel",
    )
    reject_outcome = [r for r in reject_logs if r["event_type"] == "invocation_outcome"][-1]
    assert reject_outcome["intent"]["category"] == "mixed_request"
    assert reject_outcome["outcome"]["status"] == "rejected_out_of_scope"
    assert reject_outcome["fulfillment_status"] == "correctly_rejected"

    # 2. Incomplete request clarified
    _, clarify_logs, _ = await _run_observed_workflow(
        FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="one_way",
            segments=[RequestedSegment(origin="SFO", destination="JFK", departure_date="")],
        ),
        "Book SFO to JFK",
    )
    clarify_outcome = [r for r in clarify_logs if r["event_type"] == "invocation_outcome"][-1]
    assert clarify_outcome["intent"]["category"] == "flight_booking"
    assert clarify_outcome["outcome"]["status"] == "clarification_requested"
    assert clarify_outcome["fulfillment_status"] == "needs_user_input"

    # 3. Schedule conflict
    _, conflict_logs, _ = await _run_observed_workflow(
        FlightRequestAnalysis(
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
        ),
        "Fly Southwest first class SFO to London on 2027-05-15",
    )
    conflict_outcome = [r for r in conflict_logs if r["event_type"] == "invocation_outcome"][-1]
    assert conflict_outcome["intent"]["category"] == "flight_booking"
    assert conflict_outcome["outcome"]["status"] == "schedule_conflict"
    assert conflict_outcome["fulfillment_status"] == "unfulfilled_conflict"


@pytest.mark.asyncio
async def test_multi_turn_session_keeps_intent_outcome_audits_isolated() -> None:
    stream = io.StringIO()
    test_logger = logging.getLogger("travel_flight_agent.test_multi_turn")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJsonFormatter())
    test_logger.addHandler(handler)
    plugin = FlightObservabilityPlugin(redact_user_messages=True, logger=test_logger)

    ss = InMemorySessionService()
    session = await ss.create_session(app_name="app", user_id="test_user")

    # Turn 1: feasible booking
    await _run_observed_workflow(
        FlightRequestAnalysis(
            is_flight_booking_request=True,
            trip_type="one_way",
            segments=[
                RequestedSegment(origin="SFO", destination="JFK", departure_date="2027-05-15")
            ],
        ),
        "Book SFO to JFK on 2027-05-15",
        session_service=ss,
        session_id=session.id,
        plugin=plugin,
        log_stream=stream,
    )

    # Turn 2: non-flight request in the same session
    _, all_logs, _ = await _run_observed_workflow(
        FlightRequestAnalysis(
            is_flight_booking_request=False,
            trip_type="unsupported",
            refusal_reason="General question.",
        ),
        "Why is the sky blue?",
        session_service=ss,
        session_id=session.id,
        plugin=plugin,
        log_stream=stream,
    )

    outcomes = [r for r in all_logs if r["event_type"] == "invocation_outcome"]
    assert len(outcomes) == 2
    assert outcomes[0]["outcome"]["status"] == "scheduled_feasible"
    assert outcomes[0]["fulfillment_status"] == "fulfilled"
    assert outcomes[1]["intent"]["category"] == "non_flight"
    assert outcomes[1]["outcome"]["status"] == "rejected_out_of_scope"
    assert outcomes[1]["fulfillment_status"] == "correctly_rejected"
    assert "schedule" not in outcomes[1]["outcome"]
