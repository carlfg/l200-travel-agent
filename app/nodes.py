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

"""ADK 2.0 workflow FunctionNodes for the travel-flight-agent graph."""

from __future__ import annotations

import logging
from typing import Any

from google.adk import Context, Event
from google.adk.workflow import node
from google.genai import types

from app.app_utils.logging_config import get_structured_logger, log_structured
from app.app_utils.memory_plugin import USER_PREFERENCE_STATE_KEY
from app.models import (
    FlightRequestAnalysis,
    FlightSearchBundle,
    GuardrailOutcome,
    RoundTripAnalysis,
    ScheduleEvaluationResult,
)
from app.scheduler import (
    analyze_round_trip_opportunities,
    evaluate_and_optimize_schedule,
)
from app.tools import search_all_segments, validate_and_normalize_request

_TRIP_TYPE_LABELS: dict[str, str] = {
    "one_way": "Single (One-Way) Flight",
    "round_trip": "Round-Trip Flight",
    "multi_leg": "Multi-Legged Flight",
}

_CABIN_LABELS: dict[str, str] = {
    "economy": "Economy",
    "premium_economy": "Premium Economy",
    "business": "Business",
    "first": "First",
}

_LOGGER = get_structured_logger("nodes")


def _model_text_event(text: str) -> Event:
    """Create a terminal Event carrying both user-visible model text and output."""
    return Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        ),
        output=text,
    )


@node(name="guardrail_and_route")
def guardrail_and_route(node_input: FlightRequestAnalysis, ctx: Context) -> Event:
    """Enforce flight-booking-only scope, normalize segments, and route the graph."""
    outcome = validate_and_normalize_request(node_input)
    ctx.state["guardrail_status"] = outcome.status
    if outcome.validated_request is not None:
        ctx.state["validated_flight_request"] = outcome.validated_request.model_dump()
    log_structured(
        _LOGGER,
        logging.INFO,
        f"Guardrail routed request to '{outcome.status}'",
        event_type="guardrail_decision",
        node="guardrail_and_route",
        is_flight_booking_request=node_input.is_flight_booking_request,
        contains_non_flight_request=node_input.contains_non_flight_request,
        trip_type=node_input.trip_type,
        route=outcome.status,
        reason=outcome.reason,
        issue_count=len(outcome.issues),
    )
    return Event(
        output=outcome.model_dump(),
        route=outcome.status,
    )


@node(name="search_segment_options")
def search_segment_options(node_input: GuardrailOutcome) -> FlightSearchBundle:
    """Parallel branch 1: find candidate flights for every requested segment."""
    if node_input.validated_request is None:
        return FlightSearchBundle(trip_type="one_way", segment_results=[])
    bundle = search_all_segments(node_input.validated_request)
    log_structured(
        _LOGGER,
        logging.INFO,
        "Completed parallel segment flight search",
        event_type="segment_search_completed",
        node="search_segment_options",
        trip_type=bundle.trip_type,
        segment_count=len(bundle.segment_results),
        option_counts=[len(s.options) for s in bundle.segment_results],
    )
    return bundle


@node(name="analyze_round_trip_pairs")
def analyze_round_trip_pairs(node_input: GuardrailOutcome) -> RoundTripAnalysis:
    """Parallel branch 2: detect round-trip and circle-trip same-airline opportunities."""
    if node_input.validated_request is None:
        return RoundTripAnalysis()
    analysis = analyze_round_trip_opportunities(node_input.validated_request)
    log_structured(
        _LOGGER,
        logging.INFO,
        "Completed parallel round-trip opportunity analysis",
        event_type="round_trip_analysis_completed",
        node="analyze_round_trip_pairs",
        direct_pair_count=len(analysis.direct_pairs),
        circle_trip_eligible=analysis.circle_trip_eligible,
    )
    return analysis


@node(name="optimize_and_check_schedule")
def optimize_and_check_schedule(node_input: dict[str, Any], ctx: Context) -> Event:
    """Check chronological feasibility/layovers and optimize total cost with round-trip fares."""
    search_bundle = FlightSearchBundle.model_validate(
        node_input["search_segment_options"]
    )
    rt_analysis = RoundTripAnalysis.model_validate(
        node_input["analyze_round_trip_pairs"]
    )
    pref_profile = ctx.state.get(USER_PREFERENCE_STATE_KEY)
    learned_airlines = (
        list(pref_profile.get("top_airlines") or [])
        if isinstance(pref_profile, dict)
        else []
    )
    evaluation = evaluate_and_optimize_schedule(
        search_bundle,
        rt_analysis,
        learned_preferred_airlines=learned_airlines,
    )
    ctx.state["schedule_evaluation"] = evaluation.model_dump()
    route = "feasible" if evaluation.feasible else "conflict"
    log_structured(
        _LOGGER,
        logging.INFO if evaluation.feasible else logging.WARNING,
        f"Schedule optimization finished with route='{route}'",
        event_type="schedule_optimization_completed",
        node="optimize_and_check_schedule",
        route=route,
        feasible=evaluation.feasible,
        trip_type=evaluation.trip_type,
        leg_count=len(evaluation.legs),
        same_day_layover_count=len(evaluation.same_day_layovers),
        round_trip_applied=evaluation.round_trip_summary.applied,
        total_cost_usd=evaluation.total_cost_usd,
        total_savings_usd=evaluation.round_trip_summary.total_savings_usd,
        learned_preferred_airlines=learned_airlines,
        preferred_airline_highlighted=evaluation.preferred_airline_comparison is not None,
        warning_count=len(evaluation.warnings),
        conflict_count=len(evaluation.conflict_reasons),
    )
    return Event(
        output=evaluation.model_dump(),
        route=route,
    )


@node(name="reject_non_flight_request")
def reject_non_flight_request(node_input: GuardrailOutcome) -> Event:
    """Terminal node rejecting any request that is not strictly flight booking."""
    reason_line = f"\n\nReason: {node_input.reason}" if node_input.reason else ""
    message = (
        "I can only process requests to book or check schedules for **single (one-way)**, "
        "**round-trip**, or **multi-legged flights** — nothing else."
        f"{reason_line}\n\n"
        "Please submit a flight-only request with your origin, destination, departure date(s), "
        "and any optional per-segment airline or cabin class preferences "
        "(economy, premium economy, business, or first)."
    )
    return _model_text_event(message)


@node(name="request_missing_details")
def request_missing_details(node_input: GuardrailOutcome) -> Event:
    """Terminal node requesting missing or invalid flight details before scheduling."""
    bullet_lines = "\n".join(f"- {issue}" for issue in node_input.issues)
    message = (
        "I can check and schedule your flight itinerary, but I need a few more details "
        "(or corrections) first:\n\n"
        f"{bullet_lines}\n\n"
        "Please provide each leg's origin, destination, departure date (`YYYY-MM-DD`), "
        "and any optional airline or cabin class preference per segment."
    )
    return _model_text_event(message)


@node(name="format_itinerary_report")
def format_itinerary_report(node_input: ScheduleEvaluationResult) -> Event:
    """Terminal node formatting a verified flight itinerary, layovers, and costs."""
    trip_label = _TRIP_TYPE_LABELS.get(node_input.trip_type, node_input.trip_type)
    status_badge = (
        "Feasible (with warnings)" if node_input.warnings else "Feasible"
    )

    layover_by_after_leg = {
        layover.after_leg: layover for layover in node_input.same_day_layovers
    }

    lines: list[str] = [
        f"## Flight Schedule Check — {trip_label}",
        "",
        f"- **Schedule Status:** {status_badge}",
        f"- **Total Legs:** {len(node_input.legs)}",
        f"- **Total Flight Time:** {node_input.total_flight_formatted}",
    ]
    if node_input.same_day_layovers:
        lines.append(
            f"- **Total Same-Day Airport Layover Time:** "
            f"{node_input.total_same_day_layover_formatted}"
        )
    lines.append(f"- **Total Estimated Cost:** ${node_input.total_cost_usd:,.2f}")
    if (
        node_input.round_trip_summary.applied
        and node_input.round_trip_summary.total_savings_usd > 0
    ):
        lines.append(
            f"- **Same-Airline Round-Trip Savings:** "
            f"${node_input.round_trip_summary.total_savings_usd:,.2f} "
            f"(vs. ${node_input.round_trip_summary.one_way_baseline_usd:,.2f} one-way baseline)"
        )

    lines.extend(["", "### Flight Legs", ""])

    for leg in node_input.legs:
        cabin_label = _CABIN_LABELS.get(leg.cabin_class, leg.cabin_class)
        pricing_tag = ""
        if leg.pricing_type == "same_airline_round_trip" and leg.paired_with_leg:
            pricing_tag = (
                f" *(same-airline round-trip with Leg {leg.paired_with_leg}; "
                f"saved ${leg.discount_usd:,.2f} off ${leg.base_one_way_price_usd:,.2f})*"
            )
        elif leg.pricing_type == "same_airline_circle_trip":
            pricing_tag = (
                f" *(same-airline round-trip loop; "
                f"saved ${leg.discount_usd:,.2f} off ${leg.base_one_way_price_usd:,.2f})*"
            )

        preferred_badge = (
            " ★ *Your Preferred Airline*" if leg.is_learned_preferred_airline else ""
        )

        lines.extend(
            [
                f"**Leg {leg.leg_number}: {leg.origin} -> {leg.destination}** "
                f"({leg.airline_name} `{leg.flight_number}`){preferred_badge}",
                f"- **Route:** {leg.origin_name} ({leg.origin}) -> "
                f"{leg.destination_name} ({leg.destination})",
                f"- **Departure:** {leg.departure_local}",
                f"- **Arrival:** {leg.arrival_local}",
                f"- **Cabin Class:** {cabin_label}",
                f"- **Flight Length:** {leg.duration_formatted}",
                f"- **Cost:** ${leg.final_price_usd:,.2f}{pricing_tag}",
            ]
        )

        layover = layover_by_after_leg.get(leg.leg_number)
        if layover is not None:
            if layover.status == "airport_change":
                lines.append(
                    f"- **Same-Day Connection (Airport Change):** "
                    f"{layover.layover_formatted} between {layover.arrival_airport_code} "
                    f"and {layover.departure_airport_code} before Leg {layover.before_leg}"
                )
            else:
                tight_suffix = (
                    " *(Tight connection warning)*"
                    if layover.status == "tight_connection"
                    else ""
                )
                lines.append(
                    f"- **Same-Day Airport Layover at {layover.airport_code} "
                    f"({layover.airport_name}):** {layover.layover_formatted} "
                    f"before Leg {layover.before_leg}{tight_suffix}"
                )
        lines.append("")

    if node_input.same_day_layovers:
        lines.extend(["### Same-Day Airport Layovers", ""])
        for layover in node_input.same_day_layovers:
            if layover.status == "airport_change":
                lines.append(
                    f"- **Between Leg {layover.after_leg} and Leg {layover.before_leg}:** "
                    f"{layover.layover_formatted} (airport change: "
                    f"{layover.arrival_airport_code} -> {layover.departure_airport_code})"
                )
            else:
                lines.append(
                    f"- **Between Leg {layover.after_leg} and Leg {layover.before_leg} at "
                    f"{layover.airport_code} ({layover.airport_name}):** "
                    f"{layover.layover_formatted}"
                )
        lines.append("")

    if node_input.round_trip_summary.same_airline_pairs or node_input.round_trip_summary.notes:
        lines.extend(["### Round-Trip Cost Optimization", ""])
        for pair_desc in node_input.round_trip_summary.same_airline_pairs:
            lines.append(f"- {pair_desc}")
        for note in node_input.round_trip_summary.notes:
            lines.append(f"- {note}")
        lines.append("")

    pref = node_input.preferred_airline_comparison
    if pref is not None:
        lines.extend(["### Your Preferred Airline Highlight", ""])
        if pref.already_selected:
            lines.append(
                f"- ★ **{pref.airline_name} ({pref.airline_code})** — "
                f"{pref.note or 'Already selected as the lowest-cost feasible option.'}"
            )
        elif pref.feasible and pref.total_cost_usd is not None:
            diff = pref.cost_difference_usd or 0.0
            diff_str = (
                f"+${diff:,.2f} vs. lowest-cost option"
                if diff > 0
                else (
                    f"-${abs(diff):,.2f} vs. lowest-cost option"
                    if diff < 0
                    else "same cost as lowest-cost option"
                )
            )
            rt_note = (
                f" (includes ${pref.round_trip_savings_usd:,.2f} same-airline round-trip discount)"
                if pref.round_trip_applied and pref.round_trip_savings_usd > 0
                else ""
            )
            lines.append(
                f"- **Your Preferred Airline Option ({pref.airline_name} `{pref.airline_code}`):** "
                f"**${pref.total_cost_usd:,.2f}** ({diff_str}){rt_note}"
            )
            if pref.total_flight_formatted:
                lines.append(f"- **Total Flight Time:** {pref.total_flight_formatted}")
            for leg_line in pref.legs_summary:
                lines.append(f"  - {leg_line}")
            for layover_line in pref.same_day_layover_summary:
                lines.append(f"  - {layover_line}")
        elif pref.note:
            lines.append(f"- {pref.note}")
        lines.append("")

    if node_input.warnings:
        lines.extend(["### Scheduling Warnings", ""])
        for warning in node_input.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    return _model_text_event("\n".join(lines).strip())


@node(name="format_schedule_conflict")
def format_schedule_conflict(node_input: ScheduleEvaluationResult) -> Event:
    """Terminal node reporting why the requested multi-leg flight schedule is infeasible."""
    reasons = "\n".join(f"- {reason}" for reason in node_input.conflict_reasons)
    message = (
        "## Flight Schedule Check — Scheduling Conflict\n\n"
        "Your requested flight itinerary could not be scheduled as requested:\n\n"
        f"{reasons}\n\n"
        "Try adjusting departure dates, allowing more time between same-day legs, "
        "or relaxing an airline/cabin preference."
    )
    return _model_text_event(message)
