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

"""Unit tests for flight guardrails, round-trip optimization, and layover scheduling."""

from __future__ import annotations

import datetime

from app.models import FlightRequestAnalysis, RequestedSegment
from app.scheduler import (
    analyze_round_trip_opportunities,
    evaluate_and_optimize_schedule,
)
from app.tools import search_all_segments, validate_and_normalize_request


def _run_pipeline(analysis: FlightRequestAnalysis):
    outcome = validate_and_normalize_request(analysis)
    assert outcome.status == "schedule"
    assert outcome.validated_request is not None
    bundle = search_all_segments(outcome.validated_request)
    rt = analyze_round_trip_opportunities(outcome.validated_request)
    return evaluate_and_optimize_schedule(bundle, rt)


def test_guardrail_rejects_non_flight_and_mixed_requests() -> None:
    non_flight = FlightRequestAnalysis(
        is_flight_booking_request=False,
        trip_type="unsupported",
        refusal_reason="User asked about weather.",
    )
    res_non = validate_and_normalize_request(non_flight)
    assert res_non.status == "reject"

    mixed = FlightRequestAnalysis(
        is_flight_booking_request=True,
        contains_non_flight_request=True,
        non_flight_topics=["hotel booking"],
        trip_type="one_way",
        segments=[
            RequestedSegment(origin="SFO", destination="JFK", departure_date="2027-05-10")
        ],
    )
    res_mixed = validate_and_normalize_request(mixed)
    assert res_mixed.status == "reject"
    assert "hotel booking" in res_mixed.reason


def test_guardrail_requests_clarification_on_missing_or_invalid_details() -> None:
    missing_date = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="one_way",
        segments=[RequestedSegment(origin="SFO", destination="JFK", departure_date="")],
    )
    res = validate_and_normalize_request(missing_date)
    assert res.status == "clarify"
    assert any("missing departure date" in i for i in res.issues)

    reversed_dates = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="round_trip",
        segments=[
            RequestedSegment(origin="SFO", destination="JFK", departure_date="2027-05-15"),
            RequestedSegment(origin="JFK", destination="SFO", departure_date="2027-05-10"),
        ],
    )
    res_rev = validate_and_normalize_request(reversed_dates)
    assert res_rev.status == "clarify"
    assert any("earlier than Leg 1" in i for i in res_rev.issues)


def test_single_one_way_flight_with_airline_and_cabin_preference() -> None:
    analysis = FlightRequestAnalysis(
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
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert result.trip_type == "one_way"
    assert len(result.legs) == 1
    assert result.legs[0].airline_code == "DL"
    assert result.legs[0].cabin_class == "business"
    assert result.legs[0].duration_minutes > 0
    assert result.legs[0].final_price_usd > 0
    assert result.same_day_layovers == []


def test_round_trip_uses_same_airline_to_reduce_cost() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="round_trip",
        segments=[
            RequestedSegment(origin="SFO", destination="JFK", departure_date="2027-06-01"),
            RequestedSegment(origin="JFK", destination="SFO", departure_date="2027-06-05"),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert result.trip_type == "round_trip"
    assert len(result.legs) == 2
    assert result.legs[0].airline_code == result.legs[1].airline_code
    assert result.round_trip_summary.applied is True
    assert result.total_cost_usd < result.round_trip_summary.one_way_baseline_usd
    assert result.round_trip_summary.total_savings_usd > 0
    assert result.same_day_layovers == []


def test_round_trip_matches_single_sided_airline_preference_for_discount() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="round_trip",
        segments=[
            RequestedSegment(
                origin="LAX",
                destination="ORD",
                departure_date="2027-07-10",
                preferred_airline="United",
                preferred_cabin_class="business",
            ),
            RequestedSegment(
                origin="ORD",
                destination="LAX",
                departure_date="2027-07-14",
                preferred_airline=None,
                preferred_cabin_class="economy",
            ),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert result.legs[0].airline_code == "UA"
    assert result.legs[0].cabin_class == "business"
    # Selecting UA on return unlocks the 17% UA round-trip discount on both legs.
    assert result.legs[1].airline_code == "UA"
    assert result.legs[1].cabin_class == "economy"
    assert result.round_trip_summary.applied is True
    assert result.total_cost_usd < result.round_trip_summary.one_way_baseline_usd


def test_round_trip_respects_conflicting_per_segment_airlines() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="round_trip",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="ORD",
                departure_date="2027-08-01",
                preferred_airline="Delta",
                preferred_cabin_class="economy",
            ),
            RequestedSegment(
                origin="ORD",
                destination="SFO",
                departure_date="2027-08-05",
                preferred_airline="United",
                preferred_cabin_class="premium_economy",
            ),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert result.legs[0].airline_code == "DL"
    assert result.legs[1].airline_code == "UA"
    assert result.legs[1].cabin_class == "premium_economy"
    assert result.round_trip_summary.applied is False
    assert any("different preferred airlines" in n for n in result.round_trip_summary.notes)


def test_multi_leg_same_day_calculates_exact_airport_layover() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="DEN",
                departure_date="2027-09-12",
                preferred_airline="United",
                preferred_cabin_class="economy",
            ),
            RequestedSegment(
                origin="DEN",
                destination="JFK",
                departure_date="2027-09-12",
                preferred_airline="Delta",
                preferred_cabin_class="business",
            ),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert result.trip_type == "multi_leg"
    assert len(result.legs) == 2
    assert result.legs[0].airline_code == "UA"
    assert result.legs[0].cabin_class == "economy"
    assert result.legs[1].airline_code == "DL"
    assert result.legs[1].cabin_class == "business"
    assert len(result.same_day_layovers) == 1

    layover = result.same_day_layovers[0]
    assert layover.airport_code == "DEN"
    assert layover.same_day is True
    assert layover.layover_minutes >= 45

    arr_1 = datetime.datetime.fromisoformat(result.legs[0].arrival_local).astimezone(
        datetime.timezone.utc
    )
    dep_2 = datetime.datetime.fromisoformat(result.legs[1].departure_local).astimezone(
        datetime.timezone.utc
    )
    assert int((dep_2 - arr_1).total_seconds() // 60) == layover.layover_minutes


def test_multi_leg_symmetric_round_trip_with_same_day_layovers() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(origin="SFO", destination="DEN", departure_date="2027-10-01"),
            RequestedSegment(origin="DEN", destination="JFK", departure_date="2027-10-01"),
            RequestedSegment(origin="JFK", destination="DEN", departure_date="2027-10-05"),
            RequestedSegment(origin="DEN", destination="SFO", departure_date="2027-10-05"),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert len(result.legs) == 4
    # Two same-day layovers at DEN (outbound Oct 1, return Oct 5).
    assert len(result.same_day_layovers) == 2
    assert all(lo.airport_code == "DEN" and lo.layover_minutes >= 45 for lo in result.same_day_layovers)
    # Round-trip discounts applied to lower overall cost.
    assert result.round_trip_summary.applied is True
    assert result.total_cost_usd < result.round_trip_summary.one_way_baseline_usd


def test_multi_leg_circle_trip_applies_same_airline_loop_discount() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(origin="SFO", destination="ORD", departure_date="2027-10-10"),
            RequestedSegment(origin="ORD", destination="JFK", departure_date="2027-10-10"),
            RequestedSegment(origin="JFK", destination="SFO", departure_date="2027-10-14"),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is True
    assert len(result.legs) == 3
    assert len(result.same_day_layovers) == 1
    assert result.same_day_layovers[0].airport_code == "ORD"
    assert result.round_trip_summary.applied is True
    assert len({leg.airline_code for leg in result.legs}) == 1
    assert result.total_cost_usd < result.round_trip_summary.one_way_baseline_usd


def test_impossible_same_day_schedule_reports_conflict() -> None:
    analysis = FlightRequestAnalysis(
        is_flight_booking_request=True,
        trip_type="multi_leg",
        segments=[
            RequestedSegment(
                origin="SFO",
                destination="JFK",
                departure_date="2027-11-01",
                earliest_departure_time="19:00",
            ),
            RequestedSegment(
                origin="JFK",
                destination="BOS",
                departure_date="2027-11-01",
            ),
        ],
    )
    result = _run_pipeline(analysis)
    assert result.feasible is False
    assert len(result.conflict_reasons) >= 1
    assert "Scheduling conflict" in result.conflict_reasons[0]
