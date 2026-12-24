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

"""Pydantic data models for the travel-flight-agent ADK 2.0 workflow."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CabinClass = Literal["economy", "premium_economy", "business", "first"]
TripType = Literal["one_way", "round_trip", "multi_leg", "unsupported"]
LayoverStatus = Literal["feasible", "tight_connection", "airport_change"]


class RequestedSegment(BaseModel):
    """A single requested flight leg with optional airline and cabin preferences."""

    origin: str = Field(
        description="Origin airport 3-letter IATA code (e.g., 'SFO') or city name."
    )
    destination: str = Field(
        description="Destination airport 3-letter IATA code (e.g., 'JFK') or city name."
    )
    departure_date: str = Field(
        default="",
        description="Departure date in ISO YYYY-MM-DD format. Empty string if omitted.",
    )
    preferred_airline: str | None = Field(
        default=None,
        description="Optional preferred airline name or 2-letter IATA code for this segment.",
    )
    preferred_cabin_class: CabinClass | None = Field(
        default=None,
        description=(
            "Optional preferred cabin class for this segment: "
            "'economy', 'premium_economy', 'business', or 'first'."
        ),
    )
    earliest_departure_time: str | None = Field(
        default=None,
        description="Optional earliest local departure time in 24-hour HH:MM format.",
    )


class FlightRequestAnalysis(BaseModel):
    """Structured intake analysis produced by the LLM intake node."""

    is_flight_booking_request: bool = Field(
        description=(
            "True ONLY if the user is asking to book, check, or schedule a single "
            "(one-way), round-trip, or multi-legged flight."
        )
    )
    contains_non_flight_request: bool = Field(
        default=False,
        description=(
            "True if the user asks for anything beyond booking/scheduling flights "
            "(e.g., hotels, rental cars, weather, dining, trains, general Q&A, "
            "cancellations, baggage policy, or sightseeing)."
        ),
    )
    non_flight_topics: list[str] = Field(
        default_factory=list,
        description="List of any non-flight topics or requests detected in the prompt.",
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Short reason if the request is out of scope.",
    )
    trip_type: TripType = Field(
        default="unsupported",
        description="Classified trip type: 'one_way', 'round_trip', 'multi_leg', or 'unsupported'.",
    )
    segments: list[RequestedSegment] = Field(
        default_factory=list,
        description=(
            "Ordered flight segments. For a round-trip, include both outbound "
            "(A->B) and return (B->A) segments in chronological order."
        ),
    )
    missing_details: list[str] = Field(
        default_factory=list,
        description="Required flight details that are missing or ambiguous.",
    )
    needs_complex_reasoning: bool = Field(
        default=False,
        description=(
            "Set True by the fast intake tier if the request has ambiguous dates, "
            "complex multi-leg constraints, or conflicting preferences that warrant "
            "escalation to the reasoning model tier."
        ),
    )


class NormalizedSegment(BaseModel):
    """Validated, canonicalized flight segment ready for schedule lookup."""

    segment_index: int
    origin: str
    origin_name: str
    origin_timezone: str
    destination: str
    destination_name: str
    destination_timezone: str
    departure_date: str
    preferred_airline_code: str | None = None
    preferred_airline_name: str | None = None
    preferred_cabin_class: CabinClass = "economy"
    cabin_class_explicit: bool = False
    earliest_departure_time: str | None = None


class ValidatedFlightRequest(BaseModel):
    """Normalized flight request passed from the guardrail node downstream."""

    trip_type: Literal["one_way", "round_trip", "multi_leg"]
    segments: list[NormalizedSegment]


class GuardrailOutcome(BaseModel):
    """Output of the deterministic guardrail and validation router node."""

    status: Literal["schedule", "reject", "clarify"]
    reason: str = ""
    issues: list[str] = Field(default_factory=list)
    validated_request: ValidatedFlightRequest | None = None


class FlightOption(BaseModel):
    """A concrete candidate flight for a single segment."""

    segment_index: int
    flight_number: str
    airline_code: str
    airline_name: str
    origin: str
    origin_name: str
    destination: str
    destination_name: str
    departure_local: str
    arrival_local: str
    departure_utc: str
    arrival_utc: str
    departure_date_local: str
    arrival_date_local: str
    duration_minutes: int
    cabin_class: CabinClass
    one_way_price_usd: float
    round_trip_discount_rate: float
    is_international: bool = False


class SegmentSearchResult(BaseModel):
    """Search results for a single segment."""

    segment_index: int
    origin: str
    destination: str
    departure_date: str
    preferred_airline_code: str | None = None
    preferred_cabin_class: CabinClass = "economy"
    options: list[FlightOption] = Field(default_factory=list)
    unavailable_reason: str | None = None


class FlightSearchBundle(BaseModel):
    """All candidate flight options across every requested segment."""

    trip_type: Literal["one_way", "round_trip", "multi_leg"]
    segment_results: list[SegmentSearchResult] = Field(default_factory=list)


class RoundTripPairCandidate(BaseModel):
    """Two opposite segments (A->B and B->A) eligible for same-airline round-trip pricing."""

    outbound_segment_index: int
    return_segment_index: int
    origin: str
    destination: str
    same_airline_possible: bool
    compatible_airline_codes: list[str] = Field(default_factory=list)
    conflicting_preferences_note: str | None = None


class RoundTripAnalysis(BaseModel):
    """Output of the parallel round-trip opportunity analyzer node."""

    direct_pairs: list[RoundTripPairCandidate] = Field(default_factory=list)
    circle_trip_eligible: bool = False
    circle_trip_compatible_airlines: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ScheduledLeg(BaseModel):
    """Final selected flight leg with applied pricing and duration."""

    leg_number: int
    segment_index: int
    flight_number: str
    airline_code: str
    airline_name: str
    origin: str
    origin_name: str
    destination: str
    destination_name: str
    departure_local: str
    arrival_local: str
    duration_minutes: int
    duration_formatted: str
    cabin_class: CabinClass
    base_one_way_price_usd: float
    discount_usd: float = 0.0
    final_price_usd: float
    pricing_type: Literal["one_way", "same_airline_round_trip", "same_airline_circle_trip"] = (
        "one_way"
    )
    paired_with_leg: int | None = None
    is_learned_preferred_airline: bool = False


class CarrierChoiceResponse(BaseModel):
    """Structured Human-in-the-Loop response for Option A preferred airline selection."""

    choice: Literal["lowest_cost", "preferred_airline"] = Field(
        description=(
            "Select 'lowest_cost' to keep the cheapest feasible schedule, or "
            "'preferred_airline' to book your learned preferred airline option."
        )
    )


class PreferredAirlineComparison(BaseModel):
    """Option A comparison showing the best feasible schedule on the user's learned preferred airline."""

    airline_code: str
    airline_name: str
    feasible: bool
    already_selected: bool = False
    total_cost_usd: float | None = None
    cost_difference_usd: float | None = None
    round_trip_applied: bool = False
    round_trip_savings_usd: float = 0.0
    total_flight_minutes: int = 0
    total_flight_formatted: str | None = None
    legs: list[ScheduledLeg] = Field(default_factory=list)
    same_day_layovers: list[LayoverDetail] = Field(default_factory=list)
    legs_summary: list[str] = Field(default_factory=list)
    same_day_layover_summary: list[str] = Field(default_factory=list)
    note: str | None = None


class LayoverDetail(BaseModel):
    """Connection time between two consecutive flights on the same day."""

    after_leg: int
    before_leg: int
    same_day: bool
    airport_code: str
    airport_name: str
    arrival_airport_code: str
    departure_airport_code: str
    layover_minutes: int
    layover_formatted: str
    minimum_connection_minutes: int
    status: LayoverStatus
    note: str | None = None


class RoundTripOptimizationSummary(BaseModel):
    """Explains how same-airline round-trip pricing affected overall cost."""

    applied: bool = False
    same_airline_pairs: list[str] = Field(default_factory=list)
    one_way_baseline_usd: float = 0.0
    optimized_total_usd: float = 0.0
    total_savings_usd: float = 0.0
    notes: list[str] = Field(default_factory=list)


class ScheduleEvaluationResult(BaseModel):
    """Complete result from the schedule validation & optimization node."""

    feasible: bool
    trip_type: Literal["one_way", "round_trip", "multi_leg"]
    legs: list[ScheduledLeg] = Field(default_factory=list)
    same_day_layovers: list[LayoverDetail] = Field(default_factory=list)
    total_flight_minutes: int = 0
    total_flight_formatted: str = "0h 00m"
    total_same_day_layover_minutes: int = 0
    total_same_day_layover_formatted: str = "0h 00m"
    total_cost_usd: float = 0.0
    round_trip_summary: RoundTripOptimizationSummary = Field(
        default_factory=RoundTripOptimizationSummary
    )
    learned_preferred_airlines: list[str] = Field(default_factory=list)
    preferred_airline_comparison: PreferredAirlineComparison | None = None
    human_selected_option: Literal["lowest_cost", "preferred_airline"] | None = None
    human_confirmed: bool = False
    confirmation_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    conflict_reasons: list[str] = Field(default_factory=list)
